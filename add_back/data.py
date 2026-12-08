"""Configuration and deterministic folder planning; no model dependencies."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata

import soundfile as sf
import yaml


VERSION = 2
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".oga", ".mp3", ".opus",
                    ".aif", ".aiff", ".aifc", ".au", ".snd", ".caf", ".w64", ".rf64"}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def validate(config):
    for name in ("input", "background", "runtime", "output"):
        if not isinstance(config.get(name), dict):
            raise ValueError(f"Missing configuration section: {name}")
    for section, field in (("input", "dir"), ("background", "root"), ("output", "dir")):
        if not isinstance(config[section].get(field), str) or not config[section][field].strip():
            raise ValueError(f"{section}.{field} must be a nonempty path")
    if not isinstance(config.get("seed"), int) or isinstance(config["seed"], bool):
        raise ValueError("seed must be an integer")
    for field in ("workers", "progress_every"):
        value = config["runtime"].get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"runtime.{field} must be a positive integer")
    interval = _number(config["runtime"].get("progress_interval_seconds", 5.0),
                       "runtime.progress_interval_seconds", 0)
    if interval == 0:
        raise ValueError("runtime.progress_interval_seconds must be greater than zero")
    for section, field in (("input", "recursive"), ("output", "resume")):
        if not isinstance(config[section].get(field), bool):
            raise ValueError(f"{section}.{field} must be true or false")
    extensions = config["input"].get("extensions")
    if (not isinstance(extensions, list) or not extensions
            or any(not isinstance(x, str) or x.lower() not in AUDIO_EXTENSIONS for x in extensions)):
        raise ValueError("input.extensions must contain supported extensions: " + ", ".join(sorted(AUDIO_EXTENSIONS)))
    excluded = config["input"].get("exclude_dirs")
    if (not isinstance(excluded, list)
            or any(not isinstance(x, str) or not x or any(c in x for c in '/\\') for x in excluded)):
        raise ValueError("input.exclude_dirs must be a list of directory names")
    peak = _number(config["output"].get("peak"), "output.peak", 0, 1)
    if peak == 0:
        raise ValueError("output.peak must be greater than zero")
    ratio = config["background"].get("max_peak_ratio")
    if ratio is not None and _number(ratio, "background.max_peak_ratio", 0, 1) == 0:
        raise ValueError("background.max_peak_ratio must be greater than zero, or null")
    layout = config["background"].get("layout", "musan")
    if layout not in {"recursive", "musan"}:
        raise ValueError("background.layout must be recursive or musan")
    if config["background"].get("short_audio", "repeat") not in {"concatenate", "repeat"}:
        raise ValueError("background.short_audio must be concatenate or repeat")
    categories = config["background"].get("categories")
    if not isinstance(categories, dict) or not categories:
        raise ValueError("background.categories must configure noise, music, and/or speech")
    enabled = 0
    for name, value in categories.items():
        prefix = f"background.categories.{name}"
        if name not in {"noise", "music", "speech"} or not isinstance(value, dict):
            raise ValueError(f"Invalid background category: {name}")
        enabled += _number(value.get("weight"), f"{prefix}.weight", 0) > 0
        if value.get("mode") not in {"background", "foreground"}:
            raise ValueError(f"{prefix}.mode must be background or foreground")
        if value.get("snr_mode") not in {"uniform", "choice"}:
            raise ValueError(f"{prefix}.snr_mode must be uniform or choice")
        snrs = value.get("snr_db")
        if not isinstance(snrs, list) or not snrs:
            raise ValueError(f"{prefix}.snr_db must be a nonempty list")
        for snr in snrs:
            _number(snr, f"{prefix}.snr_db", -60, 120)
        if value["snr_mode"] == "uniform" and (len(snrs) != 2 or snrs[0] > snrs[1]):
            raise ValueError(f"{prefix}.snr_db must be [minimum, maximum] for uniform sampling")
        counts = value.get("count")
        if (not isinstance(counts, list) or not counts
                or any(isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 32 for n in counts)):
            raise ValueError(f"{prefix}.count must contain integers between 1 and 32")
        if value["mode"] == "foreground":
            if counts != [1]:
                raise ValueError(f"{prefix}: foreground uses a sequence of events; count must be [1]")
            _number(value.get("interval_seconds"), f"{prefix}.interval_seconds", 0)
    if not enabled:
        raise ValueError("At least one background category must have a positive weight")
    if layout == "recursive" and (set(categories) != {"noise"}
                                  or categories["noise"]["mode"] != "background"
                                  or categories["noise"]["count"] != [1]):
        raise ValueError("Recursive background folders use one continuous track; use background.snr_db "
                         "without categories, or layout: musan for category recipes")


def normalize_config(config):
    """Expand the simple folder settings while retaining explicit MUSAN recipes."""
    background = config.get("background")
    if not isinstance(background, dict):
        return config  # validate() supplies the missing-section error.
    if "categories" in background:
        background.setdefault("layout", "musan")
        background.setdefault("short_audio", "repeat")
        if "snr_db" in background:
            raise ValueError("Configure either background.snr_db or background.categories, not both")
    else:
        background.setdefault("layout", "recursive")
        background.setdefault("short_audio", "concatenate")
        snrs = background.pop("snr_db", None)
        if isinstance(snrs, (int, float)) and not isinstance(snrs, bool):
            snrs = [snrs, snrs]
        if not isinstance(snrs, list) or len(snrs) != 2:
            raise ValueError("background.snr_db must be a number or [minimum, maximum]")
        for snr in snrs:
            _number(snr, "background.snr_db", -60, 120)
        if snrs[0] > snrs[1]:
            raise ValueError("background.snr_db minimum must not exceed maximum")
        if background["layout"] != "recursive":
            raise ValueError("background.layout: musan requires background.categories")
        background["categories"] = {"noise": {"weight": 1.0, "mode": "background", "snr_db": snrs,
                                               "snr_mode": "uniform", "count": [1]}}
    return config


def load_config(path):
    path = Path(path).resolve(strict=True)
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    normalize_config(config)
    validate(config)
    for section, field in (("input", "dir"), ("background", "root"), ("output", "dir")):
        config[section][field] = str((path.parent / Path(config[section][field]).expanduser()).resolve())
    return config


def _overlap(first, second):
    return first == second or first in second.parents or second in first.parents


def _files(root, extensions, recursive=True, excluded=(), include_hidden=False, on_directory=None):
    excluded = {name.casefold() for name in excluded}
    if on_directory is not None:
        on_directory(root)
    for parent, dirs, files in os.walk(root, followlinks=False):
        if on_directory is not None:
            on_directory(parent)
        dirs[:] = sorted(name for name in dirs if recursive and (include_hidden or not name.startswith("."))
                         and name.casefold() not in excluded and not (Path(parent) / name).is_symlink())
        for name in sorted(files):
            path = Path(parent) / name
            if (not include_hidden and name.startswith(".")) or path.suffix.lower() not in extensions:
                continue
            resolved = path.resolve()
            if root not in resolved.parents:
                raise ValueError(f"Audio symlink escapes its configured directory: {path}")
            yield path
        if on_directory is not None:
            # os.walk may spend time discovering the next directory. Do not
            # leave the last completed file looking like a blocked header read.
            on_directory(parent)


def audio_identity(path):
    try:
        info = sf.info(str(path))
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"Cannot decode audio header {path}: {exc}; convert unsupported files to WAV") from exc
    if info.frames < 1 or info.samplerate < 1 or info.channels < 1:
        raise ValueError(f"Empty or invalid audio: {path}")
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sample_rate": info.samplerate, "frames": info.frames, "channels": info.channels}


def unchanged(identity):
    path = Path(identity["path"])
    stat = path.stat()
    if stat.st_size != identity["size"] or stat.st_mtime_ns != identity["mtime_ns"]:
        raise ValueError(f"Audio changed after planning; restart with a new output directory: {path}")


def prepare(config, progress=None):
    """Build a deterministic plan, optionally reporting the current scan work.

    The callback receives ``(stage, message, force=False)``; throttling and
    heartbeat output belong to its caller. Planning remains silent by default.
    """
    def report(stage, message, force=False):
        if progress is not None:
            progress(stage, message, force=force)

    report("plan", "validating input/background/output directories", force=True)
    validate(config)
    source = Path(config["input"]["dir"]).resolve()
    background = Path(config["background"]["root"]).resolve()
    output = Path(config["output"]["dir"]).resolve()
    for name, path in (("input.dir", source), ("background.root", background)):
        report("plan", f"checking {name}: {path}")
        if not path.is_dir():
            extra = "; set background.root to your existing background audio directory" if name == "background.root" else ""
            raise ValueError(f"{name} does not exist or is not a directory: {path}{extra}")
        if _overlap(path, output):
            raise ValueError(f"output.dir must be separate from {name}, including parent/child directories")
    if output.exists() and not output.is_dir():
        raise ValueError(f"output.dir is not a directory: {output}")
    records, seen = [], set()
    settings = config["input"]
    report("scan-input", f"starting recursive={settings['recursive']}; root: {source}", force=True)

    def input_directory(parent):
        report("scan-input", f"indexed {len(records)} audio files; discovering directory: {parent}")

    for path in _files(source, {x.lower() for x in settings["extensions"]}, settings["recursive"],
                       settings["exclude_dirs"], on_directory=input_directory if progress is not None else None):
        relative = path.relative_to(source).as_posix()
        destination = Path(relative).with_suffix(".wav").as_posix()
        if Path(destination).parts[0].casefold() in {"manifest.jsonl", "summary.json"}:
            raise ValueError(f"Input directory name conflicts with reserved output metadata: {relative}")
        key = unicodedata.normalize("NFC", destination).casefold()
        if key in seen:
            raise ValueError(f"Duplicate output filename after conversion to WAV: {destination}")
        seen.add(key)
        report("scan-input", f"indexed {len(records)} audio files; reading header: {path}")
        records.append({"id": digest(relative)[:24], "relative_input": relative,
                        "relative_output": destination, **audio_identity(path)})
    report("scan-input", f"complete; indexed {len(records)} audio files; root: {source}", force=True)
    if not records:
        raise ValueError("No supported input audio files found (check input.extensions/exclude_dirs/recursive)")
    pools = {}
    recursive_pool = config["background"].get("layout", "musan") == "recursive"
    for name, value in sorted(config["background"]["categories"].items()):
        if value["weight"] <= 0:
            continue
        folder = background if recursive_pool else background / name
        report("scan-background", f"starting pool={name}; root: {folder}", force=True)
        if not folder.is_dir():
            raise ValueError(f"Enabled background category is missing: {folder}")
        rows = []
        pools[name] = rows

        def background_directory(parent):
            report("scan-background", f"pool={name}; indexed {len(rows)} audio files; discovering directory: {parent}")

        for path in _files(folder, AUDIO_EXTENSIONS, include_hidden=recursive_pool,
                           on_directory=background_directory if progress is not None else None):
            report("scan-background", f"pool={name}; indexed {len(rows)} audio files; reading header: {path}")
            rows.append(audio_identity(path))
        report("scan-background", f"complete; pool={name}; indexed {len(rows)} audio files; root: {folder}", force=True)
        if not pools[name]:
            label = "Background folder" if recursive_pool else "Enabled background category"
            raise ValueError(f"{label} contains no audio: {folder}")
    report("plan", f"building fingerprint for {len(records)} inputs and {sum(len(rows) for rows in pools.values())} backgrounds", force=True)
    fingerprint = digest({"version": VERSION, "seed": config["seed"], "records": records,
                          "background": config["background"], "pools": pools, "peak": config["output"]["peak"]})
    report("plan", "complete; audio scan and fingerprint ready", force=True)
    return {"fingerprint": fingerprint, "records": records, "pools": pools}
