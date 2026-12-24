from __future__ import annotations

import copy
import math
from pathlib import Path, PurePosixPath

import yaml


def load_config(path):
    path = Path(path).resolve(strict=True)
    with path.open(encoding="utf-8-sig") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    config = copy.deepcopy(config)
    for section in ("model", "input", "voices", "text", "engine", "generation", "runtime", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    # Older server configs may omit the CPU pool size for joining segments.
    config["runtime"].setdefault("merge_threads", 4)
    for section, key in (("input", "path"), ("input", "previous_path"), ("voices", "root"), ("voices", "manifest"),
                         ("voices", "cache_dir"), ("text", "workbook"), ("engine", "stage_config"), ("output", "dir")):
        value = config[section].get(key)
        if value:
            resolved = Path(value).expanduser()
            config[section][key] = str((path.parent / resolved).resolve())
    model = str(config["model"]["path"])
    if model.startswith((".", "/", "~")) or Path(model).is_absolute():
        config["model"]["path"] = str((path.parent / Path(model).expanduser()).resolve())
    config["_config_path"] = str(path)
    validate_config(config)
    return config


def validate_config(config):
    gpus = config["runtime"]["gpus"]
    if not isinstance(gpus, list) or not gpus or len(set(map(str, gpus))) != len(gpus):
        raise ValueError("runtime.gpus must be a nonempty list of distinct GPU IDs")
    if any(not str(gpu).isdigit() for gpu in gpus):
        raise ValueError("runtime.gpus must contain nonnegative GPU indices")
    for section, key in (("engine", "batch_size"), ("engine", "init_timeout"),
                         ("generation", "max_new_tokens"), ("runtime", "cpu_threads_per_worker"),
                         ("runtime", "writer_threads_per_worker"), ("runtime", "batch_timeout"),
                         ("runtime", "merge_threads"), ("text", "max_chars_zh"), ("text", "max_chars_en")):
        value = config[section][key]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{section}.{key} must be a positive integer")
    interval = config["runtime"].get("progress_seconds", 10)
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("runtime.progress_seconds must be a positive finite number")
    if not isinstance(config["runtime"]["max_retries"], int) or config["runtime"]["max_retries"] < 0:
        raise ValueError("runtime.max_retries must be nonnegative")
    if config["output"]["gap_ms"] < 0:
        raise ValueError("output.gap_ms must be nonnegative")
    if not config["output"].get("dir"):
        raise ValueError("output.dir is required")
    naming = config["output"].get("naming", "auto")
    if not isinstance(naming, str) or naming not in {"auto", "hash", "source_sentence"}:
        raise ValueError("output.naming must be auto, hash, or source_sentence")
    subdir = config["output"].get("audio_subdir", "audio")
    if (not isinstance(subdir, str) or "\\" in subdir or ":" in subdir
            or PurePosixPath(subdir).is_absolute() or ".." in PurePosixPath(subdir).parts):
        raise ValueError("output.audio_subdir must be a safe relative directory or an empty string")
    if PurePosixPath(subdir).parts and PurePosixPath(subdir).parts[0].casefold() == "segments":
        raise ValueError("output.audio_subdir cannot use the reserved segments directory")
