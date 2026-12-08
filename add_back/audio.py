"""Per-file work. Workers exchange paths and metadata, not audio arrays."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .data import digest, unchanged


_CONFIG = None
_POOLS = None


def initialize(config, pools):
    global _CONFIG, _POOLS
    _CONFIG, _POOLS = config, pools


def _read_background(identity, rate, frames, rng, continuous, repeat=True):
    unchanged(identity)
    offset = 0
    read_frames = identity["frames"]
    if continuous:
        read_frames = min(read_frames, math.ceil(frames * identity["sample_rate"] / rate))
        offset = rng.randint(0, identity["frames"] - read_frames)
    with sf.SoundFile(identity["path"]) as handle:
        handle.seek(offset)
        raw = handle.read(read_frames, dtype="float32", always_2d=True)
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid background waveform: {identity['path']}")
    # A single scene is broadcast to every input channel; clean channels are retained.
    raw = raw.mean(axis=1, dtype=np.float64).astype(np.float32)
    if identity["sample_rate"] != rate:
        divisor = math.gcd(identity["sample_rate"], rate)
        raw = resample_poly(raw, rate // divisor, identity["sample_rate"] // divisor).astype(np.float32)
    repeats = 1
    if continuous and repeat:
        repeats = math.ceil(frames / len(raw))
        raw = np.tile(raw, repeats)[:frames]
    elif continuous:
        raw = raw[:frames]
    return raw, {"source": identity["path"], "source_offset_frames": offset,
                 "source_sample_rate": identity["sample_rate"], "source_frames_read": read_frames,
                 "repeats": repeats}


def _concatenate_background(pool, first_index, rate, frames, rng):
    """Fill one continuous track with random clips, retaining their exact spans.

    Each read is bounded by the remaining output duration. Only one destination
    buffer and the current decoded/resampled clip are held in memory. SNR is
    applied to the completed track by the caller, not independently per clip.
    """
    track = np.empty(frames, dtype=np.float32)
    segments = []
    position, index = 0, first_index
    while position < frames:
        raw, metadata = _read_background(pool[index], rate, frames - position, rng,
                                         continuous=True, repeat=False)
        count = len(raw)
        track[position:position + count] = raw
        segments.append({**metadata, "output_start_frame": position, "output_frames": count})
        position += count
        if position < frames and len(pool) > 1:
            # Uniform among every other clip, without rebuilding a large pool.
            candidate = rng.randrange(len(pool) - 1)
            index = candidate + (candidate >= index)
    return track, {**{key: value for key, value in segments[0].items()
                      if key not in {"output_start_frame", "output_frames"}},
                   "strategy": "concatenate", "segments": segments}


def _snr(settings, rng):
    values = settings["snr_db"]
    return rng.uniform(*values) if settings["snr_mode"] == "uniform" else rng.choice(values)


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def safe_destination(output, relative):
    root = Path(output).resolve()
    path = root / relative
    if path.is_symlink() or root not in path.resolve().parents:
        raise ValueError(f"Output path escapes its directory or is a symlink: {path}")
    return path


def process_record(record):
    config, pools = _CONFIG, _POOLS
    base = {"id": record["id"], "input": record["path"], "relative_input": record["relative_input"],
            "relative_output": record["relative_output"]}
    try:
        from .mixer import mix
        unchanged(record)
        clean, rate = sf.read(record["path"], dtype="float32", always_2d=True)
        if clean.shape != (record["frames"], record["channels"]) or rate != record["sample_rate"]:
            raise ValueError(f"Input audio changed after planning: {record['path']}")
        rng = random.Random(int(digest([config["seed"], record["relative_input"]]), 16))
        names = sorted(pools)
        category = rng.choices(names, weights=[config["background"]["categories"][x]["weight"] for x in names], k=1)[0]
        settings = config["background"]["categories"][category]
        noises, descriptions = [], []

        def append_noise(start, continuous):
            pool = pools[category]
            index = rng.randrange(len(pool))
            identity = pool[index]
            if continuous and config["background"].get("short_audio", "repeat") == "concatenate":
                raw, metadata = _concatenate_background(pool, index, rate, len(clean), rng)
            else:
                raw, metadata = _read_background(identity, rate, len(clean), rng, continuous)
                metadata["strategy"] = "repeat" if continuous else "event"
            snr = float(_snr(settings, rng))
            noises.append({"audio": raw, "snr_db": snr, "start_seconds": start, "source": identity["path"]})
            descriptions.append({**metadata, "snr_db": snr, "start_seconds": start})
            return len(raw) / rate

        if settings["mode"] == "background":
            for _ in range(rng.choice(settings["count"])):
                append_noise(0.0, True)
        else:
            start = 0.0
            while start < len(clean) / rate:
                start += append_noise(start, False) + settings["interval_seconds"]
        mixed, mixing = mix(clean, rate, noises, peak=config["output"]["peak"],
                            background_peak_ratio=config["background"].get("max_peak_ratio"))
        destination = safe_destination(config["output"]["dir"], record["relative_output"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".mix-", suffix=".wav.tmp", dir=destination.parent)
        os.close(descriptor)
        temporary = Path(name)
        try:
            sf.write(str(temporary), mixed, rate, format="WAV", subtype="PCM_16")
            checksum = file_hash(temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {**base, "status": "success", "audio": str(destination), "sample_rate": rate,
                "frames": len(mixed), "channels": record["channels"], "duration_seconds": len(mixed) / rate,
                "category": category, "mode": settings["mode"], "backgrounds": descriptions,
                "mixing": mixing, "sha256": checksum, "bytes": destination.stat().st_size}
    except Exception as exc:
        return {**base, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
