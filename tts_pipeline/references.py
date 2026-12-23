"""Choose a bounded excerpt per recording without loading long files into RAM."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import time


def _score(samples, rate):
    import numpy as np

    if not np.isfinite(samples).all():
        return None
    # Measure activity in 40 ms frames, ignoring DC offset.
    block = max(1, rate // 25)
    frames = samples[:len(samples) // block * block].reshape(-1, block)
    rms = frames.std(axis=1)
    loud = np.percentile(rms, 90)
    active = (rms > max(0.001, loud * .08)).mean()
    clipped = (np.abs(samples) >= .999).mean()
    if loud < .002 or active < .35 or clipped > .03:
        return None
    contrast = min(1., (loud - np.percentile(rms, 15)) / loud)
    return float(active + .35 * contrast - 12 * clipped)


def _excerpt(path, root, options, mode):
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(str(path)) as audio:
        rate = audio.samplerate
        length = min(audio.frames, round(rate * options["seconds"]))
        if rate < 8000 or length < round(rate * options["min_seconds"]):
            raise ValueError("too short or sample rate below 8 kHz")
        count = min(options["windows"], 1 + int(np.ceil((audio.frames-length)/(length/2))))
        best = None
        for start in np.linspace(0, audio.frames-length, count, dtype=int):
            audio.seek(int(start))
            samples = audio.read(length, dtype="float32", always_2d=True).mean(axis=1)
            if len(samples) != length:
                continue
            score = _score(samples, rate)
            if score is not None and (best is None or score > best[0]):
                best = (score, int(start), samples)
        if best is None:
            raise ValueError("no usable window (low activity, nonfinite or clipped audio)")
        transcript = ""
        sidecar = path.with_suffix(".txt")
        if mode == "auto" and length == audio.frames and sidecar.is_file():
            transcript = sidecar.read_text(encoding="utf-8-sig").strip()
        digest = hashlib.sha256(str(rate).encode())
        digest.update(best[2].tobytes())
        return {"id": path.relative_to(root).as_posix(), "audio": str(path), "language": "Chinese",
                "text": transcript, "mode": "icl" if transcript else "x_vector_only",
                "start_frame": best[1], "clip_frames": length, "sample_rate": rate,
                "audio_sha256": digest.hexdigest(), "source_frames": audio.frames}


def select_references(settings, output):
    from .data import AUDIO_EXTENSIONS

    root = Path(settings["root"]).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Set voices.root to a Chinese reference folder: {root}")
    output = Path(output).resolve()
    if root == output or root in output.parents:
        raise ValueError("Keep output.dir outside the reference library")
    mode = settings.get("mode", "x_vector_only")
    options = settings["extract"]
    if (mode not in ("x_vector_only", "auto") or settings.get("manifest")
            or not 1 <= options["min_seconds"] <= options["seconds"] <= 30
            or options["windows"] < 1 or options["workers"] < 1):
        raise ValueError("Invalid voices.extract settings; use a directory with x_vector_only or auto")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file())
    voices, rejected = [], []

    def inspect(path):
        try:
            return _excerpt(path, root, options, mode)
        except (RuntimeError, OSError, ValueError) as exc:
            return {"audio": str(path), "error": str(exc)}

    last = time.monotonic()
    with ThreadPoolExecutor(max_workers=options["workers"]) as pool:
        for i, item in enumerate(pool.map(inspect, paths), 1):
            (rejected if "error" in item else voices).append(item)
            if i == len(paths) or time.monotonic() - last >= 10:
                print(f"[references] {i}/{len(paths)} usable={len(voices)} skipped={len(rejected)}",
                      file=sys.stderr, flush=True)
                last = time.monotonic()
    if not voices:
        raise ValueError(f"No usable references in {root}. Sample failures: {rejected[:3]}")
    return voices, rejected
