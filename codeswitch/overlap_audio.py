"""Render one overlay and its dominant-speech Fourth annotation on the base sample clock."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .annotation_map import _read, _select, _separator, _stamp
from .audio import _frame, _write_original
from .overlap import language
from .overlap_candidates import annotation_input, record_languages, single_audio
from .plan import canonical_language


def spoken_units(units, start, end):
    return [u for u in _select(units, start, end) if any(text.strip() for _, _, text in u.parts)]


def read_input(dataset, ref, handle, version):
    with dataset.open("rb") as src:
        src.seek(ref["offset"])
        raw = src.readline()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"source JSONL row changed at line {ref['line']}; regenerate the match plan")
    row = json.loads(raw)
    if version == 1:
        # Earlier plans stored primary codes, e.g. <en-US> was recorded as "en".
        valid_language = {canonical_language(code) for code in record_languages(row)} == {ref["language"]}
    else:
        valid_language = language(row) == ref["language"]
    if single_audio(row, dataset) != Path(ref["audio"]).resolve() or not valid_language:
        raise ValueError("source audio or language differs from plan")
    if version == 2:
        row = annotation_input(row)
    for field in ("frames", "channels", "subtype"):
        if getattr(handle, field) != ref[field]:
            raise ValueError(f"source audio {field} changed since planning")
    if handle.samplerate != ref["sample_rate"]:
        raise ValueError("source sample rate differs from plan")
    units = _read(row, handle.samplerate, handle.frames)
    a, b = (_frame(ref[k], handle.samplerate, handle.frames) for k in ("start_ms", "end_ms"))
    if not 0 <= a < b <= handle.frames:
        raise ValueError("invalid overlap boundaries")
    selected = spoken_units(units, a, b)
    if not selected:
        raise ValueError("no annotated speech inside selected window")
    return row, units, selected, a, b


def samples(handle, a, b):
    handle.seek(a)
    signal = handle.read(b - a, dtype="float64", always_2d=True)
    if len(signal) != b - a or not np.isfinite(signal).all():
        raise ValueError("truncated or non-finite waveform")
    return signal


def union_mask(units, length, index):
    mask = np.zeros(length, dtype=bool)
    for u in units:
        for v in u.children or [u]:
            if any(text.strip() for _, _, text in v.parts):
                mask[max(0, min(length, index(v.start))):max(0, min(length, index(v.end)))] = True
    return mask


def stamps_for(pieces):
    stamps = []
    next_id = 1
    # Only supervised speech establishes an identity. The two base pieces share
    # their mapping, while the foreground recording owns a separate mapping.
    for units, _, speakers in pieces:
        for unit in units:
            for _, speaker, text in unit.parts:
                if text.strip() and speaker not in speakers:
                    speakers[speaker] = f"spk{next_id}"
                    next_id += 1
    for units, convert, speakers in pieces:
        for i, u in enumerate(units):
            # Timed whitespace can carry a local ID never heard in the target.
            for _, speaker, _ in u.parts:
                if speaker not in speakers:
                    speakers[speaker] = f"spk{next_id}"
                    next_id += 1
            leading = _separator(stamps[-1]["text_plain"], u.parts[0][2]) if stamps and i == 0 else ""
            s = _stamp(u, convert, speakers, leading=leading)
            s["index"] = len(stamps) + 1
            if not s["text_plain"].strip() or (stamps and stamps[-1]["start_ms"] > s["start_ms"]):
                raise ValueError("empty or unordered mapped annotation")
            stamps.append(s)
    return stamps


def render_match(dataset, match, dest, sir_db, resume_ms, version=1):
    base, front = match["base"], match["foreground"]
    duration = match["duration_ms"]
    if (base["end_ms"] - base["start_ms"] != duration or front["end_ms"] - front["start_ms"] != duration
            or base["language"] == front["language"] or base["audio"] == front["audio"]):
        raise ValueError("inconsistent cross-language overlay")
    if dest.resolve() in (Path(base["audio"]).resolve(), Path(front["audio"]).resolve()):
        raise ValueError("destination collides with a source recording")
    with sf.SoundFile(base["audio"]) as bed, sf.SoundFile(front["audio"]) as fg:
        row, units, hidden, a, b = read_input(dataset, base, bed, version)
        _, _, overlay, c, d = read_input(dataset, front, fg, version)
        rate, frate = bed.samplerate, fg.samplerate
        before, after = spoken_units(units, 0, a), spoken_units(units, b, bed.frames)
        if not after:
            raise ValueError("missing post-overlap base transcript")
        stop = min(bed.frames, b + round(resume_ms * rate / 1000))
        tail = samples(bed, b, stop)
        tail_mask = union_mask(after, len(tail), lambda n: n - b)
        if not tail_mask.any() or np.sqrt(np.mean(tail[tail_mask] ** 2)) < 1e-6:
            raise ValueError("annotated post-overlap base speech is silent")
        bed_ids, fg_ids = {}, {}

        def fg_index(frame):
            if frame == d:
                return b - a
            return ((frame - c) * rate * 2 + frate) // (2 * frate)

        def base_ms(frame):
            return frame * 1000 / rate

        stamps = stamps_for([(before, base_ms, bed_ids),
                             (overlay, lambda frame: base_ms(a + fg_index(frame)), fg_ids),
                             (after, base_ms, bed_ids)])
        segments = [dict(source_text=s["source_text"], action="DIRECT") for s in stamps]
        assistant = dict(role="assistant", content="".join(s["source_text"] for s in stamps))
        messages = [assistant if m["role"] == "assistant" else dict(m) for m in row["messages"]]

        bg, voice = samples(bed, a, b), samples(fg, c, d)
        if fg.channels != bed.channels:
            if bed.channels == 1:
                voice = voice.mean(axis=1, keepdims=True)
            elif fg.channels == 1:
                voice = np.repeat(voice, bed.channels, axis=1)
            else:
                raise ValueError("unsupported multichannel conversion")
        if rate != frate:
            gcd = math.gcd(rate, frate)
            voice = resample_poly(voice, rate // gcd, frate // gcd, axis=0)
        # Independent endpoint rounding can differ by one input sample plus
        # one output sample; never stretch words to make windows fit.
        if abs(len(voice) - len(bg)) > math.ceil(rate / frate) + 1:
            raise ValueError("incompatible sample lengths after resampling")
        if len(voice) < len(bg):
            voice = np.pad(voice, ((0, len(bg) - len(voice)), (0, 0)))
        voice = voice[:len(bg)]
        mask = union_mask(hidden, len(bg), lambda n: n - a) & union_mask(overlay, len(bg), fg_index)
        if not mask.any():
            raise ValueError("no simultaneous annotated speech on the sample grid")
        rms_b = np.sqrt(np.mean(bg[mask] ** 2))
        rms_f = np.sqrt(np.mean(voice[mask] ** 2))
        if min(rms_b, rms_f) < 1e-6:
            raise ValueError("an annotated overlapping voice is silent")
        bg_gain = min(1.0, rms_f / (rms_b * 10 ** (sir_db / 20)))
        mixed = voice + bg_gain * bg
        common_gain = min(1.0, 0.99 / max(float(np.max(np.abs(mixed))), 1e-12))
        mixed *= common_gain
        record = dict(audios=[str(dest.resolve())], messages=messages,
                      output=json.dumps(dict(segments=segments, flush=False, error=None),
                                        ensure_ascii=False, separators=(",", ":")),
                      timestamps=stamps, tags=["<|DIRECT|>"] * len(stamps),
                      overlap=dict(match_id=match["id"], base_language=base["language"],
                                   foreground_language=front["language"], start_ms=base_ms(a), end_ms=base_ms(b),
                                   background_gain=float(bg_gain), mix_gain=common_gain,
                                   achieved_sir_db=round(20 * math.log10(rms_f / (bg_gain * rms_b)), 3)))
        # Validate mapped children and transcript together before publishing any WAV.
        _read(record, rate, bed.frames)
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with sf.SoundFile(tmp_path, "w", rate, bed.channels, format="WAV", subtype=bed.subtype) as out:
                _write_original(bed, out, 0, a)
                out.write(mixed)
                _write_original(bed, out, b, bed.frames)
                if out.tell() != bed.frames:
                    raise ValueError("wrong output frame count")
            os.replace(tmp_path, dest)
        finally:
            tmp_path.unlink(missing_ok=True)
        return record


def build(plan_path, audio_dir, output, errors, sir_db, workers):
    manifest = json.loads(plan_path.read_text(encoding="utf-8"))
    if manifest["version"] not in (1, 2) or workers < 1 or not 0 < sir_db <= 60:
        raise ValueError("invalid plan version or rendering configuration")
    dataset = Path(manifest["source_jsonl"])
    matches = manifest["matches"]
    if len({m["id"] for m in matches}) != len(matches):
        raise ValueError("duplicate match identifiers")
    if len({p.resolve() for p in (dataset, plan_path, output, errors)}) != 4:
        raise ValueError("input and output JSON paths must be distinct")
    dataset.stat()
    audio_dir.mkdir(parents=True, exist_ok=True)
    for p in (output, errors):
        p.parent.mkdir(parents=True, exist_ok=True)

    def one(m):
        # Include gain in the name so a different gain run cannot invalidate
        # another manifest that points at these waveforms.
        try:
            match_id = m["id"]
            if len(match_id) != 24 or any(c not in "0123456789abcdef" for c in match_id):
                raise ValueError("unexpected match ID")
            path = audio_dir / f"overlap_{match_id}_sir{sir_db:g}.wav"
            return render_match(dataset, m, path, sir_db, manifest["limits"]["resume_window_ms"],
                                manifest["version"]), None
        except (ValueError, TypeError, IndexError, KeyError, AttributeError, RuntimeError, OSError) as exc:
            return None, dict(id=m["id"], base=m["base"]["audio"], foreground=m["foreground"]["audio"],
                              reason=str(exc))

    written = rejected = 0
    temps = []
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as good:
            temps.append(Path(good.name))
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=errors.parent, delete=False) as bad:
                temps.append(Path(bad.name))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    # Bound in-flight tasks and annotated results on all Python versions.
                    for i in range(0, len(matches), workers * 4):
                        for row, problem in pool.map(one, matches[i:i + workers * 4]):
                            stream = bad if problem else good
                            stream.write(json.dumps(problem or row, ensure_ascii=False, allow_nan=False) + "\n")
                            written += int(row is not None)
                            rejected += int(problem is not None)
                            if (written + rejected) % 100 == 0:
                                print(f"[build] {written + rejected}/{len(matches)} ok={written} rejected={rejected}", flush=True)
        os.replace(temps[1], errors)
        os.replace(temps[0], output)
    finally:
        for path in temps:
            path.unlink(missing_ok=True)
    print(f"[done] ok={written}, rejected={rejected}, output={output}, issues={errors}", flush=True)
    return written, rejected
