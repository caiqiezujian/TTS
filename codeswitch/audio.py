"""Splice source recordings and translated speech on the source sample clock."""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf


_PCM_BITS = {"PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}
_DTYPES = {**dict.fromkeys(_PCM_BITS, "int32"), "FLOAT": "float32", "DOUBLE": "float64"}


def _frame(ms, rate, frames):
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms < 0:
        raise ValueError(f"Invalid timestamp in milliseconds: {ms!r}")
    duration_ms = frames * 1000 / rate
    if ms > duration_ms:
        # An integer end label may have rounded the recording duration up.
        if ms != math.floor(duration_ms + 0.5):
            raise ValueError(f"Timestamp {ms} ms exceeds recording duration {duration_ms} ms")
        return frames
    return math.floor(ms * rate / 1000 + 0.5)


def _bounds(edits, source, destination, mode):
    previous_end_ms = 0
    intervals = []
    required = {"sentence_index", "start_ms", "end_ms", "tts_audio",
                "text_translated", "translation_lang", "source_language"}
    for edit in edits:
        missing = required.difference(edit)
        if missing:
            raise ValueError(f"Missing edit fields: {', '.join(sorted(missing))}")
        start_ms, end_ms = edit["start_ms"], edit["end_ms"]
        start = _frame(start_ms, source.samplerate, source.frames)
        end = _frame(end_ms, source.samplerate, source.frames)
        if start >= end or (mode == "replacement" and start_ms < previous_end_ms):
            raise ValueError(f"Unordered, overlapping or empty edit interval: [{start_ms}, {end_ms})")
        if not isinstance(edit["tts_audio"], (str, Path)) or not edit["tts_audio"]:
            raise ValueError(f"Missing TTS audio for sentence {edit['sentence_index']}")
        tts = Path(edit["tts_audio"]).resolve()
        if tts == destination:
            raise ValueError(f"Destination would overwrite TTS input: {tts}")
        intervals.append((start, end, edit, tts))
        previous_end_ms = end_ms
    if mode == "insertion":
        intervals.sort(key=lambda item: (item[1], item[2]["sentence_index"]))
    return intervals


def _write_original(source, output, start, end):
    # Integer reads are left-aligned by libsndfile. Writing them back to the
    # same subtype preserves every source sample, including 24- and 32-bit PCM.
    source.seek(start)
    remaining = end - start
    while remaining:
        samples = source.read(min(remaining, 65536), dtype=_DTYPES[source.subtype], always_2d=True)
        if not len(samples):
            raise ValueError(f"Unexpected end of source audio at frame {source.tell()}")
        output.write(samples)
        remaining -= len(samples)


def _write_tts(tts, output):
    with sf.SoundFile(tts) as handle:
        rate = handle.samplerate
        samples = handle.read(dtype="float64", always_2d=True)
        input_frames, channels = samples.shape
        if not input_frames or input_frames != handle.frames or not np.isfinite(samples).all():
            raise ValueError(f"Invalid TTS waveform: {tts}")
    if channels != output.channels:
        if channels == 1:
            samples = np.repeat(samples, output.channels, axis=1)
        elif output.channels == 1:
            samples = samples.mean(axis=1, keepdims=True)
        else:
            raise ValueError(f"Cannot map {channels} TTS channels to {output.channels} channels: {tts}")
    if rate != output.samplerate:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, output.samplerate)
        samples = resample_poly(samples, output.samplerate // divisor, rate // divisor, axis=0)
    if output.subtype in _PCM_BITS:
        bits = _PCM_BITS[output.subtype]
        scale = 1 << (bits - 1)
        # Clip filter overshoot before converting to signed PCM. libsndfile
        # expects int32 samples aligned to the most significant bit.
        quantized = np.clip(np.rint(samples * scale), -scale, scale - 1).astype(np.int32)
        samples = quantized << (32 - bits)
    output.write(samples)
    return rate, input_frames


def _piece(kind, path, input_rate, start, end, output_rate, output_start, output_end):
    return {
        "kind": kind, "input_audio": str(path), "input_sample_rate": input_rate,
        "input_start_frame": start, "input_end_frame": end,
        "input_start_ms": start * 1000 / input_rate, "input_end_ms": end * 1000 / input_rate,
        "output_start_frame": output_start, "output_end_frame": output_end,
        "output_start_ms": output_start * 1000 / output_rate, "output_end_ms": output_end * 1000 / output_rate,
        "duration_ms": (output_end - output_start) * 1000 / output_rate,
    }


def render(source: Path, edits: list[dict], mode: str, destination: Path) -> dict:
    """Write one WAV and return contiguous half-open frame mappings for all pieces.

    Replacement removes each annotated source interval. Insertion retains that
    interval and places its translation at the original interval's end.
    """
    if mode not in {"replacement", "insertion"}:
        raise ValueError(f"Invalid splicing mode: {mode!r}")
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError(f"Destination would overwrite source: {source}")
    with sf.SoundFile(source) as original:
        rate, channels, subtype = original.samplerate, original.channels, original.subtype
        if subtype not in _DTYPES or not original.frames:
            raise ValueError(f"Expected nonempty PCM or floating-point recording: {source} ({subtype})")
        intervals = _bounds(edits, original, destination, mode)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, filename = tempfile.mkstemp(prefix=".splice-", suffix=".wav", dir=destination.parent)
        os.close(descriptor)
        temporary = Path(filename)
        pieces = []
        try:
            with sf.SoundFile(temporary, "w", samplerate=rate, channels=channels,
                              format="WAV", subtype=subtype) as output:
                def copy_original(start, end):
                    if start < end:
                        output_start = output.tell()
                        _write_original(original, output, start, end)
                        pieces.append(_piece("original", source, rate, start, end, rate, output_start, output.tell()))

                cursor = 0
                for start, end, edit, tts in intervals:
                    copy_original(cursor, start if mode == "replacement" else end)
                    output_start = output.tell()
                    tts_rate, tts_frames = _write_tts(tts, output)
                    piece = dict(edit, tts_audio=str(tts), source_start_frame=start, source_end_frame=end)
                    piece["source_start_ms"] = piece.pop("start_ms")
                    piece["source_end_ms"] = piece.pop("end_ms")
                    if "speaker" in piece:
                        piece["source_speaker"] = piece.pop("speaker")
                    piece.update(_piece("tts", tts, tts_rate, 0, tts_frames, rate, output_start, output.tell()))
                    pieces.append(piece)
                    cursor = end
                copy_original(cursor, original.frames)
                frames = output.tell()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {"audio": str(destination), "source_audio": str(source), "mode": mode, "sample_rate": rate,
                "channels": channels, "subtype": subtype, "source_frames": original.frames,
                "frames": frames, "duration_ms": frames * 1000 / rate, "pieces": pieces}
