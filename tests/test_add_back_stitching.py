"""Real audio coverage, traceability and determinism of short-clip stitching."""
from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
import pytest
from scipy.signal import resample_poly
import soundfile as sf

from add_back.audio import _concatenate_background, _read_background, file_hash, initialize, process_record
from add_back.data import audio_identity, digest


def make_background(path, rate, seconds, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.full(round(rate * seconds), value, dtype=np.float32), rate,
             subtype="PCM_16")
    return audio_identity(path)


def test_concatenate_covers_32_seconds_with_nested_mixed_rate_clips(tmp_path):
    pool = [
        make_background(tmp_path / "rain" / "short.wav", 16000, 2.5, 0.1),
        make_background(tmp_path / "arbitrary" / "deep" / "short.flac", 22050, 3.0, 0.2),
        make_background(tmp_path / "another.wav", 48000, 1.75, 0.3),
    ]
    rate, frames = 24000, 32 * 24000
    track, metadata = _concatenate_background(pool, 0, rate, frames, random.Random(5))
    assert track.shape == (frames,)
    assert track.dtype == np.float32
    assert np.isfinite(track).all()
    assert np.min(track) > 0  # No zero padding or deliberately inserted silent gaps.
    assert metadata["strategy"] == "concatenate"
    segments = metadata["segments"]
    assert len(segments) > 10
    assert len({segment["source"] for segment in segments}) == 3
    assert all(a["source"] != b["source"] for a, b in zip(segments, segments[1:]))
    position = 0
    for segment in segments:
        assert segment["output_start_frame"] == position
        assert segment["repeats"] == 1
        count = segment["output_frames"]
        with sf.SoundFile(segment["source"]) as handle:
            assert segment["source_offset_frames"] + segment["source_frames_read"] <= len(handle)
            handle.seek(segment["source_offset_frames"])
            original = handle.read(segment["source_frames_read"], dtype="float32")
        source_rate = segment["source_sample_rate"]
        divisor = math.gcd(source_rate, rate)
        expected = resample_poly(original, rate // divisor, source_rate // divisor)
        np.testing.assert_array_equal(track[position:position + count], expected[:count])
        position += count
    assert position == frames


def test_single_file_concatenates_and_trims_final_piece(tmp_path):
    pool = [make_background(tmp_path / "short.wav", 16000, 3, 0.1)]
    track, metadata = _concatenate_background(pool, 0, 16000, 32 * 16000, random.Random(9))
    assert len(track) == 32 * 16000
    assert len(metadata["segments"]) == 11
    assert metadata["segments"][-1]["output_frames"] == 2 * 16000
    assert metadata["segments"][-1]["source_frames_read"] == 2 * 16000
    assert 0 <= metadata["segments"][-1]["source_offset_frames"] <= 16000
    assert sum(piece["output_frames"] for piece in metadata["segments"]) == len(track)


def test_long_background_reads_only_needed_random_crop(tmp_path):
    pool = [make_background(tmp_path / "long.wav", 16000, 10, 0.1)]
    track, metadata = _concatenate_background(pool, 0, 24000, 2 * 24000, random.Random(5))
    assert len(track) == 48000
    assert len(metadata["segments"]) == 1
    segment = metadata["segments"][0]
    assert segment["source_frames_read"] == 2 * 16000
    assert 0 < segment["source_offset_frames"] <= 8 * 16000


def test_legacy_repeat_reuses_same_waveform_and_preserves_random_draws(tmp_path):
    path = tmp_path / "short.wav"
    time = np.arange(1600) / 16000
    sf.write(str(path), 0.2 * np.sin(2 * np.pi * 317 * time), 16000, subtype="PCM_16")
    identity = audio_identity(path)
    rng = random.Random(42)
    track, metadata = _read_background(identity, 16000, 3 * 1600 + 100, rng, continuous=True)
    original, _ = sf.read(str(path), dtype="float32")
    np.testing.assert_array_equal(track, np.tile(original, 4)[:len(track)])
    assert metadata["repeats"] == 4
    assert metadata["source_frames_read"] == 1600
    assert metadata["source_offset_frames"] == 0
    legacy_rng = random.Random(42)
    legacy_rng.randint(0, 0)
    assert rng.random() == legacy_rng.random()


@pytest.mark.parametrize("strategy", ["concatenate", "repeat"])
def test_complete_32_second_output_has_one_snr_per_track_and_is_deterministic(tmp_path, strategy):
    rate, frames = 24000, 32 * 24000
    time = np.arange(frames) / rate
    clean = np.stack([0.2 * np.sin(2 * np.pi * 317 * time),
                      0.12 * np.sin(2 * np.pi * 317 * time)], axis=1)
    source = tmp_path / "input.wav"
    sf.write(str(source), clean, rate, subtype="PCM_16")
    source_hash = file_hash(source)
    pool = [
        make_background(tmp_path / "library" / "deep" / "one.wav", 16000, 2.5, 0.1),
        make_background(tmp_path / "library" / "two.flac", 22050, 3, 0.2),
    ]
    record = {"id": digest("input.wav")[:24], "relative_input": "input.wav",
              "relative_output": "input.wav", **audio_identity(source)}
    config = {
        "seed": 123,
        "background": {"short_audio": strategy, "max_peak_ratio": 0.25, "categories": {
            "noise": {"weight": 1, "mode": "background", "snr_db": [27, 27],
                      "snr_mode": "uniform", "count": [1]}}},
        "output": {"dir": str(tmp_path / "output"), "peak": 0.98},
    }
    initialize(config, {"noise": pool})
    result = process_record(record)
    assert result["status"] == "success", result
    assert (result["duration_seconds"], result["sample_rate"], result["frames"], result["channels"]) == (32, rate, frames, 2)
    assert len(result["backgrounds"]) == len(result["mixing"]["layers"]) == 1
    background = result["backgrounds"][0]
    assert background["strategy"] == strategy
    assert background["snr_db"] == 27
    if strategy == "concatenate":
        assert len(background["segments"]) > 1
        assert background["segments"][-1]["output_start_frame"] + background["segments"][-1]["output_frames"] == frames
    else:
        assert background["repeats"] > 1
    mixed, output_rate = sf.read(result["audio"], always_2d=True)
    original, _ = sf.read(str(source), always_2d=True)
    assert output_rate == rate and mixed.shape == original.shape
    actual_background = mixed - original * result["mixing"]["output_gain"]
    measured = 10 * np.log10(np.mean(original ** 2) / np.mean(actual_background ** 2))
    assert measured == pytest.approx(27, abs=0.1)
    assert result["mixing"]["aggregate_snr_db"] == pytest.approx(27)
    assert np.max(np.abs(mixed)) <= config["output"]["peak"]
    assert file_hash(source) == source_hash
    config["output"]["dir"] = str(tmp_path / "again")
    initialize(config, {"noise": pool})
    repeated = process_record(record)
    assert repeated["status"] == "success", repeated
    assert repeated["sha256"] == result["sha256"]
    assert repeated["backgrounds"] == result["backgrounds"]
