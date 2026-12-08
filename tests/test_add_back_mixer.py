"""Signal-level tests of the independent Kaldi-style additive mixer."""
import json
import math

import numpy as np
import pytest

from add_back.mixer import mix


def rms(audio):
    return np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2))


def test_snr_matches_requested_ratio_and_preserves_audio_geometry():
    t = np.arange(24000) / 24000
    speech = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)[:, None]
    noise = np.random.default_rng(4).normal(0, 0.1, 24000).astype(np.float32)
    before_speech, before_noise = speech.copy(), noise.copy()
    result, report = mix(speech, 24000, [{"audio": noise, "snr_db": 27.0, "source": "noise.wav"}])
    measured = 20 * np.log10(rms(speech) / rms(result - speech))
    assert measured == pytest.approx(27, abs=2e-5)
    assert report["aggregate_snr_db"] == pytest.approx(27)
    assert report["layers"][0]["full_noise_snr_db"] == pytest.approx(27)
    assert report["output_gain"] == 1
    assert result.dtype == np.float32
    assert result.shape == speech.shape
    np.testing.assert_array_equal(speech, before_speech)
    np.testing.assert_array_equal(noise, before_noise)
    json.dumps(report, allow_nan=False)


def test_foreground_offset_truncates_without_recomputing_kaldi_noise_energy():
    clean = np.full(10, 0.2, dtype=np.float32)
    # Only its quieter first two samples overlap, but all four determine gain.
    noise = np.array([0.1, 0.1, 0.4, 0.4], dtype=np.float32)
    result, report = mix(clean, 10, [{"audio": noise, "snr_db": 20, "start_seconds": 0.89}])
    gain = rms(clean) / rms(noise) * 0.1
    expected = clean.copy()
    expected[8:] += noise[:2] * gain
    np.testing.assert_allclose(result, expected, atol=1e-8)
    layer = report["layers"][0]
    assert layer["start_sample"] == 8
    assert layer["mixed_frames"] == 2
    assert layer["full_noise_snr_db"] == pytest.approx(20)
    assert layer["overlap_snr_db"] > 20
    assert report["aggregate_snr_db"] > layer["overlap_snr_db"]


def test_multi_channel_shared_noise_retains_stereo_image():
    clean = np.array([[0.2, 0.1], [-0.2, -0.1]] * 500, dtype=np.float32)
    noise = np.full(1000, 0.1)
    result, report = mix(clean, 16000, [{"audio": noise, "snr_db": 25}])
    assert result.shape == clean.shape
    np.testing.assert_allclose(result[:, 0] - clean[:, 0], result[:, 1] - clean[:, 1], atol=1e-8)
    assert report["aggregate_snr_db"] == pytest.approx(25)


def test_multiple_layers_measure_combined_energy_including_correlation():
    clean = np.full((100, 1), 0.2)
    noise = np.full((100, 1), 0.1)
    _, report = mix(clean, 8000, [{"audio": noise, "snr_db": 20}, {"audio": noise, "snr_db": 20}])
    assert all(layer["full_noise_snr_db"] == pytest.approx(20) for layer in report["layers"])
    assert report["aggregate_snr_db"] == pytest.approx(20 - 20 * math.log10(2))


def test_cancelled_noise_has_json_safe_metadata():
    clean = np.full(100, 0.2)
    noise = np.full(100, 0.1)
    result, report = mix(clean, 8000, [{"audio": noise, "snr_db": 20}, {"audio": -noise, "snr_db": 20}])
    np.testing.assert_allclose(result, clean)
    assert report["aggregate_snr_db"] is None
    json.dumps(report, allow_nan=False)


def test_peak_protection_is_common_attenuation_not_hard_clipping():
    clean = np.array([0.95, 0.25, -0.7, 0.1], dtype=np.float32)
    noise = np.array([0.95, 0.25, -0.7, 0.1], dtype=np.float32)
    result, report = mix(clean, 24000, [{"audio": noise, "snr_db": 0}], peak=0.9)
    assert report["output_gain"] < 1
    assert np.max(np.abs(result)) <= 0.9
    np.testing.assert_allclose(result, clean * 2 * report["output_gain"], atol=1e-7)
    assert report["aggregate_snr_db"] == pytest.approx(0)


def test_outside_audio_layer_is_ignored_and_length_is_unchanged():
    clean = np.full((100, 1), 0.2)
    result, report = mix(clean, 100, [{"audio": np.ones(30), "snr_db": 20, "start_seconds": 1}])
    np.testing.assert_allclose(result, clean)
    assert report["layers"][0]["mixed_frames"] == 0
    assert report["layers"][0]["skipped_reason"] == "starts_after_clean_audio"
    assert report["aggregate_snr_db"] is None


@pytest.mark.parametrize("clean,noise,error", [
    (np.zeros(10), np.ones(10), "clean audio is silent"),
    (np.ones(10), np.zeros(10), "noise.*audio is silent"),
    (np.array([0.1, np.nan]), np.ones(10), "non-finite"),
    (np.ones(10), np.array([0.1, np.inf]), "non-finite"),
    (np.array([]), np.ones(10), "nonempty"),
    (np.ones((5, 2)), np.ones((5, 3)), "channels"),
])
def test_invalid_waveforms_raise_instead_of_writing_silent_or_broken_audio(clean, noise, error):
    with pytest.raises(ValueError, match=error):
        mix(clean, 24000, [{"audio": noise, "snr_db": 25}])


@pytest.mark.parametrize("field,value", [("snr_db", float("nan")), ("snr_db", float("inf")),
                                         ("start_seconds", -1), ("start_seconds", float("inf"))])
def test_invalid_layer_parameters_raise(field, value):
    layer = {"audio": np.ones(100), "snr_db": 20, "start_seconds": 0}
    layer[field] = value
    with pytest.raises(ValueError):
        mix(np.full(100, 0.2), 100, [layer])


@pytest.mark.parametrize("peak", [0, -1, 1.1, float("nan"), float("inf")])
def test_invalid_peak_rejected(peak):
    with pytest.raises(ValueError, match="peak"):
        mix(np.ones(100), 100, [{"audio": np.ones(100), "snr_db": 20}], peak=peak)


def test_extremely_quiet_nonzero_audio_has_stable_snr():
    clean = np.full(100, 1e-15)
    noise = np.full(100, 1e-20)
    result, report = mix(clean, 100, [{"audio": noise, "snr_db": 30}])
    assert np.isfinite(result).all()
    assert report["aggregate_snr_db"] == pytest.approx(30)
    assert report["output_gain"] == 1


def test_background_peak_guard_prevents_a_quiet_rms_impulse_from_masking_speech():
    speech = np.full(16000, 0.1, dtype=np.float32)
    noise = np.zeros(16000, dtype=np.float32)
    noise[8000] = 1
    unguarded, original = mix(speech, 16000, [{"audio": noise, "snr_db": 25}])
    guarded, report = mix(speech, 16000, [{"audio": noise, "snr_db": 25}], background_peak_ratio=0.25)
    assert np.max(np.abs(unguarded - speech)) > np.max(np.abs(speech))
    assert report["background_gain"] < 1
    assert report["output_gain"] == 1
    assert report["background_peak_after"] <= report["clean_peak"] * 0.25
    assert np.max(np.abs(guarded - speech)) <= np.max(np.abs(speech)) * 0.25 + 1e-8
    measured_snr = 20 * np.log10(rms(speech) / rms(guarded - speech))
    assert measured_snr >= 25
    assert report["aggregate_snr_db"] == pytest.approx(measured_snr, abs=1e-5)
    before, after = original["layers"][0], report["layers"][0]
    assert after["requested_snr_db"] == 25
    assert after["noise_gain"] == pytest.approx(before["noise_gain"] * report["background_gain"])
    assert after["noise_rms_after"] == pytest.approx(before["noise_rms_after"] * report["background_gain"])
    assert after["full_noise_snr_db"] == pytest.approx(measured_snr, abs=1e-5)
    assert after["overlap_snr_db"] == pytest.approx(measured_snr, abs=1e-5)
    np.testing.assert_array_equal(guarded[:8000], speech[:8000])


def test_background_peak_guard_scales_all_layers_together_and_preserves_clean_audio():
    speech = np.full(1000, 0.1, dtype=np.float32)
    noise_a = np.zeros(1000)
    noise_a[100] = 1.0
    noise_b = np.zeros(1000)
    noise_b[700] = 1.0
    layers = [{"audio": noise_a, "snr_db": 20}, {"audio": noise_b, "snr_db": 25}]
    baseline, original = mix(speech, 1000, layers)
    guarded, report = mix(speech, 1000, layers, background_peak_ratio=0.25)
    assert report["output_gain"] == 1
    assert report["background_peak_after"] <= report["clean_peak"] * 0.25
    np.testing.assert_allclose(guarded - speech, (baseline - speech) * report["background_gain"], atol=1e-8)
    for before, after in zip(original["layers"], report["layers"]):
        assert after["requested_snr_db"] == before["requested_snr_db"]
        assert after["noise_gain"] == pytest.approx(before["noise_gain"] * report["background_gain"])
        assert after["full_noise_snr_db"] > before["full_noise_snr_db"]


def test_background_peak_guard_can_leave_continuous_low_noise_unchanged():
    speech = np.full(100, 0.2)
    noises = [{"audio": np.full(100, 0.1), "snr_db": 25}]
    baseline, _ = mix(speech, 100, noises)
    guarded, report = mix(speech, 100, noises, background_peak_ratio=0.25)
    np.testing.assert_array_equal(guarded, baseline)
    assert report["background_gain"] == 1
    assert report["aggregate_snr_db"] == pytest.approx(25)


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_background_peak_ratio_rejected(ratio):
    with pytest.raises(ValueError, match="background_peak_ratio"):
        mix(np.full(100, 0.2), 100, [{"audio": np.ones(100), "snr_db": 25}], background_peak_ratio=ratio)
