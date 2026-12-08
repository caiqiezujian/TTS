"""NumPy implementation of Kaldi's additive-noise scaling and scheduling.

Reference: kaldi-asr/kaldi, src/featbin/wav-reverberate.cc, AddNoise().
Without a room impulse response, Kaldi measures the power of the whole clean
recording and the whole supplied noise, scales each noise separately to its
requested SNR, then adds the overlapping samples at int(start_seconds * rate).

This module follows that recipe; it does not call Kaldi and is not a bit-exact
port. It uses normalized floating-point waveforms, float64 energy calculations,
explicit errors for zero energy (instead of Kaldi's PCM-scale FLT_EPSILON), an
optional background-only peak reduction, and common attenuation when needed
to prevent clipping. For multiple clean
channels one shared RMS/gain preserves their relative levels. Background
repetition, random cropping and resampling belong to the caller.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def _waveform(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric audio samples")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError(f"{name} must have nonempty [frames, channels] shape")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite audio samples")
    return array


def _rms(array):
    # Scaling before squaring also handles extremely quiet floating-point WAVs.
    maximum = float(np.max(np.abs(array)))
    if not maximum:
        return 0.0
    return maximum * math.sqrt(float(np.mean(np.square(array / maximum))))


def _snr(signal_rms, noise_rms):
    if noise_rms == 0:
        return None  # JSON-safe representation of infinite/no-noise SNR.
    return 20.0 * (math.log10(signal_rms) - math.log10(noise_rms))


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def mix(clean, sample_rate, noises, peak=0.98, background_peak_ratio=None):
    """Return ``(mixed_float32_audio, metadata)`` without mutating inputs.

    ``clean`` may be [frames] or [frames, channels]; output retains its shape.
    Each noise mapping requires ``audio`` and ``snr_db``, with optional
    ``start_seconds`` (default 0) and ``source``. Noise has either one channel
    (broadcast to every clean channel) or the same channel count as clean.

    SNR for each layer is relative to the original whole clean recording,
    never to the signal already containing previous layers. Therefore several
    layers can have a stronger combined background; ``aggregate_snr_db``
    reports its actual full-recording ratio, accounting for correlation and
    the portions that actually overlap. No active-speech/VAD weighting is used.

    Optional ``background_peak_ratio`` limits the combined background peak to
    this fraction of the whole clean recording's peak. It only reduces the
    background, applying one gain to all layers. Actual SNR can therefore be
    higher than requested. None retains the original Kaldi-style SNR result.

    ``full_noise_snr_db`` measures the whole scaled background before clipping
    it to the clean duration. ``overlap_snr_db`` uses only samples actually
    added. The speech RMS reference remains the whole clean recording for
    both measures. Outside-duration layers are listed as skipped. Silent clean
    or noise inputs are errors because their requested SNR is undefined.
    """
    original_ndim = np.asarray(clean).ndim
    speech = _waveform(clean, "clean")
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    ceiling = _number(peak, "peak")
    if not 0 < ceiling <= 1:
        raise ValueError("peak must be greater than 0 and at most 1")
    # Stay below the requested peak even after rounding float64 to float32.
    safe_ceiling = float(np.nextafter(np.float32(ceiling), np.float32(0)))
    if safe_ceiling <= 0:
        raise ValueError("peak is too small to represent safely in float32")
    if background_peak_ratio is not None:
        background_peak_ratio = _number(background_peak_ratio, "background_peak_ratio")
        if not 0 < background_peak_ratio <= 1:
            raise ValueError("background_peak_ratio must be greater than 0 and at most 1")
    if not isinstance(noises, Sequence) or isinstance(noises, (str, bytes)) or not noises:
        raise ValueError("noises must be a nonempty sequence of background layers")
    clean_rms = _rms(speech)
    if not clean_rms:
        raise ValueError("clean audio is silent; SNR is undefined")

    background = np.zeros_like(speech)
    layers = []
    for index, item in enumerate(noises):
        if not isinstance(item, Mapping):
            raise ValueError(f"noise[{index}] must be a mapping")
        if "audio" not in item or "snr_db" not in item:
            raise ValueError(f"noise[{index}] requires audio and snr_db")
        noise = _waveform(item["audio"], f"noise[{index}]")
        if noise.shape[1] not in (1, speech.shape[1]):
            raise ValueError(f"noise[{index}] channels must be 1 or match clean channels")
        snr_db = _number(item["snr_db"], f"noise[{index}].snr_db")
        start = _number(item.get("start_seconds", 0), f"noise[{index}].start_seconds")
        if start < 0 or not math.isfinite(start * sample_rate):
            raise ValueError(f"noise[{index}].start_seconds must be nonnegative and representable")
        offset = int(start * sample_rate)
        noise_rms = _rms(noise)
        if not noise_rms:
            raise ValueError(f"noise[{index}] audio is silent; SNR is undefined")
        try:
            factor = (clean_rms / noise_rms) * 10.0 ** (-snr_db / 20.0)
        except OverflowError as exc:
            raise ValueError(f"noise[{index}] SNR produces an unrepresentable gain") from exc
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError(f"noise[{index}] SNR produces an unrepresentable gain")
        scaled = noise * factor
        if not np.isfinite(scaled).all():
            raise ValueError(f"noise[{index}] scaled audio is non-finite")
        scaled_rms = _rms(scaled)
        count = max(0, min(speech.shape[0] - offset, noise.shape[0]))
        overlap_rms = _rms(scaled[:count]) if count else 0.0
        layer = {
            "source": str(item.get("source", "")),
            "requested_snr_db": snr_db,
            "full_noise_snr_db": _snr(clean_rms, scaled_rms),
            "overlap_snr_db": _snr(clean_rms, overlap_rms),
            "start_sample": offset,
            "start_seconds": offset / sample_rate,
            "noise_frames": noise.shape[0],
            "mixed_frames": count,
            "noise_gain": factor,
            "noise_rms_before": noise_rms,
            "noise_rms_after": scaled_rms,
        }
        if count:
            background[offset:offset + count] += scaled[:count]
        else:
            layer["skipped_reason"] = "starts_after_clean_audio"
        layers.append(layer)

    if not np.isfinite(background).all():
        raise ValueError("combined background is non-finite")
    clean_peak = float(np.max(np.abs(speech)))
    background_peak_before = float(np.max(np.abs(background)))
    background_gain = 1.0
    if background_peak_ratio is not None and background_peak_before:
        target_peak = math.nextafter(clean_peak * background_peak_ratio, 0.0)
        background_gain = min(1.0, target_peak / background_peak_before)
    if background_gain < 1.0:
        background *= background_gain
        snr_increase = -20.0 * math.log10(background_gain) if background_gain else None
        for layer in layers:
            layer["noise_gain"] *= background_gain
            layer["noise_rms_after"] *= background_gain
            layer["full_noise_snr_db"] = _snr(clean_rms, layer["noise_rms_after"])
            if layer["overlap_snr_db"] is not None:
                layer["overlap_snr_db"] = layer["overlap_snr_db"] + snr_increase if snr_increase is not None else None
    mixed = speech + background
    if not np.isfinite(mixed).all():
        raise ValueError("combined audio is non-finite")
    background_rms = _rms(background)
    peak_before = float(np.max(np.abs(mixed)))
    output_gain = min(1.0, safe_ceiling / peak_before) if peak_before else 1.0
    result = np.asarray(mixed * output_gain, dtype=np.float32)
    metadata = {
        "energy_reference": "whole_clean_and_whole_supplied_noise",
        "channel_policy": "shared_rms_gain_mono_noise_broadcast",
        "clean_rms": clean_rms,
        "clean_peak": clean_peak,
        "background_rms": background_rms,
        "background_peak_ratio": background_peak_ratio,
        "background_gain": background_gain,
        "background_peak_before": background_peak_before,
        "background_peak_after": float(np.max(np.abs(background))),
        "aggregate_snr_db": _snr(clean_rms, background_rms),
        "output_gain": output_gain,
        "peak_before": peak_before,
        "peak_after": float(np.max(np.abs(result))),
        "layers": layers,
    }
    return (result[:, 0] if original_ndim == 1 else result), metadata
