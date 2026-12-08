"""Config-driven folder augmentation with arbitrary nested background audio."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
import yaml

from add_back import run as entry
from add_back.data import load_config, prepare


PROJECT = Path(__file__).resolve().parents[1]


def make_audio(path, rate, seconds, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.arange(round(rate * seconds), dtype=np.float64) / rate
    audio = 0.15 * np.sin(2 * np.pi * 251 * samples)
    if channels > 1:
        audio = np.stack([audio, audio * 0.6], axis=1)
    sf.write(str(path), audio, rate, subtype="PCM_16")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invoke(tmp_path, *args):
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(PROJECT / "add_back/run.py"), *map(str, args)],
        cwd=tmp_path, env=environment, text=True, encoding="utf-8",
        capture_output=True, timeout=60,
    )


def config_file(root, snr=(25, 30)):
    settings = yaml.safe_load((PROJECT / "add_back/config.yaml").read_text(encoding="utf-8"))
    settings["input"]["dir"] = "input"
    settings["output"]["dir"] = "output"
    settings["background"].update(root="backgrounds", snr_db=list(snr))
    settings["runtime"].update(workers=2, progress_every=1)
    path = root / "settings.yaml"
    path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    return path, settings


def manifest(output):
    return [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]


def test_default_entry_reads_yaml_and_resolves_paths_from_config(tmp_path, monkeypatch, capsys):
    source = tmp_path / "input"
    destination = tmp_path / "output"
    make_audio(source / "sentence.wav", 24000, 0.3)
    make_audio(tmp_path / "backgrounds" / "reference.wav", 16000, 0.4)
    path, settings = config_file(tmp_path, snr=(26, 28))
    monkeypatch.setattr(entry, "DEFAULT_CONFIG", path)
    elsewhere = tmp_path / "unrelated working directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert entry.main(["--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["records"] == 1
    assert report["workers"] == settings["runtime"]["workers"]
    assert report["background_files"] == {"noise": 1}
    assert Path(report["output"]) == destination
    assert not destination.exists()


def test_help_exposes_config_and_folder_overrides(tmp_path):
    process = invoke(tmp_path, "--help")
    assert process.returncode == 0, process.stdout + process.stderr
    for option in ("--config", "--input-dir", "--output-dir", "--background-dir", "--workers", "--dry-run"):
        assert option in process.stdout


def test_real_cli_uses_bundled_backgrounds_and_writes_complete_audio(tmp_path):
    # Default YAML is resolved relative to run.py even from an unrelated cwd.
    library = PROJECT / "add_back" / "backgrounds" / "noise"
    bundled = sorted(library.rglob("*.wav"))
    assert bundled, "The default configuration requires the bundled background library"
    source, output = tmp_path / "input audio", tmp_path / "mixed audio"
    make_audio(source / "5kXrj4PuriE_237.51_266.46_text1.wav", 24000, 1.7)
    make_audio(source / "nested" / "中文 text2.wav", 16000, 0.63, channels=2)
    before = {path.relative_to(source): checksum(path) for path in source.rglob("*.wav")}
    options = ("--input-dir", source, "--output-dir", output)

    preview = invoke(tmp_path, *options, "--dry-run")
    assert preview.returncode == 0, preview.stdout + preview.stderr
    report = json.loads(preview.stdout)
    assert report["records"] == 2
    assert report["background_files"] == {"noise": len(bundled)}
    assert not output.exists()

    process = invoke(tmp_path, *options)
    assert process.returncode == 0, process.stdout + process.stderr
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert (summary["total"], summary["success"], summary["failed"]) == (2, 2, 0)
    assert {path.relative_to(output) for path in output.rglob("*.wav")} == set(before)
    assert {path.relative_to(source): checksum(path) for path in source.rglob("*.wav")} == before
    for row in manifest(output):
        clean, clean_rate = sf.read(row["input"], always_2d=True)
        mixed, mixed_rate = sf.read(row["audio"], always_2d=True)
        assert mixed_rate == clean_rate
        assert mixed.shape == clean.shape
        assert np.isfinite(mixed).all()
        assert not np.array_equal(clean, mixed)
        assert row["category"] == "noise"
        assert len(row["backgrounds"]) == 1
        assert library in Path(row["backgrounds"][0]["source"]).parents
        assert 25 <= row["backgrounds"][0]["snr_db"] <= 30
        assert row["mixing"]["aggregate_snr_db"] >= 25 - 1e-6


def test_recursive_background_pool_accepts_all_levels_and_category_names(tmp_path):
    source, background = tmp_path / "input", tmp_path / "backgrounds"
    make_audio(source / "nested" / "sentence.wav", 24000, 0.3)
    make_audio(source / "segments" / "also-input.wav", 24000, 0.2)
    relative_backgrounds = [
        "root.WAV", "arbitrary/deeply/nested/chinese.flac", "music/song.wav",
        "speech/talk.wav", "noise/environment.wav", ".hidden/reference.wav", ".hidden-file.wav",
    ]
    for name in relative_backgrounds:
        make_audio(background / name, 16000, 0.1)
    (background / "README.txt").write_text("Non-audio files are ignored.", encoding="utf-8")
    path, _ = config_file(tmp_path)
    config = load_config(path)
    plan = prepare(config)
    assert len(plan["records"]) == 2  # No implicit segments exclusion in the new default.
    assert set(plan["pools"]) == {"noise"}
    assert {Path(row["path"]).relative_to(background).as_posix() for row in plan["pools"]["noise"]} == set(relative_backgrounds)
    assert not (tmp_path / "output").exists()


def test_background_dir_override_uses_cwd_relative_path(tmp_path):
    make_audio(tmp_path / "input" / "sentence.wav", 24000, 0.3)
    make_audio(tmp_path / "custom library" / "level1" / "level2" / "clip.wav", 16000, 0.2)
    path, _ = config_file(tmp_path)  # Its configured backgrounds folder does not exist.
    process = invoke(tmp_path, "--config", path, "--background-dir", "custom library", "--dry-run")
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout)
    assert report["background_files"] == {"noise": 1}
    assert not (tmp_path / "output").exists()


def test_configured_snr_controls_measured_background_volume(tmp_path):
    make_audio(tmp_path / "input" / "sentence.wav", 24000, 1.3)
    make_audio(tmp_path / "backgrounds" / "clip.wav", 16000, 0.31)
    path, settings = config_file(tmp_path)
    settings["background"]["max_peak_ratio"] = None
    measured = []
    for snr in (20, 30):
        settings["background"]["snr_db"] = [snr, snr]
        settings["output"]["dir"] = "output-" + str(snr)
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        process = invoke(tmp_path, "--config", path)
        assert process.returncode == 0, process.stdout + process.stderr
        row = manifest(tmp_path / settings["output"]["dir"])[0]
        clean, _ = sf.read(row["input"], always_2d=True)
        mixed, _ = sf.read(row["audio"], always_2d=True)
        clean_scaled = clean * row["mixing"]["output_gain"]
        noise_rms = np.sqrt(np.mean((mixed - clean_scaled) ** 2))
        actual_snr = 20 * np.log10(np.sqrt(np.mean(clean_scaled ** 2)) / noise_rms)
        assert actual_snr == pytest.approx(snr, abs=0.1)
        assert row["mixing"]["aggregate_snr_db"] == pytest.approx(snr)
        measured.append(noise_rms)
    assert measured[0] / measured[1] == pytest.approx(np.sqrt(10), rel=0.01)


@pytest.mark.parametrize("field,value", [
    ("snr_db", [30, 20]), ("snr_db", [float("nan"), 30]),
    ("short_audio", "unknown"), ("layout", "unknown"),
])
def test_invalid_background_settings_fail_before_output(tmp_path, field, value):
    make_audio(tmp_path / "input" / "sentence.wav", 24000, 0.3)
    make_audio(tmp_path / "backgrounds" / "clip.wav", 16000, 0.2)
    path, settings = config_file(tmp_path)
    settings["background"][field] = value
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    process = invoke(tmp_path, "--config", path, "--dry-run")
    assert process.returncode != 0
    assert field in process.stderr
    assert not (tmp_path / "output").exists()
