"""The bundled folder-to-folder entry point works without a YAML file."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

from add_back import run as entry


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


def test_default_entry_uses_code_constants_without_loading_yaml(tmp_path, monkeypatch, capsys):
    source = tmp_path / "input"
    destination = tmp_path / "output"
    backgrounds = tmp_path / "backgrounds"
    make_audio(source / "sentence.wav", 24000, 0.3)
    make_audio(backgrounds / "noise" / "reference.wav", 16000, 0.4)
    monkeypatch.setattr(entry, "INPUT_DIR", str(source))
    monkeypatch.setattr(entry, "OUTPUT_DIR", str(destination))
    monkeypatch.setattr(entry, "BACKGROUND_DIR", backgrounds)
    monkeypatch.setattr(entry, "SNR_DB", (26.0, 28.0))
    monkeypatch.setattr(entry, "WORKERS", 3)
    monkeypatch.setattr(entry, "SEED", 123)

    def forbidden_yaml(*args, **kwargs):
        raise AssertionError("The default command must not read YAML configuration")

    monkeypatch.setattr(entry, "load_config", forbidden_yaml)
    config = entry.default_config()
    assert config["background"]["categories"]["noise"]["snr_db"] == [26.0, 28.0]
    assert config["seed"] == 123
    assert entry.main(["--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["records"] == 1
    assert report["workers"] == 3
    assert report["background_files"] == {"noise": 1}
    assert Path(report["output"]) == destination
    assert not destination.exists()


def test_help_shows_simple_folder_interface(tmp_path):
    process = invoke(tmp_path, "--help")
    assert process.returncode == 0, process.stdout + process.stderr
    assert "--input-dir" in process.stdout
    assert "--output-dir" in process.stdout
    assert "--dry-run" in process.stdout
    assert "--config" not in process.stdout
    assert "--workers" not in process.stdout


def test_real_cli_uses_bundled_backgrounds_and_writes_complete_audio(tmp_path):
    # The small library is versioned with the code; no network or external corpus.
    library = PROJECT / "add_back" / "backgrounds" / "noise"
    bundled = sorted(library.rglob("*.wav"))
    assert 10 <= len(bundled) <= 20, "The simple entry requires the bundled small background library"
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
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {path.relative_to(output) for path in output.rglob("*.wav")} == set(before)
    assert {path.relative_to(source): checksum(path) for path in source.rglob("*.wav")} == before
    for row in rows:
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
