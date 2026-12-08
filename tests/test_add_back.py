"""Real CPU CLI/process-pool integration for batch background augmentation."""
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

from add_back.data import load_config, prepare


PROJECT = Path(__file__).resolve().parents[1]


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_audio(path, rate, seconds, stereo=False, silent=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    time = np.arange(round(rate * seconds)) / rate
    audio = 0.2 * np.sin(2 * np.pi * 317 * time) + 0.025 * np.cos(2 * np.pi * 713 * time)
    if silent:
        audio[:] = 0
    if stereo:
        audio = np.stack([audio, 0.6 * audio], axis=1)
    sf.write(str(path), audio, rate, subtype="PCM_16")


@pytest.fixture
def workspace(tmp_path):
    source = tmp_path / "source audio"
    voices = tmp_path / "musan"
    output = tmp_path / "mixed audio"
    write_audio(source / "5kXrj4PuriE_237.51_266.46_text1.wav", 24000, 0.47)
    write_audio(source / "nested" / "中文 text2.flac", 24000, 0.63, stereo=True)
    write_audio(source / "segments" / "internal.wav", 24000, 0.1)
    for category in ("noise", "music", "speech"):
        write_audio(voices / category / "short.wav", 16000, 0.08)
    config = yaml.safe_load((PROJECT / "add_back/config.yaml").read_text(encoding="utf-8"))
    config["input"]["dir"] = "source audio"
    # Keep these integration tests as regression coverage for the categorized
    # MUSAN configuration accepted before the arbitrary-folder interface.
    config["input"]["exclude_dirs"] = ["segments"]
    config["background"]["root"] = "musan"
    config["background"].pop("snr_db", None)
    config["background"].pop("layout", None)  # Legacy YAML infers MUSAN layout.
    config["background"].pop("short_audio", None)  # Legacy short audio repeats.
    config["background"]["categories"] = {
        "noise": {"weight": 1.0, "mode": "background", "snr_db": [25, 30],
                  "snr_mode": "uniform", "count": [1]},
    }
    config["output"]["dir"] = "mixed audio"
    config["runtime"].update(workers=2, progress_every=1)
    config_path = tmp_path / "config.yaml"
    probe = tmp_path / "import_probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(
        "import builtins, os\n"
        "original_import = builtins.__import__\n"
        "def guarded(name, *args, **kwargs):\n"
        "    if name.split('.')[0] in {'torch', 'torchaudio', 'vllm', 'vllm_omni'}:\n"
        "        with open(os.environ['ADD_BACK_GPU_SENTINEL'], 'a') as handle: handle.write(name + '\\n')\n"
        "        raise RuntimeError('GPU/model dependency imported: ' + name)\n"
        "    return original_import(name, *args, **kwargs)\n"
        "builtins.__import__ = guarded\n",
        encoding="utf-8",
    )
    return {"root": tmp_path, "input": source, "background": voices, "output": output,
            "config": config, "path": config_path, "probe": probe}


def save_config(workspace):
    workspace["path"].write_text(yaml.safe_dump(workspace["config"], allow_unicode=True), encoding="utf-8")


def run_cli(workspace, *args):
    save_config(workspace)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(workspace["probe"]) + os.pathsep + environment.get("PYTHONPATH", "")
    environment["ADD_BACK_GPU_SENTINEL"] = str(workspace["root"] / "gpu-imports.txt")
    environment["PYTHONIOENCODING"] = "utf-8"
    process = subprocess.run(
        [sys.executable, str(PROJECT / "add_back/run.py"), "--config", str(workspace["path"]), *args],
        cwd=str(workspace["root"]), env=environment, text=True, encoding="utf-8", capture_output=True, timeout=60,
    )
    assert not (workspace["root"] / "gpu-imports.txt").exists(), process.stdout + process.stderr
    return process


def assert_success(process):
    assert process.returncode == 0, process.stdout + process.stderr


def summary(output):
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


def manifest(output):
    return [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]


def original_hashes(workspace):
    return {str(path): checksum(path) for directory in (workspace["input"], workspace["background"])
            for path in directory.rglob("*") if path.is_file()}


def test_dry_run_uses_config_relative_paths_skips_segments_and_writes_nothing(workspace):
    before = original_hashes(workspace)
    process = run_cli(workspace, "--dry-run")
    assert_success(process)
    report = json.loads(process.stdout)
    assert report["records"] == 2
    assert report["workers"] == 2
    assert report["background_files"] == {"noise": 1}
    assert {Path(row["audio"]).relative_to(workspace["output"]).as_posix() for row in report["output_examples"]} == {
        "5kXrj4PuriE_237.51_266.46_text1.wav", "nested/中文 text2.wav"}
    assert not workspace["output"].exists()
    assert original_hashes(workspace) == before


@pytest.mark.parametrize("background_seconds", [0.08, 1.2])
def test_process_pool_preserves_geometry_names_snr_and_originals(workspace, background_seconds):
    write_audio(workspace["background"] / "noise/short.wav", 16000, background_seconds)
    before = original_hashes(workspace)
    process = run_cli(workspace, "--workers", "2")
    assert_success(process)
    report = summary(workspace["output"])
    assert (report["total"], report["success"], report["failed"], report["processed"], report["skipped"]) == (2, 2, 0, 2, 0)
    rows = manifest(workspace["output"])
    assert len(rows) == 2
    assert not (workspace["output"] / "segments").exists()
    for row in rows:
        clean, rate = sf.read(row["input"], always_2d=True)
        mixed, mixed_rate = sf.read(row["audio"], always_2d=True)
        assert Path(row["audio"]).relative_to(workspace["output"]).as_posix() == row["relative_output"]
        assert mixed.shape == clean.shape
        assert (row["sample_rate"], mixed_rate, rate) == (24000, 24000, 24000)
        assert row["frames"] == len(clean)
        assert row["channels"] == clean.shape[1]
        assert np.max(np.abs(mixed)) <= workspace["config"]["output"]["peak"]
        assert row["category"] == "noise" and row["mode"] == "background"
        background = row["backgrounds"][0]
        assert background["source_sample_rate"] == 16000
        if background_seconds < 0.1:
            assert background["repeats"] > 1
        else:
            assert background["repeats"] == 1
            assert 0 <= background["source_offset_frames"] < round(background_seconds * 16000)
        expected_snr = background["snr_db"]
        assert 25 <= expected_snr <= 30
        actual_background = mixed - clean * row["mixing"]["output_gain"]
        measured_snr = 10 * np.log10(np.mean((clean * row["mixing"]["output_gain"]) ** 2) / np.mean(actual_background ** 2))
        assert measured_snr == pytest.approx(expected_snr, abs=0.1)  # Includes final PCM16 rounding.
        assert row["mixing"]["aggregate_snr_db"] == pytest.approx(expected_snr)
        assert checksum(row["audio"]) == row["sha256"]
    assert original_hashes(workspace) == before


def test_resume_and_repair_only_missing_or_corrupted_outputs(workspace):
    assert_success(run_cli(workspace))
    rows = manifest(workspace["output"])
    hashes = {row["relative_output"]: row["sha256"] for row in rows}
    mtimes = {row["audio"]: Path(row["audio"]).stat().st_mtime_ns for row in rows}
    assert_success(run_cli(workspace))
    resumed = summary(workspace["output"])
    assert (resumed["processed"], resumed["skipped"]) == (0, 2)
    assert mtimes == {row["audio"]: Path(row["audio"]).stat().st_mtime_ns for row in rows}

    Path(rows[0]["audio"]).unlink()
    assert_success(run_cli(workspace))
    repaired = summary(workspace["output"])
    assert (repaired["processed"], repaired["skipped"]) == (1, 1)
    assert {row["relative_output"]: checksum(row["audio"]) for row in rows} == hashes

    # Keep header, duration and byte size valid: the content checksum must detect this.
    corrupted = Path(rows[1]["audio"])
    audio, rate = sf.read(str(corrupted), always_2d=True)
    audio[0, 0] = 0.4
    sf.write(str(corrupted), audio, rate, subtype="PCM_16")
    assert checksum(corrupted) != hashes[rows[1]["relative_output"]]
    assert_success(run_cli(workspace))
    assert (summary(workspace["output"])["processed"], summary(workspace["output"])["skipped"]) == (1, 1)
    assert checksum(corrupted) == hashes[rows[1]["relative_output"]]


def test_fixed_seed_outputs_do_not_depend_on_worker_count(workspace):
    first = workspace["root"] / "one-worker"
    second = workspace["root"] / "two-workers"
    assert_success(run_cli(workspace, "--workers", "1", "--output-dir", str(first)))
    assert_success(run_cli(workspace, "--workers", "2", "--output-dir", str(second)))
    one = manifest(first)
    two = manifest(second)
    assert [row["sha256"] for row in one] == [row["sha256"] for row in two]
    assert [row["backgrounds"] for row in one] == [row["backgrounds"] for row in two]
    assert summary(first)["fingerprint"] == summary(second)["fingerprint"]


@pytest.mark.parametrize("category", ["noise", "speech"])
def test_kaldi_profile_executes_foreground_events_and_babble(workspace, category):
    recipe = yaml.safe_load((PROJECT / "add_back/config.kaldi_voxceleb.yaml").read_text(encoding="utf-8"))
    workspace["config"]["background"]["categories"] = recipe["background"]["categories"]
    workspace["config"]["background"]["max_peak_ratio"] = recipe["background"].get("max_peak_ratio")
    for name, settings in workspace["config"]["background"]["categories"].items():
        settings["weight"] = 1 if name == category else 0
    for path in workspace["input"].rglob("*.wav"):
        if "segments" not in path.parts:
            write_audio(path, 24000, 2.5)
    assert_success(run_cli(workspace))
    rows = manifest(workspace["output"])
    assert all(row["category"] == category for row in rows)
    for row in rows:
        assert all(bg["snr_db"] in recipe["background"]["categories"][category]["snr_db"] for bg in row["backgrounds"])
        clean, rate = sf.read(row["input"], always_2d=True)
        mixed, mixed_rate = sf.read(row["audio"], always_2d=True)
        assert mixed_rate == rate and mixed.shape == clean.shape
        if category == "speech":
            assert 3 <= len(row["backgrounds"]) <= 7
            assert all(bg["start_seconds"] == 0 for bg in row["backgrounds"])
        else:
            starts = [bg["start_seconds"] for bg in row["backgrounds"]]
            assert starts[0] == 0
            if len(clean) == 60000:
                assert starts == pytest.approx([0, 1.08, 2.16])
            # Between the first event and the next one there must be clean-only audio.
            begin, end = round(0.1 * rate), min(round(1 * rate), len(clean))
            np.testing.assert_allclose(mixed[begin:end], clean[begin:end] * row["mixing"]["output_gain"], atol=1 / 32768)


def test_same_stem_different_formats_fail_before_output(workspace):
    original = next(workspace["input"].glob("*.wav"))
    audio, rate = sf.read(str(original))
    sf.write(str(original.with_suffix(".flac")), audio, rate)
    process = run_cli(workspace, "--dry-run")
    assert process.returncode == 1
    assert "Duplicate output filename" in process.stderr
    assert not workspace["output"].exists()


@pytest.mark.parametrize("output_kind", ["same", "child", "parent"])
def test_overlapping_input_and_output_are_rejected(workspace, output_kind):
    destinations = {"same": workspace["input"], "child": workspace["input"] / "mixed", "parent": workspace["root"]}
    before = original_hashes(workspace)
    process = run_cli(workspace, "--output-dir", str(destinations[output_kind]), "--dry-run")
    assert process.returncode == 1
    assert "output.dir must be separate" in process.stderr
    assert original_hashes(workspace) == before


def test_empty_background_pool_is_reported_before_output(workspace):
    (workspace["background"] / "noise/short.wav").unlink()
    process = run_cli(workspace, "--dry-run")
    assert process.returncode == 1
    assert "contains no audio" in process.stderr
    assert not workspace["output"].exists()


@pytest.mark.parametrize("weight", [-1, float("nan"), 0])
def test_invalid_or_all_zero_weights_are_rejected(workspace, weight):
    workspace["config"]["background"]["categories"]["noise"]["weight"] = weight
    save_config(workspace)
    with pytest.raises(ValueError, match="weight|positive weight"):
        prepare(load_config(workspace["path"]))
    assert not workspace["output"].exists()


def test_silent_input_fails_with_nonzero_exit_and_preserves_other_results(workspace):
    path = next(workspace["input"].glob("*.wav"))
    write_audio(path, 24000, 0.47, silent=True)
    before = original_hashes(workspace)
    process = run_cli(workspace)
    assert process.returncode == 1
    report = summary(workspace["output"])
    assert (report["success"], report["failed"]) == (1, 1)
    failed = next(row for row in manifest(workspace["output"]) if row["status"] == "failed")
    assert "silent" in failed["error"]
    assert not (workspace["output"] / path.name).exists()
    assert original_hashes(workspace) == before


def test_unowned_existing_output_is_not_overwritten(workspace):
    workspace["output"].mkdir()
    destination = workspace["output"] / next(workspace["input"].glob("*.wav")).name
    destination.write_bytes(b"user file that must survive")
    before = destination.read_bytes()
    process = run_cli(workspace)
    assert process.returncode == 1
    assert "not owned" in process.stderr
    assert destination.read_bytes() == before
    assert not (workspace["output"] / ".add_back/plan.json").exists()


@pytest.mark.parametrize("reserved", ["manifest.jsonl", "summary.json"])
def test_audio_under_metadata_named_directory_is_rejected_before_output(workspace, reserved):
    write_audio(workspace["input"] / reserved / "record.wav", 24000, 0.1)
    process = run_cli(workspace, "--dry-run")
    assert process.returncode == 1
    assert "reserved output metadata" in process.stderr
    assert not workspace["output"].exists()
