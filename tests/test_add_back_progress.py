"""Observable progress during scans, long waits and small CPU batches."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest
import soundfile as sf
import yaml

from add_back import data
from add_back.progress import Progress


PROJECT = Path(__file__).resolve().parents[1]


class FlushedLog(io.StringIO):
    """Signal only after a repeated matching line is flushed to the stream."""

    def __init__(self, needle):
        super().__init__()
        self.needle = needle
        self.repeated = threading.Event()

    def flush(self):
        if sum(self.needle in line for line in self.getvalue().splitlines()) >= 2:
            self.repeated.set()
        super().flush()


def write_audio(path, frequency=251):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.arange(3200) / 16000
    sf.write(str(path), 0.15 * np.sin(2 * np.pi * frequency * samples), 16000, subtype="PCM_16")


@pytest.fixture
def workspace(tmp_path):
    source = tmp_path / "input"
    background = tmp_path / "backgrounds" / "nested" / "background.wav"
    write_audio(source / "first.wav")
    write_audio(source / "second.wav", 317)
    write_audio(background, 713)
    settings = yaml.safe_load((PROJECT / "add_back/config.yaml").read_text(encoding="utf-8"))
    settings["input"]["dir"] = str(source)
    settings["background"]["root"] = str(background.parents[1])
    settings["output"]["dir"] = str(tmp_path / "output")
    settings["runtime"].update(workers=1, progress_every=100, progress_interval_seconds=3600)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path, settings, background


def cli(path, *options):
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(PROJECT / "add_back/run.py"), "--config", str(path), *options],
        cwd=path.parent, env=environment, text=True, encoding="utf-8", capture_output=True, timeout=60,
    )


@pytest.mark.parametrize("raise_error", [False, True])
def test_heartbeat_is_flushed_without_completed_work_and_stops_on_exit(monkeypatch, raise_error):
    message = "completed=0/2; oldest_unfinished=slow.wav"
    stream = FlushedLog(message)
    monkeypatch.setattr(sys, "stderr", stream)
    progress = Progress(interval_seconds=0.03)
    try:
        with progress:
            progress("mixing", message)
            assert "[mixing]" in stream.getvalue()  # The initial log is immediate.
            assert stream.repeated.wait(5), stream.getvalue()
            if raise_error:
                raise RuntimeError("test failure during a long operation")
    except RuntimeError:
        assert raise_error
    assert not progress._thread.is_alive(), "Progress thread must close on success and exceptions"
    assert "completed=1/2" not in stream.getvalue()  # A heartbeat does not claim completed work.


@pytest.mark.parametrize("kind", ["input", "background"])
def test_blocked_header_scan_reports_the_current_file_before_it_returns(workspace, monkeypatch, kind):
    path, settings, background = workspace
    config = data.load_config(path)
    target = Path(settings["input"]["dir"]) / "first.wav" if kind == "input" else background
    entered, release = threading.Event(), threading.Event()
    stream = FlushedLog(str(target))
    monkeypatch.setattr(sys, "stderr", stream)
    original = data.audio_identity
    failures = []
    plans = []

    def delayed_identity(audio):
        if Path(audio) == target:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test timed out waiting to release metadata read")
        return original(audio)

    def scan():
        try:
            with Progress(interval_seconds=0.03) as progress:
                plans.append(data.prepare(config, progress=progress))
        except Exception as exc:
            failures.append(exc)

    monkeypatch.setattr(data, "audio_identity", delayed_identity)
    worker = threading.Thread(target=scan, daemon=True)
    worker.start()
    try:
        assert entered.wait(5), (failures, stream.getvalue())
        assert stream.repeated.wait(5), stream.getvalue()
        assert f"[scan-{kind}]" in stream.getvalue()
        assert not plans  # Logs are visible while the read is still blocked.
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert not failures, failures
    assert len(plans[0]["records"]) == 2


def test_dry_run_logs_phases_to_stderr_without_polluting_json(workspace):
    path, settings, _ = workspace
    process = cli(path, "--dry-run")
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout)
    assert report["records"] == 2
    assert report["background_files"] == {"noise": 1}
    assert process.stderr.startswith("[startup]"), process.stderr
    for phase in ("config", "scan-input", "scan-background", "plan", "finish"):
        assert f"[{phase}]" in process.stderr
    assert not Path(settings["output"]["dir"]).exists()


def test_small_batch_logs_first_completion_and_resume_before_100_files(workspace):
    path, settings, _ = workspace
    # With a one-hour time interval and a 100-file threshold, the first result
    # must be printed explicitly rather than relying on a timer/count threshold.
    process = cli(path)
    assert process.returncode == 0, process.stdout + process.stderr
    for phase in ("startup", "scan-input", "scan-background", "output", "resume", "workers", "mixing", "finish"):
        assert f"[{phase}]" in process.stderr
    assert "completed=0/2" in process.stderr
    assert "completed=1/2" in process.stderr
    assert "completed=2/2" in process.stderr
    assert "oldest_unfinished=" in process.stderr
    assert "since_last_completion=" in process.stderr
    output = Path(settings["output"]["dir"])
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert (report["processed"], report["success"], report["failed"]) == (2, 2, 0)

    resumed = cli(path)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert "[resume]" in resumed.stderr and "valid=2; pending=0" in resumed.stderr
    report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert (report["processed"], report["skipped"]) == (0, 2)


def test_logging_settings_do_not_invalidate_existing_plans(workspace):
    path, _, _ = workspace
    config = data.load_config(path)
    before = data.prepare(config)
    config["runtime"].update(progress_interval_seconds=0.1, progress_every=1)
    after = data.prepare(config)
    assert before == after


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "five"])
def test_invalid_progress_interval_is_rejected_before_output(workspace, value):
    path, settings, _ = workspace
    settings["runtime"]["progress_interval_seconds"] = value
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="progress_interval_seconds"):
        data.load_config(path)
    assert not Path(settings["output"]["dir"]).exists()
