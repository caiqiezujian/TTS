"""Observe a running ledger and test WAV publication during synthesis."""
import json
from pathlib import Path
import sys
import time

import pytest
import soundfile as sf

from tests.test_pipeline import FakeBackend, make_config
from tests.test_terms_pipeline import setup_terms
from tts_pipeline import progress
from tts_pipeline.config import validate_config
from tts_pipeline.data import prepare_jobs
from tts_pipeline.pipeline import run_pipeline
from tts_pipeline.storage import Ledger


def test_eta_uses_only_new_results_and_forgets_stalled_samples():
    rate = progress.Rate()
    assert rate.update(0, 50, 90) == (0, None)
    assert rate.update(10, 60, 90) == (1, 30)
    assert rate.update(200, 60, 90) == (0, None)
    assert rate.update(210, 59, 90) == (0, None)
    assert rate.update(220, 90, 90)[1] == 0
    assert progress.duration(None) == "--:--:--"
    assert progress.duration(3661.1) == "01:01:02"


def test_monitor_reads_live_wal_without_resetting_running_jobs(tmp_path, capsys, monkeypatch):
    output = tmp_path / "live task"
    audio = output / "custom"
    audio.mkdir(parents=True)
    (audio / "finished.wav").touch()
    (audio / ".tts-merge-1.wav.tmp").touch()
    (output / "config.resolved.json").write_text(json.dumps({"output": {"audio_subdir": "custom"}}))
    config = tmp_path / "test.yaml"
    config.write_text("output:\n  dir: live task\n")
    jobs = [{"job_id": str(i)} for i in range(4)]
    ledger = Ledger(output / "state.sqlite3", "test", jobs)
    try:
        ledger.start(jobs[:3])
        ledger.succeed(dict(jobs[0], path="x.wav", frames=40, sample_rate=8000, bytes=124))
        ledger.fail("1", "bad", 0)
        before = ledger.rows()
        monkeypatch.setattr(sys, "argv", ["progress", "--config", str(config)])
        progress.main()
        log = capsys.readouterr().out
        assert "segments=2/4 (50.0%)" in log
        assert "success=1 failed=1 running=1 pending=1 audio_wavs=1" in log
        assert "generation_eta=--:--:--" in log
        assert ledger.rows() == before
        ledger.start(jobs[3:])
        assert progress.snapshot(output)["running"] == 2
    finally:
        ledger.close()
    with pytest.raises(FileNotFoundError):
        progress.snapshot(tmp_path)
    assert not (tmp_path / "state.sqlite3").exists()


@pytest.mark.parametrize("interval", [0, -1, float("nan"), True])
def test_bad_interval(tmp_path, interval):
    config = make_config(tmp_path)
    config["runtime"]["progress_seconds"] = interval
    with pytest.raises(ValueError, match="progress_seconds"):
        validate_config(config)


class WaitForFirstWav(FakeBackend):
    def generate(self, jobs):
        if self.calls == 2:
            output = Path(self.config["output"]["dir"])
            first = output / "audio" / "term_00000001.wav"
            live = output / "with_audio.partial.jsonl"
            deadline = time.monotonic() + 5
            while not live.read_bytes().endswith(b"\n") and time.monotonic() < deadline:
                time.sleep(.02)
            if (first.is_file() and not (output / "with_audio.jsonl").exists()
                    and json.loads(live.read_text(encoding="utf-8"))["audio"] == str(first)):
                self._log("early_audio", frames=sf.info(str(first)).frames)
        return super().generate(jobs)


def test_first_complete_record_is_playable_before_last_inference(tmp_path, capsys):
    from tests.test_pipeline import logs

    config, _, output = setup_terms(tmp_path, [
        {"术语": "A", "句子": "甲" * 34 + "。" + "乙" * 34 + "。"},
        {"术语": "B", "句子": "丙" * 53 + "。"},
    ])
    config["runtime"]["gpus"] = [0]
    config["engine"]["batch_size"] = 1
    config["text"]["max_chars_zh"] = 60
    plan = prepare_jobs(config)
    assert [len(rec["job_ids"]) for rec in plan["records"]] == [2, 1]
    result = run_pipeline(config, plan, "tests.test_tts_progress:WaitForFirstWav")
    assert result["success_records"] == 2
    assert {"event": "early_audio", "frames": 80 + 1000 + 80} in logs(config)
    log = capsys.readouterr().out
    assert "segments=3/3 (100.0%)" in log and "generation_eta=00:00:00" in log
    assert "[merge] audio=2/2" in log
    assert (output / "with_audio.jsonl").is_file()
