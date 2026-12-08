"""Exercise the real coordinator and spawned workers without CUDA or model downloads."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import pytest
import soundfile as sf


class FakeBackend:
    """Explicit test injection only; production has no fake/backend fallback option."""

    def __init__(self, config, voices):
        self.config = config
        self.controls = config.get("test_control", {})
        self.calls = 0
        self._log("init", gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  spawn=os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"))

    def _log(self, event, **values):
        path = Path(self.config["output"]["dir"]) / f"fake-{os.getpid()}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, **values}) + "\n")

    def generate(self, jobs):
        self.calls += 1
        self._log("generate", ids=[job["job_id"] for job in jobs])
        time.sleep(0.02)
        if self.controls.get("crash"):
            os._exit(17)
        if self.controls.get("reject_batches") and len(jobs) > 1:
            raise RuntimeError("Simulated batch OOM")
        if self.controls.get("fail_once") and self.calls == 1:
            raise RuntimeError("Simulated transient generation failure")
        return [{"job_id": job["job_id"],
                 "audio": np.full(80, np.nan if job["text"] == "invalid" else self.controls.get("amplitude", 0.2), dtype=np.float32),
                 "sample_rate": 8000,
                 "truncated": job["text"] == "truncate"} for job in jobs]

    def close(self):
        self._log("close")


def make_config(tmp_path, **controls):
    return {
        "model": {"path": "test-only", "revision": None},
        "input": {"path": "unused", "format": "jsonl", "language": "auto"},
        "voices": {"root": "unused", "manifest": None, "mode": "auto", "match_language": True},
        "text": {"max_chars_zh": 180, "max_chars_en": 600},
        "engine": {"batch_size": 4, "init_timeout": 30},
        "generation": {"seed": 42, "max_new_tokens": 1024},
        "runtime": {"gpus": [0, 1], "cpu_threads_per_worker": 1,
                    "writer_threads_per_worker": 2, "max_retries": 2,
                    "batch_timeout": 15, "merge_threads": 2,
                    "retry_failed": True},
        "output": {"dir": str(tmp_path / "out"), "gap_ms": 0, "subtype": "PCM_16", "merge": True},
        "test_control": controls,
    }


def make_plan(texts=("hello", "world", "你好", "世界")):
    jobs = [{"job_id": f"j{index}", "record_id": f"r{index // 2}",
             "segment_index": index % 2, "text": text,
             "language": "Chinese" if index >= 2 else "English", "voice_id": "v1", "seed": 42 + index}
            for index, text in enumerate(texts)]
    records = []
    for index in range(0, len(jobs), 2):
        group = jobs[index:index + 2]
        records.append({"id": group[0]["record_id"], "source_id": group[0]["record_id"],
                        "text": " ".join(job["text"] for job in group), "language": group[0]["language"],
                        "voice_id": "v1", "job_ids": [job["job_id"] for job in group]})
    return {"fingerprint": "stable-test-fingerprint", "records": records,
            "voices": [{"id": "v1", "audio": "unused.wav", "text": "reference", "mode": "icl"}],
            "jobs": jobs}


def run(config, plan):
    from tts_pipeline.pipeline import run_pipeline
    return run_pipeline(config, plan, backend_factory="tests.test_pipeline:FakeBackend")


def logs(config):
    return [json.loads(line) for path in Path(config["output"]["dir"]).glob("fake-*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()]


def ledger_rows(config):
    candidates = list(Path(config["output"]["dir"]).glob("*.sqlite*")) + list(Path(config["output"]["dir"]).glob("*.db"))
    database = next(path for path in candidates if not path.name.endswith(("-wal", "-shm")))
    with sqlite3.connect(str(database)) as db:
        db.row_factory = sqlite3.Row
        return {row["id"]: dict(row) for row in db.execute("SELECT * FROM jobs")}


def test_spawned_workers_isolate_gpu_and_finish_records(tmp_path):
    config = make_config(tmp_path)
    config["engine"]["batch_size"] = 1
    summary = run(config, make_plan())
    assert summary["success_segments"] == 4
    assert summary["failed_segments"] == 0
    assert summary["success_records"] == 2
    assert summary["new_audio_seconds"] == pytest.approx(0.04)
    init = [event for event in logs(config) if event["event"] == "init"]
    assert {event["gpu"] for event in init} == {"0", "1"}
    assert all(event["spawn"] == "spawn" for event in init)
    assert all(row["status"] == "success" for row in ledger_rows(config).values())


def test_bad_batch_retries_as_individual_jobs(tmp_path):
    config = make_config(tmp_path, reject_batches=True)
    config["runtime"]["gpus"] = [0]
    summary = run(config, make_plan())
    assert summary["success_segments"] == 4
    calls = [event["ids"] for event in logs(config) if event["event"] == "generate"]
    assert any(len(ids) > 1 for ids in calls)
    assert any(len(ids) == 1 for ids in calls)
    assert all(row["attempts"] == 2 for row in ledger_rows(config).values())


def test_truncated_and_nonfinite_audio_never_commit_success(tmp_path):
    config = make_config(tmp_path)
    config["runtime"]["gpus"] = [0]
    config["runtime"]["max_retries"] = 1
    summary = run(config, make_plan(("hello", "truncate", "invalid", "world")))
    assert summary["success_segments"] == 2
    assert summary["failed_segments"] == 2
    assert summary["success_records"] == 0
    rows = ledger_rows(config)
    for job_id in ("j1", "j2"):
        assert rows[job_id]["status"] == "failed"
        assert rows[job_id]["attempts"] == 2
        assert not rows[job_id]["path"]


def test_resume_skips_success_and_repairs_deleted_or_corrupt_output(tmp_path):
    config = make_config(tmp_path)
    plan = make_plan()
    run(config, plan)
    calls_before = len([event for event in logs(config) if event["event"] == "generate"])
    resumed = run(config, plan)
    assert resumed["success_segments"] == 4
    assert resumed["new_audio_seconds"] == 0
    assert len([event for event in logs(config) if event["event"] == "generate"]) == calls_before
    rows = ledger_rows(config)
    Path(rows["j0"]["path"]).unlink()
    Path(rows["j2"]["path"]).write_bytes(b"not valid audio")
    repaired = run(config, plan)
    assert repaired["success_segments"] == 4
    assert repaired["new_audio_seconds"] == pytest.approx(0.02)
    assert sf.info(ledger_rows(config)["j2"]["path"]).frames == 80


def test_resume_rejects_changed_fingerprint(tmp_path):
    config = make_config(tmp_path)
    plan = make_plan()
    run(config, plan)
    plan["fingerprint"] = "changed-model-or-text"
    with pytest.raises(ValueError, match="changed|different output"):
        run(config, plan)


def test_same_length_regenerated_segment_refreshes_merged_audio(tmp_path):
    config = make_config(tmp_path)
    plan = make_plan()
    run(config, plan)
    output = Path(config["output"]["dir"])
    initial = sf.read(str(output / "audio" / "r0.wav"))[0]
    assert np.allclose(initial[:80], 0.2, atol=1e-4)
    Path(ledger_rows(config)["j0"]["path"]).unlink()
    config["test_control"] = {"amplitude": 0.4}
    run(config, plan)
    regenerated = sf.read(str(output / "audio" / "r0.wav"))[0]
    assert np.allclose(regenerated[:80], 0.4, atol=1e-4)
    assert np.allclose(regenerated[80:], 0.2, atol=1e-4)


def test_worker_death_is_reported_and_next_run_recovers(tmp_path):
    config = make_config(tmp_path, crash=True)
    config["runtime"]["gpus"] = [0]
    plan = make_plan()
    with pytest.raises(RuntimeError, match="exit|died|worker|Worker"):
        run(config, plan)
    config["test_control"] = {}
    summary = run(config, plan)
    assert summary["success_segments"] == 4


def test_output_lock_prevents_overlapping_writers(tmp_path):
    from tts_pipeline.storage import RunLock
    path = tmp_path / "exclusive.lock"
    with RunLock(path):
        with pytest.raises(RuntimeError, match="already in use"):
            with RunLock(path):
                pytest.fail("Second process/coordinator lock was granted")
    with RunLock(path):
        pass
