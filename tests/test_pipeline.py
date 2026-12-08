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
    output = Path(config["output"]["dir"])
    assert {path.name for path in (output / "audio").glob("*.wav")} == {"r0.wav", "r1.wav"}
    assert not list(output.glob("*.wav"))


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


@pytest.mark.parametrize("language, translations", [
    ("zh", ["例如，它们在运行温度下呈气态，因此可以方便地处理并加注到推进系统中。",
            "在单质形态下，稀有气体完全满足于自身，由一种气体组成。"]),
    ("en", ["For example, they are gaseous at operating temperatures and can be fed into the propulsion system.",
            "In their elemental form, noble gases are content with themselves and consist of a gas."]),
])
def test_translations_produce_named_audio_and_resume_without_repeating_inference(tmp_path, language, translations):
    from tts_pipeline.data import prepare_jobs

    config = make_config(tmp_path)
    config["text"] = {"max_chars_zh": 22, "max_chars_en": 38}
    config["output"].update(audio_subdir="", naming="auto", gap_ms=125)
    voices = tmp_path / "voices"
    for code in ("zh", "en"):
        for name in ("alice", "bob"):
            path = voices / code / f"{name}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), np.full(80, 0.1, dtype=np.float32), 8000)
            path.with_suffix(".txt").write_text("参考录音。" if code == "zh" else "Reference recording.", encoding="utf-8")
    config["voices"]["root"] = str(voices)
    source_audio = "/data/data_process/yb/multilingual_asr/data/de/1/audios/5kXrj4PuriE_237.51_266.46.wav"
    source = {"audio": source_audio, "audio_duration_ms": 28950, "translation_lang": language,
              "sentences": [{"text": "Source German speech", "text_translated": text,
                             "speaker": "spk1", "languages": ["de"],
                             "start_ms": start, "end_ms": end}
                            for text, (start, end) in zip(translations, [(6880, 15040), (23360, 28880)])]}
    input_path = tmp_path / "translations.jsonl"
    input_path.write_text(json.dumps(source, ensure_ascii=False) + "\n", encoding="utf-8")
    config["input"]["path"] = str(input_path)
    plan = prepare_jobs(config)
    assert len(plan["records"]) == 2
    assert all(len(record["job_ids"]) > 1 for record in plan["records"])
    assert all(job["voice_id"].startswith(language + "/") for job in plan["jobs"])
    assert {job["language"] for job in plan["jobs"]} == {"Chinese" if language == "zh" else "English"}

    summary = run(config, plan)
    assert summary["success_records"] == 2
    assert summary["success_segments"] == len(plan["jobs"])
    output = Path(config["output"]["dir"])
    expected_names = [f"5kXrj4PuriE_237.51_266.46_text{index}.wav" for index in (1, 2)]
    assert sorted(path.name for path in output.glob("*.wav")) == expected_names
    assert not (output / "audio").exists()
    manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    for index, (record, result) in enumerate(zip(plan["records"], manifest), 1):
        assert result["text"] == translations[index - 1]
        assert result["output_filename"] == expected_names[index - 1]
        assert result["source_audio"] == source_audio
        assert result["sentence_index"] == index
        assert result["translation_lang"] == language
        assert result["source_start_ms"] == source["sentences"][index - 1]["start_ms"]
        assert result["source_end_ms"] == source["sentences"][index - 1]["end_ms"]
        assert result["source_speaker"] == "spk1"
        assert result["voice_id"] == record["voice_id"]
        assert Path(result["audio"]) == output / expected_names[index - 1]
        segments = len(record["job_ids"])
        assert result["segments"] == segments
        assert sf.info(result["audio"]).frames == 80 * segments + 1000 * (segments - 1)

    log_before = logs(config)
    resumed_plan = prepare_jobs(config)
    assert resumed_plan == plan
    resumed = run(config, resumed_plan)
    assert resumed["new_audio_seconds"] == 0
    assert logs(config) == log_before

    # Missing final WAVs are rebuilt from completed chunks without starting a model.
    (output / expected_names[0]).unlink()
    rebuilt = run(config, resumed_plan)
    assert rebuilt["success_records"] == 2
    assert rebuilt["new_audio_seconds"] == 0
    assert logs(config) == log_before
    assert (output / expected_names[0]).is_file()

    # A missing chunk regenerates only that chunk and retains sentence filenames.
    job_id = plan["records"][1]["job_ids"][0]
    Path(ledger_rows(config)[job_id]["path"]).unlink()
    (output / expected_names[1]).unlink()
    repaired = run(config, resumed_plan)
    assert repaired["success_records"] == 2
    assert repaired["new_audio_seconds"] == pytest.approx(0.01)
    assert sorted(path.name for path in output.glob("*.wav")) == expected_names


@pytest.mark.parametrize("filename", ["../escape.wav", "/escape.wav", "nested/file.wav",
                                      "nested\\file.wav", "C:\\outside.wav", "NUL.wav",
                                      ".wav", "", "bad:stream.wav", "bad\x00.wav", None])
def test_unsafe_output_filename_is_rejected_before_generation(tmp_path, filename):
    config = make_config(tmp_path)
    plan = make_plan()
    plan["records"][0]["output_filename"] = filename
    with pytest.raises(ValueError, match="Unsafe output_filename"):
        run(config, plan)
    assert not (Path(config["output"]["dir"]) / "state.sqlite3").exists()
    assert not logs(config)


@pytest.mark.parametrize("subdir", ["../outside", "audio/../../outside", "/outside",
                                    "C:/outside", "audio\\outside", "segments", "segments/audio", None])
def test_unsafe_audio_subdir_is_rejected_before_generation(tmp_path, subdir):
    config = make_config(tmp_path)
    config["output"]["audio_subdir"] = subdir
    with pytest.raises(ValueError, match="audio_subdir"):
        run(config, make_plan())
    assert not Path(config["output"]["dir"]).exists()


def test_duplicate_output_names_are_rejected_before_generation(tmp_path):
    config = make_config(tmp_path)
    plan = make_plan()
    for record in plan["records"]:
        record["output_filename"] = "same_text1.wav"
    with pytest.raises(ValueError, match="Duplicate output audio filename"):
        run(config, plan)
    assert not logs(config)


@pytest.mark.parametrize("with_previous_run", [False, True])
def test_existing_unowned_audio_is_preserved(tmp_path, with_previous_run):
    config = make_config(tmp_path)
    plan = make_plan()
    if with_previous_run:
        run(config, plan)
    plan["records"][0]["output_filename"] = "user_text1.wav"
    destination = Path(config["output"]["dir"]) / "audio" / "user_text1.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)
    original = b"existing user file that must survive"
    destination.write_bytes(original)
    log_before = logs(config)
    with pytest.raises(ValueError, match="already exists.*not owned"):
        run(config, plan)
    assert destination.read_bytes() == original
    assert logs(config) == log_before


@pytest.mark.parametrize("symlink_directory", [False, True])
def test_output_symlinks_cannot_escape_output_directory(tmp_path, symlink_directory):
    config = make_config(tmp_path)
    output = Path(config["output"]["dir"])
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "r0.wav"
    victim.write_bytes(b"preserve outside file")
    try:
        if symlink_directory:
            output.mkdir()
            (output / "audio").symlink_to(outside, target_is_directory=True)
        else:
            (output / "audio").mkdir(parents=True)
            (output / "audio" / "r0.wav").symlink_to(victim)
    except OSError as error:
        pytest.skip(f"Symlinks unavailable in this test environment: {error}")
    with pytest.raises(ValueError, match="symlink|escapes"):
        run(config, make_plan())
    assert victim.read_bytes() == b"preserve outside file"
    assert not logs(config)
