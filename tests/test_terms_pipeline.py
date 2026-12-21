"""Exercise terms JSONL through the real planner, coordinator and WAV export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
import yaml

from tests.test_pipeline import FakeBackend, logs, make_config, run
from tts_pipeline.data import prepare_jobs
from tts_pipeline.pipeline import run_pipeline


PROJECT = Path(__file__).resolve().parents[1]


class RecoveredBackend(FakeBackend):
    """The previously truncated request now completes on the next run."""

    def generate(self, jobs):
        results = super().generate(jobs)
        for result in results:
            result["truncated"] = False
        return results


def setup_terms(tmp_path, rows):
    config = make_config(tmp_path)
    source = tmp_path / "术语 input.jsonl"
    source.write_text("\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                      encoding="utf-8-sig")
    config["input"].update(path=str(source), format="terms_jsonl", language="zh")
    config["text"].update(max_chars_zh=42, pronunciations={"1+8+N": "一加八加 N", "PC": "P C", "PPT": "P P T"})
    config["output"].update(gap_ms=125, audio_subdir="audio")
    voices = tmp_path / "voices"
    for voice in ("zh/alice.wav", "zh/bob.wav", "en/alice.wav"):
        path = voices / voice
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), 0.15 * np.sin(np.arange(2400) * 0.1), 24000)
    config["voices"].update(root=str(voices), mode="x_vector_only")
    return config, source, Path(config["output"]["dir"])


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_repeatable_reading_per_row_across_chunks_and_reruns(tmp_path):
    row = {"术语": "JSON", "句子": "请打开JSON文件。" * 8}
    config, _, _ = setup_terms(tmp_path, [row] * 24)
    config["text"].update(pronunciations={"JSON": ["Jason", "J S O N"]}, pronunciation_choice="seeded")
    plan = prepare_jobs(config)
    assert plan == prepare_jobs(config)
    choices = set()
    for record in plan["records"]:
        assert record["input_row"] == row and len(record["job_ids"]) > 1
        speech = "".join(job["text"] for job in plan["jobs"] if job["record_id"] == record["id"])
        reading = "Jason" if "Jason" in speech else "J S O N"
        assert speech == row["句子"].replace("JSON", reading)
        choices.add(reading)
    assert choices == {"Jason", "J S O N"}
    config["text"]["pronunciation_choice"] = "first"
    fixed = prepare_jobs(config)
    assert fixed["fingerprint"] != plan["fingerprint"]
    assert all("J S O N" not in job["text"] for job in fixed["jobs"])


def test_terms_cli_previews_mixed_speech_and_eight_gpus_without_writing(tmp_path):
    config, source, output = setup_terms(tmp_path, [{"术语": "1+8+N", "句子": "1+8+N方案支持PC和PPT。" * 8}])
    settings = yaml.safe_load((PROJECT / "configs/terms.yaml").read_text(encoding="utf-8-sig"))
    settings["input"]["path"] = "./unused.jsonl"
    settings["voices"].update(root=config["voices"]["root"], manifest=None)
    settings["text"].update(config["text"])
    config_path = tmp_path / "configs" / "terms.yaml"
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, str(PROJECT / "run.py"), "--config", str(config_path), "--input", source.name,
         "--output-dir", output.name, "--dry-run"], cwd=tmp_path, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, timeout=30,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout)
    assert report["records"] == 1 and report["segments"] > 1
    assert report["gpus"] == list(range(8))
    assert Path(report["output_jsonl"]) == output / "with_audio.jsonl"
    example = report["output_examples"][0]
    assert example["term"] == "1+8+N" and example["language"] == "Chinese"
    assert "一加八加 N" in "".join(example["spoken_segments_preview"])
    assert not output.exists()


def test_terms_keep_original_order_and_contents_and_join_each_record_once(tmp_path):
    rows = [
        {"术语": "1+8+N", "句子": "  " + "这套1+8+N方案支持PC。今天演示PPT和无线投屏。" * 12 + "  "},
        {"术语": "1+8+N", "句子": "第一条补充说明。", "id": "repeat", "language": "en",
         "voice_id": "unrelated", "text": "Not for synthesis", "附注": {"版本": [1, 2]}},
        {"术语": "1+8+N", "句子": "第一条补充说明。", "id": "repeat", "备注": None},
    ]
    config, source, output = setup_terms(tmp_path, rows)
    before = source.read_bytes()
    plan = prepare_jobs(config)
    assert len(plan["records"]) == len(rows)
    assert len(plan["records"][0]["job_ids"]) > 1
    jobs = {job["job_id"]: job for job in plan["jobs"]}
    for row, record in zip(rows, plan["records"]):
        pieces = [jobs[key] for key in record["job_ids"]]
        assert {job["language"] for job in pieces} == {"Chinese"}
        assert {job["voice_id"] for job in pieces} == {record["voice_id"]}
        assert record["voice_id"].startswith("zh/")
        spoken = "".join(job["text"] for job in pieces)
        expected = row["句子"].strip().replace("1+8+N", "一加八加 N").replace("PC", "P C").replace("PPT", "P P T")
        assert spoken == expected

    summary = run(config, plan)
    assert (summary["success_records"], summary["failed_records"]) == (3, 0)
    destination = output / "with_audio.jsonl"
    assert Path(summary["output_jsonl"]) == destination
    exported = read_rows(destination)
    assert len(exported) == len(rows)
    assert len({row["audio"] for row in exported}) == len(rows)
    for row, result, record in zip(rows, exported, plan["records"]):
        audio = Path(result["audio"])
        assert audio.is_absolute() and audio.parent == output / "audio"
        assert result == {**row, "audio": str(audio)}
        samples, rate = sf.read(str(audio))
        count = len(record["job_ids"])
        assert rate == 8000
        assert len(samples) == 80 * count + 1000 * (count - 1)
        if count > 1:
            assert np.all(samples[80:1080] == 0) and np.any(samples[1080:])
    assert source.read_bytes() == before

    initial_logs = logs(config)
    destination.unlink()
    resumed = run(config, prepare_jobs(config))
    assert resumed["new_audio_seconds"] == 0 and logs(config) == initial_logs
    assert read_rows(destination) == exported


def test_truncation_keeps_null_audio_in_place_and_retries_only_the_failed_job(tmp_path):
    rows = [{"术语": "测试", "句子": text} for text in ("开始。", "truncate", "结束。")]
    config, _, output = setup_terms(tmp_path, rows)
    config["runtime"].update(gpus=[0], max_retries=0)
    plan = prepare_jobs(config)
    summary = run(config, plan)
    assert (summary["success_records"], summary["failed_records"]) == (2, 1)
    first = read_rows(output / "with_audio.jsonl")
    assert first[1] == {**rows[1], "audio": None}
    assert [row["status"] for row in read_rows(output / "manifest.jsonl")] == ["success", "failed", "success"]
    calls = len([entry for entry in logs(config) if entry["event"] == "generate"])
    repaired = run_pipeline(config, prepare_jobs(config), backend_factory="tests.test_terms_pipeline:RecoveredBackend")
    assert repaired["success_records"] == 3 and repaired["new_audio_seconds"] == pytest.approx(0.01)
    assert len([entry for entry in logs(config) if entry["event"] == "generate"]) == calls + 1
    final = read_rows(output / "with_audio.jsonl")
    assert final[0] == first[0] and final[2] == first[2]
    assert final[1]["句子"] == "truncate" and Path(final[1]["audio"]).is_file()


@pytest.mark.parametrize("bad", [{}, {"句子": None}, {"句子": "  "}, {"句子": ["无效"]}])
def test_invalid_sentence_reports_physical_line_before_generation(tmp_path, bad):
    config, _, output = setup_terms(tmp_path, [{"术语": "甲", "句子": "正常。"}, {"术语": "乙", **bad}])
    with pytest.raises(ValueError, match=r"line-3.*句子"):
        prepare_jobs(config)
    assert not output.exists()


def test_terms_export_refuses_to_overwrite_an_unrelated_jsonl(tmp_path):
    config, _, output = setup_terms(tmp_path, [{"术语": "甲", "句子": "正常。"}])
    output.mkdir()
    destination = output / "with_audio.jsonl"
    destination.write_bytes(b'{"existing":true}\n')
    with pytest.raises(ValueError, match="with_audio.jsonl"):
        run(config, prepare_jobs(config))
    assert destination.read_bytes() == b'{"existing":true}\n'
    assert not logs(config)
