"""Exercise two-list planning, publication, resume and CPU-only reuse."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
import yaml

from tests.test_pipeline import logs, run
from tests.test_terms_pipeline import PROJECT, read_rows, setup_terms
from tts_pipeline.data import prepare_jobs


def write_json(path, rows):
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8-sig")
    return path


def make_wav(path, frames=250):
    sf.write(str(path), 0.3 * np.cos(np.arange(frames) * .1), 16000)
    return path


def test_incremental_selection_and_final_order(tmp_path):
    rows = [
        {"术语": "普通", "句子": "这台IPC可以使用。", "备注": "本轮字段"},
        {"术语": "新词", "句子": "新增句子。"},
        {"术语": "普通", "句子": "升级PC。"},
        {"术语": "PPT", "句子": "只有标签命中。"},
        {"术语": "普通", "句子": "旧文件损坏。"},
        {"术语": "普通", "句子": "旧文件缺失。"},
        {"术语": "普通", "句子": "上轮失败。"},
        {"术语": "普通", "句子": "另一条旧句。"},
    ]
    config, source, output = setup_terms(tmp_path, rows)
    old = tmp_path / "old"
    old.mkdir()
    wav = make_wav(old / "one.wav")
    wav2 = make_wav(old / "two.wav", 500)
    (old / "bad.wav").write_bytes(b"not a WAV")
    truncated = make_wav(old / "truncated.wav")
    truncated.write_bytes(truncated.read_bytes()[:-60])
    previous = write_json(old / "with_audio.json", [
        {"句子": "这次已删除。", "audio": wav.name},
        {**rows[7], "audio": str(wav2)},
        {**rows[6], "audio": None},
        {**rows[5], "audio": "missing.wav"},
        {**rows[4], "audio": "bad.wav"},
        {**rows[4], "audio": truncated.name},
        {**rows[3], "audio": wav.name},
        {**rows[2], "audio": wav.name},
        {**rows[0], "备注": "上一轮字段", "audio": wav.name},
    ])
    original = [p.read_bytes() for p in (previous, source, wav, wav2)]
    config["input"]["previous_path"] = str(previous)
    plan = prepare_jobs(config)
    assert plan["incremental"] == {"reuse": 2, "new": 1, "regenerate_pronunciation": 2,
                                   "regenerate_missing_audio": 3}
    assert len(plan["jobs"]) == 6 and plan["jobs"][1]["text"] == "升级P C。"
    assert plan["records"][0]["job_ids"] == []
    assert not output.exists()
    summary = run(config, plan)
    assert summary["success_records"] == len(rows) and summary["success_segments"] == 6
    assert summary["incremental"] == plan["incremental"]
    generated = [key for event in logs(config) if event["event"] == "generate" for key in event["ids"]]
    assert sorted(generated) == sorted(job["job_id"] for job in plan["jobs"])
    export = read_rows(output / "with_audio.jsonl")
    assert export == json.loads((output / "with_audio.json").read_text(encoding="utf-8"))
    assert len(export) == len(rows)
    for i, row in enumerate(rows):
        path = output / "audio" / f"term_{2*i+1:08d}.wav"
        assert export[i] == {**row, "audio": str(path)}
        assert path.is_file()
    copied = Path(export[0]["audio"])
    assert not copied.samefile(wav) and copied.read_bytes() == wav.read_bytes()
    assert Path(export[-1]["audio"]).read_bytes() == wav2.read_bytes()
    assert not (output / "with_audio.partial.jsonl").exists()
    assert [p.read_bytes() for p in (previous, source, wav, wav2)] == original
    initial_logs = logs(config)
    copied.write_bytes(b"bad copy")
    (output / "with_audio.partial.jsonl").write_bytes(b"stale")
    assert run(config, prepare_jobs(config))["new_audio_seconds"] == 0
    assert logs(config) == initial_logs and copied.read_bytes() == wav.read_bytes()
    assert read_rows(output / "with_audio.jsonl") == export


def test_reuse_only_cli_json_array_and_relative_previous_without_model_or_voices(tmp_path):
    current = write_json(tmp_path / "current.json", [{"句子": "重复。"}] * 3)
    one = make_wav(tmp_path / "a.wav")
    two = make_wav(tmp_path / "b.wav", 400)
    previous = tmp_path / "previous.jsonl"
    previous.write_text("".join(json.dumps({"句子": "重复。", "audio": p}) + "\n"
                                for p in ("missing.wav", one.name, two.name)), encoding="utf-8")
    config = yaml.safe_load((PROJECT / "configs/terms.yaml").read_text(encoding="utf-8"))
    config["input"].update(path=current.name, previous_path=previous.name)
    config["output"]["dir"] = "new"
    config["voices"]["root"] = "not-installed"
    config["model"]["path"] = "./not-installed"
    settings = tmp_path / "config.yaml"
    settings.write_text(yaml.safe_dump(config), encoding="utf-8")
    cmd = [sys.executable, "-X", "utf8", str(PROJECT / "run.py"), "--config", str(settings)]
    preview = subprocess.run(cmd + ["--dry-run", "--previous", str(previous)], cwd=PROJECT,
                             capture_output=True, encoding="utf-8", check=True, timeout=30)
    report = json.loads(preview.stdout)
    assert report["incremental"]["reuse"] == 3 and report["segments"] == 0
    assert not (tmp_path / "new").exists()
    subprocess.run(cmd, cwd=PROJECT, capture_output=True, encoding="utf-8", check=True, timeout=30)
    result = read_rows(tmp_path / "new" / "with_audio.jsonl")
    assert [Path(row["audio"]).read_bytes() for row in result] == [p.read_bytes() for p in (one, two, one)]


def test_previous_cannot_be_overwritten_or_silently_missing(tmp_path):
    config, _, output = setup_terms(tmp_path, [{"句子": "内容。"}])
    config["input"]["previous_path"] = str(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError, match="previous_path"):
        prepare_jobs(config)
    output.mkdir()
    previous = write_json(output / "with_audio.json", [{"句子": "内容。", "audio": None}])
    config["input"]["previous_path"] = str(previous)
    with pytest.raises(ValueError, match="previous_path.*collides"):
        prepare_jobs(config)
