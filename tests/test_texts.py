"""Offline tests for workbook alignment, balanced voices and JSONL publication."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from tests.test_pipeline import run
from tts_pipeline.config import load_config
from tts_pipeline.data import prepare_jobs
from tts_pipeline.glossary import Glossary
from tts_pipeline.references import select_references


@pytest.fixture
def settings(monkeypatch, tmp_path):
    book = MagicMock()
    book.__getitem__.return_value = SimpleNamespace(title="完整词库", values=[
        ("原词", "备注", "读法片段 1", "读法片段 2"),
        ("SPDT", None, "S P D T", None),
        ("昇腾910B", None, "九一零 B", None),
        ("CCB评审", None, None, None),
        ("上CCB", None, "上 C C B", None),
        ("CANN版本", None, "看N", None),
        ("Flexus云服务器X实例", None, "叉", "X"),
        ("Mate X", None, "Mate 叉", "Mate X"),
        ("AT", None, "A T", None),
        ("Model 200系列10GE交换机", None, "Model 二零零、一零 GE", None),
    ])
    monkeypatch.setattr("openpyxl.load_workbook", lambda *a, **kw: book)
    config = load_config(Path(__file__).resolve().parents[1] / "configs/texts.yaml")
    config["voices"]["root"] = str(tmp_path / "voices")
    config["output"]["dir"] = str(tmp_path / "out")
    config["input"]["path"] = str(tmp_path / "texts.jsonl")
    config["runtime"]["gpus"] = [0]
    return config


def test_fragments_protect_target_and_context(settings):
    g = Glossary(settings["text"])
    assert g.split("检查昇腾910B和CANN版本。", "昇腾910B", 100, "1") == ["检查昇腾九一零 B和看N版本。"]
    assert g.split("上CCB评审。", "CCB评审", 100, "2") == ["上CCB评审。"]
    assert g.split("AT和DATA。", "AT", 100, "1") == ["A T和DATA。"]
    assert g.options["Flexus云服务器X实例"] == ["Flexus云服务器叉实例", "Flexus云服务器X实例"]
    assert g.options["Model 200系列10GE交换机"] == ["Model 二零零系列一零 GE交换机"]
    assert g.split("用Mate X。", "Mate X", 100, "1") == ["用Mate 叉。"]
    settings["text"].update(pronunciation_choice="second", spelling_style="separated")
    g = Glossary(settings["text"])
    assert g.split("用Mate X。", "Mate X", 100, "1") == ["用Mate X。"]
    pieces = g.split("这是一个SPDT产品。", "SPDT", 8, "1")
    assert any("S、P、D、T" in p for p in pieces)
    with pytest.raises(ValueError, match="absent"):
        g.split("其他", "其他", 100, "1")
    settings["text"]["fragment_sources"] = {}
    with pytest.raises(ValueError, match="CANN版本"):
        Glossary(settings["text"])


def reference_folder(settings):
    root = Path(settings["voices"]["root"])
    (root / "nested").mkdir(parents=True)
    rate = 16000
    sound = .1 * np.sin(.05 * np.arange(rate * 8))
    sf.write(root / "nested" / "one.wav", np.r_[np.zeros(rate * 12), sound, np.zeros(rate * 12)], rate)
    sf.write(root / "two.flac", np.stack([sound, sound], axis=1), rate)
    sf.write(root / "three.wav", sound[:rate*4], rate)
    sf.write(root / "silent.wav", np.zeros_like(sound), rate)
    sf.write(root / "short.wav", sound[:rate], rate)
    (root / "bad.wav").write_bytes(b"broken")
    (root / "nested" / "one.txt").write_text("全篇转写", encoding="utf-8")
    (root / "two.txt").write_text("匹配短录音", encoding="utf-8")


def test_long_audio_is_bounded_and_transcript_never_reused_for_crop(settings):
    reference_folder(settings)
    settings["voices"]["mode"] = "auto"
    voices, failures = select_references(settings["voices"], settings["output"]["dir"])
    assert len(voices) == len(failures) == 3
    assert voices[0]["start_frame"] == 12 * 16000
    assert voices[0]["mode"] == "x_vector_only" and not voices[0]["text"]
    assert voices[-1]["mode"] == "icl" and voices[-1]["text"] == "匹配短录音"
    for v in voices:
        wave, sr = sf.read(v["audio"], dtype="float32", always_2d=True,
                           start=v["start_frame"], frames=v["clip_frames"])
        assert len(wave) <= sr * 8
        digest = hashlib.sha256(str(sr).encode())
        digest.update(wave.mean(axis=1).tobytes())
        assert digest.hexdigest() == v["audio_sha256"]


def test_repeated_ids_coverage_trial_and_export(settings):
    reference_folder(settings)
    rows = [{"term": term, "id": i % 2 + 1, "text": f"关于{term}的讨论。" * 20, "extra": i}
            for i, term in enumerate(["SPDT", "昇腾910B"] * 4)]
    path = Path(settings["input"]["path"])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = path.read_bytes()
    output = Path(settings["output"]["dir"])
    settings["input"]["sample_terms"] = ["SPDT", "昇腾910B"]
    assert len(prepare_jobs(settings)["records"]) == 2
    del settings["input"]["sample_terms"]
    plan = prepare_jobs(settings)
    assert not output.exists()
    assert prepare_jobs(settings)["fingerprint"] == plan["fingerprint"]
    assert sorted(Counter(r["voice_id"] for r in plan["records"]).values()) == [2, 3, 3]
    assert plan["glossary"]["target_matches"] == 8
    jobs = {job["job_id"]: job for job in plan["jobs"]}
    for rec in plan["records"]:
        assert {jobs[key]["voice_id"] for key in rec["job_ids"]} == {rec["voice_id"]}
        assert len(rec["pause_ms"]) == len(rec["job_ids"])-1
    assert run(settings, plan)["success_records"] == len(rows)
    exported = [json.loads(line) for line in (output / "with_audio.jsonl").read_text(encoding="utf-8").splitlines()]
    assert path.read_bytes() == before
    for i, original in enumerate(rows):
        wav = output / "audio" / f"term_{i+1:08d}.wav"
        assert exported[i] == {**original, "audio": str(wav)}
        rec = plan["records"][i]
        assert sf.info(wav).frames == 80 * len(rec["job_ids"]) + 8 * sum(rec["pause_ms"])
    assert json.loads((output / "voice_report.json").read_text(encoding="utf-8"))["skipped"] == 3
