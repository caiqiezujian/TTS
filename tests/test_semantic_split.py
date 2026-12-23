"""CPU-only contract checks for the standalone vLLM semantic splitter."""
import json
from types import SimpleNamespace

import pytest

import semantic_split_vllm_8gpu_raw as split


def test_commit_and_merge_original_fields_in_order(tmp_path, monkeypatch):
    rows = [
        {"term": "SPDT", "id": 1, "text": "检查SPDT，今天完成。", "audio": "/a.wav"},
        {"term": "Mate 70 Pro", "id": 1, "text": "介绍Mate 70 Pro，欢迎试听。", "audio": "/b.wav"},
        {"term": "昇腾910B", "id": 2, "text": "测试昇腾910B。", "extra": {"v": 1}},
        {"术语": "旧词", "句子": "旧词还在。", "text": "历史字段", "audio": None},
    ]
    src = tmp_path / "input.jsonl"
    src.write_text("".join(json.dumps(v) + "\n" for v in rows), encoding="utf-8-sig")
    monkeypatch.setattr(split, "BATCH_SIZE", 2)
    manifest = split.make_manifest(src, "test")
    for job in reversed(manifest["jobs"]):
        items = split.read_job(src, job)
        for item in items:
            item.parts = split.parse_model_output(item.sentence.replace("，", "，\n"), item)
        done = split.commit_job(tmp_path, job, items, 0, 0, 1, 1)
        assert split.load_done(tmp_path, job) == done
    out = tmp_path / "out.jsonl"
    counts = split.merge_results(tmp_path, manifest, out, tmp_path / "errors", tmp_path / "marker")
    assert counts == {"ok": 4, "failed": 0, "malformed": 0}
    results = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(results) == len(rows)
    for row, result in zip(rows, results):
        assert result.pop("split_text") == row.get("句子", row["text"]).replace("，", "，\n")
        assert result == row


def test_prompt_has_no_audio_and_retries_only_broken_term():
    item = split.Item(1, 0, sentence="今天介绍Mate 70 Pro。", terms=("Mate 70 Pro",))
    other = split.Item(2, 0, sentence="测试SPDT。", terms=("SPDT",))
    calls, prompts = [], []

    def template(messages, **kwargs):
        prompts.append(json.loads(messages[1]["content"]))
        return [1, 2]

    def generate(batch, **kwargs):
        calls.append(len(batch))
        answers = ["今天介绍Mate\n70 Pro。", other.sentence] if len(calls) == 1 else ["今天介绍\nMate 70 Pro。"]
        return [SimpleNamespace(outputs=[SimpleNamespace(text=s, token_ids=[1], finish_reason="stop")])
                for s in answers]

    tokenizer = SimpleNamespace(encode=lambda *a, **kw: [1], apply_chat_template=template)
    _, retried = split.run_batch(SimpleNamespace(generate=generate), tokenizer, SimpleNamespace, [item, other], 1)
    assert retried == 1 and calls == [2, 1]
    assert prompts[0] == {"term": "Mate 70 Pro", "text": item.sentence}
    assert item.parts == ["今天介绍", "Mate 70 Pro。"]
    with pytest.raises(ValueError):
        split.parse_model_output("测试S P D T。", other)


def test_complex_product_and_no_overwriting_previous_results():
    term = "AirEngine 5776I-X6H & 5776I-X7H & 5776I-X6EH双频Wi-Fi 7 AP"
    source = f"今天测试{term}。"
    assert split.validate_parts(source, ["今天测试", term+"。"], (term,))
    with pytest.raises(ValueError, match="切断"):
        split.validate_parts(source, ["今天测试AirEngine", source[len("今天测试AirEngine"):]], (term,))
    with pytest.raises(ValueError, match="split_text"):
        split.read_fields({"text": source, "term": term, "split_text": "已有"})


def test_preview_no_gpu(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(split, "GPU_GROUPS", split.GPU_GROUPS)
    monkeypatch.setattr(split, "MAX_ROWS", 0)
    path = tmp_path / "preview.jsonl"
    path.write_text('{"term":"AT","text":"AT会议","audio":"a.wav"}\n{"term":"X"}\n', encoding="utf-8")
    assert split.main(["--input", str(path), "--dry-run", "--gpus", "0,1,2,3"]) == 2
    info = json.loads(capsys.readouterr().out)
    assert info["gpu_groups"] == ["0,1", "2,3"]
    assert info["audio_paths"] == info["valid"] == info["invalid"] == 1
    assert list(tmp_path.iterdir()) == [path]
