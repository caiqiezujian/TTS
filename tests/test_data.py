"""CPU-only preparation regressions. Run: python -m unittest discover -s tests."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
import wave
from pathlib import Path

from tts_pipeline.data import load_voices, prepare_jobs, split_text


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.voice_root = self.root / "voices"
        for relative in ["zh/alice.wav", "zh/bob.wav", "en/carol.wav", "en/dave.wav"]:
            path = self.voice_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x00\x00" * 240)
        (self.voice_root / "zh/alice.txt").write_text("这是参考录音。", encoding="utf-8")
        self.input_path = self.root / "input.jsonl"
        self.rows = [{"id": "../escaped", "text": "你好，世界！" * 30, "language": "zh"},
                     {"id": "english", "text": "A sentence. Another sentence! " * 20, "language": "en"}]
        self.write_rows(self.rows)
        self.config = {"input": {"path": str(self.input_path)},
                       "voices": {"root": str(self.voice_root), "mode": "auto", "match_language": True},
                       "text": {"max_chars_zh": 40, "max_chars_en": 80},
                       "generation": {"seed": 42},
                       "model": {"path": "Qwen/Qwen3-TTS-12Hz-0.6B-Base"}}

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self, rows):
        self.input_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")

    def test_split_roundtrip_and_limits(self):
        for text in ["你好，世界！这是一段中文。" * 30,
                     "One sentence. Another sentence! Do not lose any words. " * 30,
                     "x" * 111, "甲\n乙。\n丙。" * 20]:
            chunks = split_text(text, 35)
            self.assertEqual("".join(chunks), text)
            self.assertTrue(all(chunk.strip() for chunk in chunks))
            self.assertTrue(all(len(chunk) <= 35 for chunk in chunks))

    def test_language_pool_safe_ids_and_one_voice_per_record(self):
        result = prepare_jobs(self.config)
        by_job = {job["job_id"]: job for job in result["jobs"]}
        for record in result["records"]:
            self.assertRegex(record["id"], r"^r_[0-9a-f]{24}$")
            expected = "zh/" if record["language"] == "Chinese" else "en/"
            self.assertTrue(record["voice_id"].startswith(expected))
            segments = [by_job[job_id] for job_id in record["job_ids"]]
            self.assertEqual("".join(job["text"] for job in segments), record["text"])
            self.assertEqual({job["voice_id"] for job in segments}, {record["voice_id"]})
        self.assertEqual(result["records"][0]["source_id"], "../escaped")

    def test_order_and_performance_settings_do_not_change_mapping_or_fingerprint(self):
        before = prepare_jobs(self.config)
        self.write_rows(list(reversed(self.rows)))
        modified = copy.deepcopy(self.config)
        modified["engine"] = {"max_num_seqs": 32}
        modified["runtime"] = {"gpu_ids": [0], "batch_size": 1}
        after = prepare_jobs(modified)
        self.assertEqual(before["fingerprint"], after["fingerprint"])
        self.assertEqual(sorted(before["jobs"], key=lambda j: j["job_id"]),
                         sorted(after["jobs"], key=lambda j: j["job_id"]))

    def test_semantic_changes_invalidate_fingerprint(self):
        original = prepare_jobs(self.config)["fingerprint"]
        for section, key, value in [("model", "path", "other-model"),
                                    ("generation", "seed", 43),
                                    ("text", "max_chars_en", 90),
                                    ("output", "gap_ms", 0)]:
            changed = copy.deepcopy(self.config)
            changed.setdefault(section, {})[key] = value
            self.assertNotEqual(original, prepare_jobs(changed)["fingerprint"])
        recording = self.voice_root / "zh/alice.wav"
        recording.write_bytes(recording.read_bytes() + b"changed")
        self.assertNotEqual(original, prepare_jobs(self.config)["fingerprint"])

    def test_auto_modes_and_strict_icl(self):
        voices = load_voices(self.config["voices"])
        modes = {voice["id"]: voice["mode"] for voice in voices}
        self.assertEqual(modes["zh/alice"], "icl")
        self.assertEqual(modes["zh/bob"], "x_vector_only")
        strict = {**self.config["voices"], "mode": "icl"}
        with self.assertRaisesRegex(ValueError, "requires matching reference text"):
            load_voices(strict)

    def test_explicit_voice_and_bad_ids(self):
        self.write_rows([{"id": "one", "text": "Hello", "voice_id": "zh/alice"}])
        self.assertEqual(prepare_jobs(self.config)["records"][0]["voice_id"], "zh/alice")
        self.write_rows([{"id": "one", "text": "Hello", "voice_id": "missing"}])
        with self.assertRaisesRegex(ValueError, "unknown voice_id"):
            prepare_jobs(self.config)
        self.write_rows([{"id": "same", "text": "Hello"}, {"id": "same", "text": "World"}])
        with self.assertRaisesRegex(ValueError, "duplicate input id"):
            prepare_jobs(self.config)

    def test_missing_input_and_empty_voice_library(self):
        self.input_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Input path does not exist"):
            prepare_jobs(self.config)
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "voice library is empty"):
            load_voices({"root": str(empty)})

    def test_manifest_relative_path_and_transcript(self):
        manifest = self.voice_root / "voices.jsonl"
        manifest.write_text(json.dumps({"id": "my-speaker", "audio": "zh/alice.wav",
                                        "language": "zh", "text": "准确的文字。"}), encoding="utf-8")
        voices = load_voices({"manifest": str(manifest)})
        self.assertEqual(voices[0]["id"], "my-speaker")
        self.assertEqual(voices[0]["mode"], "icl")
        self.assertEqual(voices[0]["language"], "Chinese")
        self.assertTrue(Path(voices[0]["audio"]).is_absolute())

    def test_txt_csv_and_directory_inputs(self):
        txt = self.root / "input.txt"
        txt.write_text("Hello\n\n你好\n", encoding="utf-8")
        self.config["input"]["path"] = str(txt)
        self.assertEqual(len(prepare_jobs(self.config)["records"]), 2)
        csv_path = self.root / "input.csv"
        csv_path.write_text('id,text,language\n1,"Hello, world",en\n2,你好,zh\n', encoding="utf-8")
        self.config["input"]["path"] = str(csv_path)
        self.assertEqual(len(prepare_jobs(self.config)["records"]), 2)
        folder = self.root / "documents"
        folder.mkdir()
        (folder / "article.txt").write_text("One sentence.\nAnother sentence.", encoding="utf-8")
        self.config["input"]["path"] = str(folder)
        result = prepare_jobs(self.config)
        self.assertEqual(len(result["records"]), 1)
        self.assertEqual(result["records"][0]["source_id"], "article.txt")

    def test_empty_input_bad_language_and_bad_limit(self):
        self.input_path.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no text records"):
            prepare_jobs(self.config)
        self.write_rows([{"id": "one", "text": "Hello", "language": "French"}])
        with self.assertRaisesRegex(ValueError, "Unsupported language"):
            prepare_jobs(self.config)
        self.config["text"]["max_chars_en"] = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            prepare_jobs(self.config)


if __name__ == "__main__":
    unittest.main()
