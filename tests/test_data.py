"""CPU-only preparation regressions. Run: python -m unittest discover -s tests."""
from __future__ import annotations

import copy
import hashlib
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

    def translated_row(self, **overrides):
        return {"audio": "/unmounted/de/5kXrj4PuriE_237.51_266.46.wav",
                "translation_lang": "zh",
                "sentences": [{"text": "German source text", "languages": ["de"],
                               "text_translated": "例如，它们在运行温度下呈气态，因此可以方便地处理并加注到推进系统中。",
                               "start_ms": 6880, "end_ms": 15040, "speaker": "spk1"},
                              {"text": "Another source sentence", "languages": ["de"],
                               "text_translated": "在单质形态下，稀有气体完全满足于自身，由一种气体组成。"}],
                **overrides}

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

    def test_translated_sentences_have_source_names_and_target_voices(self):
        row = self.translated_row()
        self.write_rows([row])
        self.config["text"]["max_chars_zh"] = 10
        result = prepare_jobs(self.config)
        self.assertEqual(len(result["records"]), 2)
        by_job = {job["job_id"]: job for job in result["jobs"]}
        for index, record in enumerate(result["records"], 1):
            self.assertEqual(record["output_filename"], f"5kXrj4PuriE_237.51_266.46_text{index}.wav")
            self.assertEqual(record["sentence_index"], index)
            self.assertEqual(record["source_audio"], row["audio"])
            self.assertEqual(record["translation_lang"], "zh")
            self.assertEqual(record["language"], "Chinese")
            self.assertTrue(record["voice_id"].startswith("zh/"))
            segments = [by_job[job_id] for job_id in record["job_ids"]]
            self.assertGreater(len(segments), 1)
            self.assertEqual("".join(segment["text"] for segment in segments), row["sentences"][index - 1]["text_translated"])
            self.assertEqual({segment["voice_id"] for segment in segments}, {record["voice_id"]})
        self.assertEqual(result["records"][0]["source_start_ms"], 6880)
        self.assertEqual(result["records"][0]["source_end_ms"], 15040)
        self.assertEqual(result["records"][0]["source_speaker"], "spk1")
        self.assertNotIn("source_start_ms", result["records"][1])

    def test_explicit_target_language_overrides_source_and_text_detection(self):
        row = self.translated_row(translation_lang="English")
        self.write_rows([row])
        self.config["input"]["language"] = "zh"
        result = prepare_jobs(self.config)
        for record in result["records"]:
            self.assertEqual(record["translation_lang"], "en")
            self.assertEqual(record["language"], "English")
            self.assertTrue(record["voice_id"].startswith("en/"))

    def test_translation_identity_and_voice_stay_stable_when_reordered(self):
        rows = [self.translated_row(), self.translated_row(audio="/different/second.wav", translation_lang="en")]
        self.write_rows(rows)
        before = prepare_jobs(self.config)
        rows[0]["translation_lang"] = "Chinese"
        rows[0]["id"] = "ignored-for-translations"
        self.write_rows(list(reversed(rows)))
        after = prepare_jobs(self.config)
        self.assertEqual(before["fingerprint"], after["fingerprint"])
        self.assertEqual(sorted(before["records"], key=lambda row: row["id"]),
                         sorted(after["records"], key=lambda row: row["id"]))

    def test_json_object_array_and_recursive_directory_inputs(self):
        path = self.root / "single.json"
        row = self.translated_row()
        self.config["input"]["path"] = str(path)
        for content in [row, [row]]:
            path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8-sig")
            self.assertEqual(len(prepare_jobs(self.config)["records"]), 2)
        folder = self.root / "translations"
        nested = folder / "nested"
        nested.mkdir(parents=True)
        (folder / "one.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        english = self.translated_row(audio="/other/en.wav", translation_lang="en")
        (nested / "two.NDJSON").write_text(json.dumps(english), encoding="utf-8")
        (nested / "reference.txt").write_text("Should never become a task", encoding="utf-8")
        self.config["input"]["path"] = str(folder)
        result = prepare_jobs(self.config)
        self.assertEqual(len(result["records"]), 4)
        self.assertTrue(all("translation_lang" in record for record in result["records"]))

    def test_plain_directory_rows_get_distinct_automatic_ids(self):
        folder = self.root / "flat"
        nested = folder / "nested"
        nested.mkdir(parents=True)
        (folder / "one.jsonl").write_text('{"text":"Hello"}', encoding="utf-8")
        (nested / "two.jsonl").write_text('{"text":"World"}', encoding="utf-8")
        (folder / "array.json").write_text('[{"text":"Third"},{"text":"Fourth"}]', encoding="utf-8")
        self.config["input"]["path"] = str(folder)
        records = prepare_jobs(self.config)["records"]
        self.assertEqual({row["source_id"] for row in records},
                         {"one.jsonl:line-1", "nested/two.jsonl:line-1", "array.json:item-1", "array.json:item-2"})

    def test_invalid_translations_report_the_original_sentence_index(self):
        for invalid in [None, "", "  ", 123]:
            row = self.translated_row()
            row["sentences"][1]["text_translated"] = invalid
            self.write_rows([row])
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, r"sentences\[2\].text_translated"):
                prepare_jobs(self.config)
        row = self.translated_row()
        del row["sentences"][1]["text_translated"]
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, r"sentences\[2\].text_translated"):
            prepare_jobs(self.config)
        for sentences in [None, [], {}, "wrong", ["wrong"]]:
            self.write_rows([self.translated_row(sentences=sentences)])
            with self.subTest(sentences=sentences), self.assertRaisesRegex(ValueError, "sentences"):
                prepare_jobs(self.config)

    def test_translation_language_is_required_and_supports_only_explicit_targets(self):
        for invalid in [None, "", "auto", "common", "de", "French", 1]:
            row = self.translated_row(translation_lang=invalid)
            self.write_rows([row])
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "translation_lang"):
                prepare_jobs(self.config)
        row = self.translated_row()
        del row["translation_lang"]
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "translation_lang"):
            prepare_jobs(self.config)

    def test_source_paths_support_windows_unicode_and_reject_unsafe_names(self):
        self.write_rows([self.translated_row(audio=r"C:\data\中文语音_1.25_2.50.wav")])
        self.assertEqual(prepare_jobs(self.config)["records"][0]["output_filename"], "中文语音_1.25_2.50_text1.wav")
        for invalid in [None, "", "/data/", "/data/..", "/data/../file.wav", r"C:\data\..\file.wav",
                        "/data/.wav", "/data/bad?.wav", "/data/bad:.wav", "/data/bad\x00.wav",
                        "/data/bad .wav", "/data/file..wav", "/data/" + "长" * 90 + ".wav"]:
            self.write_rows([self.translated_row(audio=invalid)])
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "audio|filename"):
                prepare_jobs(self.config)

    def test_duplicate_translated_sources_and_output_names_are_rejected(self):
        row = self.translated_row()
        self.write_rows([row, row])
        with self.assertRaisesRegex(ValueError, "duplicate translated source sentence"):
            prepare_jobs(self.config)
        for different in [self.translated_row(audio="/other/5kXrj4PuriE_237.51_266.46.wav"),
                          self.translated_row(translation_lang="en"),
                          self.translated_row(audio="/other/5KXRJ4PURIE_237.51_266.46.WAV")]:
            self.write_rows([row, different])
            with self.subTest(different=different), self.assertRaisesRegex(ValueError, "duplicate output filename"):
                prepare_jobs(self.config)
        self.config["output"] = {"naming": "hash"}
        result = prepare_jobs(self.config)
        self.assertEqual(len({record["output_filename"] for record in result["records"]}), 4)
        self.assertTrue(all(record["output_filename"] == record["id"] + ".wav" for record in result["records"]))

    def test_output_layout_and_translation_naming_affect_fingerprint(self):
        self.write_rows([self.translated_row()])
        original = prepare_jobs(self.config)
        self.config["output"] = {"naming": "source_sentence", "audio_subdir": "audio"}
        self.assertEqual(original["fingerprint"], prepare_jobs(self.config)["fingerprint"])
        self.config["output"]["naming"] = "hash"
        self.assertNotEqual(original["fingerprint"], prepare_jobs(self.config)["fingerprint"])
        self.config["output"] = {"audio_subdir": ""}
        self.assertNotEqual(original["fingerprint"], prepare_jobs(self.config)["fingerprint"])
        self.write_rows(self.rows)
        self.config["output"] = {"naming": "source_sentence"}
        with self.assertRaisesRegex(ValueError, "requires translated sentences"):
            prepare_jobs(self.config)

    def test_flat_text_default_fingerprint_matches_original_resume_contract(self):
        result = prepare_jobs(self.config)
        legacy_settings = {"format_version": 1, "model": self.config["model"],
                           "generation": self.config["generation"],
                           "text": {"Chinese": 40, "English": 80}, "voices": self.config["voices"],
                           "output": {"gap_ms": 120},
                           "records": sorted(result["records"], key=lambda row: row["id"]),
                           "voices_resolved": result["voices"],
                           "jobs": sorted(result["jobs"], key=lambda row: row["job_id"])}
        encoded = json.dumps(legacy_settings, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.assertEqual(result["fingerprint"], hashlib.sha256(encoded).hexdigest())
        self.assertTrue(all("output_filename" not in row for row in result["records"]))
        self.config["output"] = {"naming": "hash", "audio_subdir": "audio"}
        self.assertEqual(result["fingerprint"], prepare_jobs(self.config)["fingerprint"])


if __name__ == "__main__":
    unittest.main()
