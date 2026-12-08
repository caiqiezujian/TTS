"""CPU-only waveform and planning regressions for code-switch splicing."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from codeswitch.audio import render
from codeswitch.plan import assign_modes, load_jobs


class SpliceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def translation(self, source, language="de", sentence_count=1):
        sentences = [{"start_ms": n * 100, "end_ms": n * 100 + 50, "languages": [language],
                      "text_translated": f"译文{n}"} for n in range(1, sentence_count + 1)]
        return {"audio": source, "translation_lang": "zh", "sentences": sentences}

    def plan(self, rows, wavs):
        tts_dir = self.root / "tts"
        for relative in wavs:
            clip = tts_dir / relative
            clip.parent.mkdir(parents=True, exist_ok=True)
            sf.write(clip, np.zeros(80, dtype=np.int16), 8000)
        translations = self.root / "translations.jsonl"
        translations.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return load_jobs(translations, tts_dir)

    def test_two_edits_preserve_samples_and_map_local_alignment(self):
        source = self.root / "talk.wav"
        rate = 16000
        samples = np.arange(-8000, 8000, dtype=np.int16)
        sf.write(source, samples, rate)
        first_tts = np.full(1280, -17000, dtype=np.int16)
        second_tts = np.zeros(800, dtype=np.int16)
        second_tts[200] = 22000  # Alignment landmark 25 ms into the 8 kHz clip.
        edits = []
        for index, (start, end, waveform, sr) in enumerate(
                [(120, 240, first_tts, rate), (530, 720, second_tts, 8000)], 1):
            clip = self.root / f"talk_text{index}.wav"
            sf.write(clip, waveform, sr)
            edits.append({"sentence_index": index, "start_ms": start, "end_ms": end,
                          "source_language": "de", "translation_lang": "zh",
                          "text_translated": f"译文{index}", "tts_audio": str(clip)})

        for mode, retained_intervals, second_offset_ms in [
            ("insertion", [(0, 240), (240, 720), (720, 1000)], 800),
            ("replacement", [(0, 120), (240, 530), (720, 1000)], 490),
        ]:
            with self.subTest(mode=mode):
                destination = self.root / f"{mode}.wav"
                record = render(source, edits, mode, destination)
                self.assertEqual(Path(record["audio"]), destination)
                result, file_rate = sf.read(destination, dtype="int16")
                self.assertEqual((file_rate, record["sample_rate"]), (rate, rate))
                pieces = record["pieces"]
                self.assertEqual([p["kind"] for p in pieces],
                                 ["original", "tts", "original", "tts", "original"])
                cursor = 0
                for piece in pieces:
                    self.assertEqual(piece["output_start_frame"], cursor)
                    self.assertAlmostEqual(piece["output_start_ms"], cursor * 1000 / rate)
                    cursor = piece["output_end_frame"]
                    self.assertAlmostEqual(piece["output_end_ms"], cursor * 1000 / rate)
                self.assertEqual((len(result), record["frames"]), (cursor, cursor))

                for piece, (begin_ms, end_ms) in zip(pieces[::2], retained_intervals):
                    begin, end = begin_ms * 16, end_ms * 16
                    self.assertEqual((piece["input_start_frame"], piece["input_end_frame"]), (begin, end))
                    np.testing.assert_array_equal(
                        result[piece["output_start_frame"]:piece["output_end_frame"]], samples[begin:end])

                first, second = pieces[1], pieces[3]
                np.testing.assert_array_equal(
                    result[first["output_start_frame"]:first["output_end_frame"]], first_tts)
                self.assertEqual((second["input_sample_rate"], second["input_start_frame"],
                                  second["input_end_frame"]), (8000, 0, 800))
                self.assertEqual((second["output_start_ms"], second["output_end_ms"]),
                                 (second_offset_ms, second_offset_ms + 100))
                clip_result = result[second["output_start_frame"]:second["output_end_frame"]]
                mapped_peak = second["output_start_frame"] + int(np.argmax(clip_result))
                self.assertEqual(mapped_peak, (second_offset_ms + 25) * 16)

    def test_missing_middle_tts_keeps_original_sentence_indices(self):
        row = self.translation("data/talk.wav", sentence_count=3)
        jobs, issues = self.plan([row], ["de/talk_text1.wav", "de/talk_text3.wav"])
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["source_audio"], row["audio"])
        self.assertEqual([(edit["sentence_index"], edit["text_translated"], Path(edit["tts_audio"]).name)
                          for edit in jobs[0]["edits"]],
                         [(1, "译文1", "talk_text1.wav"), (3, "译文3", "talk_text3.wav")])
        self.assertEqual([issue["sentence_index"] for issue in issues], [2])

    def test_same_filename_is_scoped_to_source_language(self):
        german = self.translation("recordings/a/talk.wav", "de")
        french = self.translation("recordings/b/talk.wav", "fr")
        jobs, issues = self.plan([german, french],
                                 ["de/talk_text1.wav", "fr/talk_text1.wav", "zh/talk_text1.wav"])
        self.assertEqual(issues, [])
        tts_dir = self.root / "tts"
        self.assertEqual({job["source_audio"]: Path(job["edits"][0]["tts_audio"]) for job in jobs},
                         {german["audio"]: tts_dir / "de/talk_text1.wav",
                          french["audio"]: tts_dir / "fr/talk_text1.wav"})

    def test_root_nested_and_other_language_wavs_are_ignored(self):
        row = self.translation("recordings/talk.wav", sentence_count=4)
        jobs, issues = self.plan([row], ["talk_text1.wav", "de/archive/talk_text2.wav",
                                         "fr/talk_text3.wav", "zh/talk_text4.wav"])
        self.assertEqual(jobs, [])
        self.assertCountEqual([issue["sentence_index"] for issue in issues], [1, 2, 3, 4])

    def test_manifest_cannot_reject_a_matching_name_or_supply_a_different_one(self):
        row = self.translation("recordings/talk.wav", sentence_count=2)
        directory = self.root / "tts/de"
        directory.mkdir(parents=True)
        manifest_rows = [
            {"source_audio": row["audio"], "sentence_index": 1, "status": "failed",
             "audio": "talk_text1.wav"},
            {"source_audio": row["audio"], "sentence_index": 2, "status": "success",
             "audio": "renamed.wav"},
        ]
        (directory / "manifest.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in manifest_rows), encoding="utf-8")
        jobs, issues = self.plan([row], ["de/talk_text1.wav", "de/renamed.wav"])
        self.assertEqual(len(jobs), 1)
        self.assertEqual([(e["sentence_index"], Path(e["tts_audio"])) for e in jobs[0]["edits"]],
                         [(1, directory / "talk_text1.wav")])
        self.assertEqual([issue["sentence_index"] for issue in issues], [2])

    def test_same_filename_within_source_language_is_ambiguous(self):
        first = self.translation("recordings/a/talk.wav")
        second = self.translation("recordings/b/talk.wav")
        jobs, issues = self.plan([first, second], ["de/talk_text1.wav"])
        self.assertEqual(jobs, [])
        self.assertCountEqual([issue["source_audio"] for issue in issues], [first["audio"], second["audio"]])
        for issue in issues:
            self.assertEqual(issue["sentence_index"], 1)
            self.assertIn("ambiguous", issue["reason"])

    def quota_jobs(self, language, counts):
        return [{"source_language": language, "source_audio": f"{language}_{index}.wav",
                 "edits": [{"sentence_index": n} for n in range(1, count + 1)]}
                for index, count in enumerate(counts)]

    def test_quota_counts_matching_tts_per_language_and_keeps_recordings_together(self):
        jobs = self.quota_jobs("de", [9, 1, 1, 1, 1, 1, 1, 1]) + self.quota_jobs("fr", [2, 6, 3, 5])
        modes = assign_modes(jobs, seed=42)
        self.assertEqual(modes, assign_modes(list(reversed(jobs)), seed=42))
        self.assertEqual(set(modes), {job["source_audio"] for job in jobs})
        self.assertEqual(set(modes.values()), {"insertion", "replacement"})
        # The German recording with nine edits makes an exact 8/8 split impossible.
        for language, expected_distance in [("de", 1), ("fr", 0)]:
            inserted = [j for j in jobs if j["source_language"] == language
                        and modes[j["source_audio"]] == "insertion"]
            self.assertEqual(abs(sum(len(j["edits"]) for j in inserted) - 8), expected_distance)

    def test_half_of_2000_tts_edits_for_each_of_eight_languages(self):
        languages = ("de", "en", "es", "fr", "it", "ja", "ko", "zh")
        jobs = [job for lang in languages for job in self.quota_jobs(lang, [3, 7] * 200)]
        modes = assign_modes(jobs, seed=42)
        totals = {lang: {"insertion": 0, "replacement": 0} for lang in languages}
        for job in jobs:
            totals[job["source_language"]][modes[job["source_audio"]]] += len(job["edits"])
        for language in languages:
            with self.subTest(language=language):
                self.assertEqual(totals[language], {"insertion": 1000, "replacement": 1000})

    def test_configurable_percentage_for_tts_edits_and_rows(self):
        jobs = self.quota_jobs("de", [9] + [1] * 11)  # 20 edits across 12 recordings.
        for percent, expected_edits, expected_rows in [(25, 5, 3), (50, 10, 6)]:
            with self.subTest(percent=percent):
                modes = assign_modes(jobs, seed=42, quota_unit="tts", insertion_percent=percent)
                self.assertEqual(sum(len(job["edits"]) for job in jobs
                                     if modes[job["source_audio"]] == "insertion"), expected_edits)
                modes = assign_modes(jobs, seed=42, quota_unit="rows", insertion_percent=percent)
                self.assertEqual(list(modes.values()).count("insertion"), expected_rows)


if __name__ == "__main__":
    unittest.main()
