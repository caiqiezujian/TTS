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
        tts_dir = self.root / "tts"
        tts_dir.mkdir()
        for index in (1, 3):
            sf.write(tts_dir / f"talk_text{index}.wav", np.zeros(80, dtype=np.int16), 8000)
        translations = self.root / "translations.jsonl"
        sentences = [{"start_ms": n * 100, "end_ms": n * 100 + 50, "text": f"Teil {n}",
                      "languages": ["de"], "speaker": "spk1", "text_translated": f"译文{n}"}
                     for n in (1, 2, 3)]
        row = {"audio": "data/talk.wav", "translation_lang": "zh",
               "audio_duration_ms": 1000, "sentences": sentences}
        translations.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

        jobs, issues = load_jobs(translations, tts_dir)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["source_audio"], row["audio"])
        self.assertEqual([(edit["sentence_index"], edit["text_translated"], Path(edit["tts_audio"]).name)
                          for edit in jobs[0]["edits"]],
                         [(1, "译文1", "talk_text1.wav"), (3, "译文3", "talk_text3.wav")])
        self.assertEqual([issue["sentence_index"] for issue in issues], [2])

    def test_quota_counts_matching_tts_per_language_and_keeps_recordings_together(self):
        jobs = []
        for language, counts in [("de", [9, 1, 1, 1, 1, 1, 1, 1]), ("fr", [2, 6, 3, 5])]:
            for index, count in enumerate(counts):
                jobs.append({"source_language": language, "source_audio": f"{language}_{index}.wav",
                             "edits": [{"sentence_index": n} for n in range(1, count + 1)]})
        modes = assign_modes(jobs, seed=42)
        self.assertEqual(modes, assign_modes(list(reversed(jobs)), seed=42))
        self.assertEqual(set(modes), {job["source_audio"] for job in jobs})
        self.assertEqual(set(modes.values()), {"insertion", "replacement"})
        for language in ("de", "fr"):
            inserted = [j for j in jobs if j["source_language"] == language
                        and modes[j["source_audio"]] == "insertion"]
            self.assertEqual(sum(len(j["edits"]) for j in inserted), 2)


if __name__ == "__main__":
    unittest.main()
