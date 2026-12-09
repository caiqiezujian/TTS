import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import soundfile as sf

from codeswitch.overlap import Recording, atomic_json, plan, windows
from codeswitch.overlap_audio import build, mix_dominant_speech
from codeswitch.overlap_candidates import record_languages
from build_speech_overlaps import FOREGROUND_ADVANTAGE_DB
from plan_speech_overlaps import DIRECTION_TARGETS, LIMITS
from tests.test_spliced_annotations import recording, write_jsonl


class SpeechOverlapTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.base = recording(self.root / "base.wav", 12000, 16000, "en", [
            (0, 8700, [(0, 1600, "First."), (1600, 6100, " Hidden."), (6100, 8700, " Return.")])
        ])
        self.front = recording(self.root / "front.wav", 9500, 22050, "zh", [
            (2200, 4000, [(2200, 4000, "重叠")]), (4000, 6700, [(4000, 6700, "发言。")])
        ])
        # A time-varying base makes outside-window equality meaningful.
        with sf.SoundFile(self.root / "base.wav") as stream:
            audio = stream.read(dtype="int16")
        audio[:8700 * 16] += np.arange(8700 * 16, dtype="int64") % 300
        sf.write(self.root / "base.wav", audio, 16000)
        self.source = self.root / "source.jsonl"
        write_jsonl(self.source, [self.base, self.front])
        self.config = dict(LIMITS, duration_ms=[4500, 4500], edge_padding_ms=0)

    def match(self, targets=None):
        return plan(self.source, targets or {("zh", "en"): 1}, 42, 10, self.config)

    def run_build(self, manifest):
        file = self.root / "matches.json"
        atomic_json(file, manifest)
        return build(file, self.root / "wav", self.root / "rows.jsonl", self.root / "issues.jsonl",
                     FOREGROUND_ADVANTAGE_DB, 2)

    def test_mix_within_parent_and_resume(self):
        manifest = self.match()
        m, = manifest["matches"]
        self.assertEqual([m["base"][k] for k in ("start_ms", "end_ms")], [1600, 6100])
        self.assertEqual([m["foreground"][k] for k in ("start_ms", "end_ms")], [2200, 6700])
        self.assertEqual((m["simultaneous_speech_ms"], m["resume_delay_ms"], m["resume_speech_ms"]),
                         (4500, 0, 2600))
        self.assertEqual(self.run_build(manifest), (1, 0))
        row = json.loads((self.root / "rows.jsonl").read_text(encoding="utf-8"))
        self.assertEqual([t["text_plain"] for t in row["timestamps"]], ["First.", "重叠", "发言。", " Return."])
        self.assertEqual([t["start_ms"] for t in row["timestamps"]], [0, 1600, 3400, 6100])
        self.assertEqual([t["end_ms"] for t in row["timestamps"]], [1600, 3400, 6100, 8700])
        self.assertEqual([t["speaker"] for t in row["timestamps"]], ["spk1", "spk2", "spk2", "spk1"])
        original, rate = sf.read(self.base["audios"][0], dtype="int16")
        mixed, mixed_rate = sf.read(row["audios"][0], dtype="int16")
        self.assertEqual((rate, len(original)), (mixed_rate, len(mixed)))
        np.testing.assert_array_equal(mixed[:25600], original[:25600])
        np.testing.assert_array_equal(mixed[97600:], original[97600:])
        self.assertFalse(np.array_equal(mixed[25600:97600], original[25600:97600]))
        self.assertGreaterEqual(row["overlap"]["achieved_sir_db"], FOREGROUND_ADVANTAGE_DB - 0.2)
        self.assertLess(row["overlap"]["achieved_sir_db"], FOREGROUND_ADVANTAGE_DB + 8)

    def test_background_accent_is_muffled_but_remains_in_mix(self):
        rate = 16000
        t = np.arange(rate * 2) / rate
        # Separate channels let the test measure each contribution in the actual mix.
        accent = np.where((t >= 1) & (t < 1.3), 3.0, 1.0)
        base = 0.08 * accent * (np.sin(2*np.pi*300*t) + np.sin(2*np.pi*4000*t))
        speech = np.where((t >= 1) & (t < 1.3), 0.06, 0.18) * np.sin(2*np.pi*530*t)
        bg, fg = np.column_stack([base, t*0]), np.column_stack([t*0, speech])
        active = np.ones(len(t), bool)
        mix, stats = mix_dominant_speech(bg, fg, active, active, rate, FOREGROUND_ADVANTAGE_DB)
        self.assertTrue(np.isfinite(mix).all())
        for left, right in ((0.3, 0.5), (1.05, 1.25)):
            residual, main = mix[int(left*rate):int(right*rate)].T
            ratio = 10*np.log10(np.mean(main**2)/np.mean(residual**2))
            self.assertGreaterEqual(ratio, FOREGROUND_ADVANTAGE_DB - 1)
            self.assertLess(ratio, FOREGROUND_ADVANTAGE_DB + 10)
            spectrum = np.abs(np.fft.rfft(residual))
            self.assertLess(spectrum[800], 0.20 * spectrum[60])
        self.assertGreaterEqual(stats["achieved_sir_db"], FOREGROUND_ADVANTAGE_DB - 1)

    def test_pause_and_extremely_weak_base_are_reported(self):
        rate = 16000
        bg = np.full((rate*2, 1), 0.2)
        voice = np.full_like(bg, 0.1)
        active = np.ones(len(bg), bool)
        with self.assertRaisesRegex(ValueError, "too weak"):
            mix_dominant_speech(bg * 0.0001, voice, active, active, rate, FOREGROUND_ADVANTAGE_DB)
        voice[8000:11200] = 0  # A short pause should not turn the background up.
        mixed, _ = mix_dominant_speech(bg, voice, active, active, rate, FOREGROUND_ADVANTAGE_DB)
        self.assertGreater(mixed[10000, 0], 0)
        self.assertLess(mixed[10000, 0], 0.01)
        voice[8000:20000] = 0
        with self.assertRaisesRegex(ValueError, "foreground pause"):
            mix_dominant_speech(bg, voice, active, active, rate, FOREGROUND_ADVANTAGE_DB)
        speech = active.copy()
        speech[8000:20000] = False
        mix_dominant_speech(bg, voice, speech, active, rate, FOREGROUND_ADVANTAGE_DB)

    def test_foreground_tail_padding_restores_original_audio_and_words(self):
        self.base = recording(self.root / "base.wav", 10000, 16000, "en", [
            (0, 1600, [(0, 1600, "First.")]), (1600, 6100, [(1600, 6100, " Hidden.")]),
            (6100, 6320, [(6100, 6320, " Yes.")]), (6350, 9200, [(6350, 9200, " Return.")])])
        write_jsonl(self.source, [self.base, self.front])
        manifest = self.match()
        m, = manifest["matches"]
        # Planned 250 ms of Chinese tail padding overlaps a whole, audible English word.
        self.assertEqual(m["base"]["end_ms"], 6100)
        m["base"]["end_ms"] += 250
        m["foreground"]["end_ms"] += 250
        m["duration_ms"] += 250
        self.assertEqual(self.run_build(manifest), (1, 0))
        row = json.loads((self.root/"rows.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["overlap"]["end_ms"], 6100)
        self.assertEqual([(s["start_ms"], s["text_plain"], s["speaker"]) for s in row["timestamps"][-2:]],
                         [(6100, " Yes.", "spk1"), (6350, " Return.", "spk1")])
        original, rate = sf.read(self.base["audios"][0], dtype="int16")
        mixed, _ = sf.read(row["audios"][0], dtype="int16")
        np.testing.assert_array_equal(original[6100*rate//1000:], mixed[6100*rate//1000:])

    def test_no_post_speech_and_shortfall(self):
        manifest = self.match({("zh", "en"): 2, ("en", "zh"): 1})
        self.assertEqual(manifest["directions"]["zh_over_en"]["missing"], 1)
        self.assertEqual(manifest["directions"]["en_over_zh"]["selected"], 0)

    def test_two_speakers_in_foreground_keep_distinct_identities(self):
        stamps = self.front["timestamps"]
        stamps[1] = json.loads(json.dumps(stamps[1]).replace("spk1", "spk2"))
        labels = [stamp["text"] for stamp in stamps]
        self.front["messages"][-1]["content"] = "".join(labels)
        self.front["output"] = json.dumps({"segments": [{"source_text": text} for text in labels]})
        write_jsonl(self.source, [self.base, self.front])
        self.assertEqual(self.run_build(self.match()), (1, 0))
        row = json.loads((self.root / "rows.jsonl").read_text(encoding="utf-8"))
        expected = ["spk1", "spk2", "spk3", "spk1"]
        self.assertEqual([s["speaker"] for s in row["timestamps"]], expected)
        self.assertEqual([s["spans"][0]["speaker"] for s in row["timestamps"]], expected)

    def test_refuses_changed_annotation(self):
        manifest = self.match()
        write_jsonl(self.source, [self.front, self.base])
        self.assertEqual(self.run_build(manifest), (0, 1))
        self.assertIn("changed", (self.root / "issues.jsonl").read_text())
        self.assertEqual(list((self.root / "wav").iterdir()), [])

    def test_checks_waveform_for_silent_recovery(self):
        manifest = self.match()
        path = self.base["audios"][0]
        signal, rate = sf.read(path, dtype="int16")
        signal[6100 * 16:] = 0
        sf.write(path, signal, rate)
        self.assertEqual(self.run_build(manifest), (0, 1))
        self.assertIn("post-overlap base speech is silent", (self.root / "issues.jsonl").read_text())

    def test_opening_and_non_grid_duration(self):
        base = recording(self.root / "ko.wav", 9000, 16000, "ko", [
            (0, 4437, [(0, 4437, "시작")]), (4437, 7537, [(4437, 7537, " 계속")])])
        fg = recording(self.root / "en.wav", 6000, 16000, "en", [
            (1200, 5637, [(1200, 5637, "Excuse me.")])])
        write_jsonl(self.source, [base, fg])
        manifest = plan(self.source, {("en", "ko"): 1}, 1, 10, dict(LIMITS, edge_padding_ms=0))
        match, = manifest["matches"]
        self.assertEqual((match["base"]["start_ms"], match["duration_ms"]), (0, 4437))
        self.assertEqual(self.run_build(manifest), (1, 0))
        row = json.loads((self.root / "rows.jsonl").read_text(encoding="utf-8"))
        self.assertEqual([s["language"] for s in row["timestamps"]], ["en", "ko"])
        self.assertEqual([s["speaker"] for s in row["timestamps"]], ["spk1", "spk2"])

    def test_all_configured_language_directions_can_resume_the_base(self):
        langs = "zh en ko ja ru pt es fr de".split()
        self.assertEqual(DIRECTION_TARGETS, {(a, b): 600 for a in langs for b in langs if a != b})
        words = ["预算", "budget", "예산", "予算", "бюджет", "orçamento", "presupuesto", "budget", "Budget"]
        rows = [recording(self.root / f"{lang}.wav", 7500, 16000, lang, [
            (0, 4500, [(0, 4500, word)]), (4500, 7300, [(4500, 7300, word)])])
            for lang, word in zip(langs, words)]
        write_jsonl(self.source, rows)
        manifest = self.match(dict.fromkeys(DIRECTION_TARGETS, 1))
        self.assertEqual(len(manifest["matches"]), 72)
        self.assertEqual(self.run_build(manifest), (72, 0))
        output = (self.root / "rows.jsonl").read_text(encoding="utf-8").splitlines()
        pairs = set()
        for raw in output:
            row = json.loads(raw)
            front, base = row["timestamps"]
            self.assertEqual([front["speaker"], base["speaker"]], ["spk1", "spk2"])
            pairs.add((front["language"], base["language"]))
        self.assertEqual(pairs, set(DIRECTION_TARGETS))

    def test_no_cut_through_spoken_span(self):
        rec = Recording({"frames": 18000, "sample_rate": 1000},
                        [(0, 4700), (4700, 10600), (10700, 14500)])
        for window in windows(rec, 3000, 7000, 250):
            self.assertFalse(window.end_min <= 10000 <= window.end_max)
            self.assertFalse(window.start_min <= 10000 <= window.start_max)

    def test_exclude_relocated_names_before_sampling_either_role(self):
        for old, new in [("base.wav", "base_2.wav"), ("front.wav", "front_2.wav")]:
            shutil.copyfile(self.root / old, self.root / new)
        keep_base = dict(self.base, audios=["base_2.wav"])
        keep_front = dict(self.front, audios=["front_2.wav"])
        mixed = dict(keep_base, messages=[*keep_base["messages"], {"role": "assistant", "content": "<zh>你好"}])
        regional = dict(keep_base, messages=[{"role": "assistant", "content": "<EN>Hi<en-US>Hi"}])
        no_tags = dict(keep_base, messages=[{"role": "system", "content": "<zh><en>"}])
        write_jsonl(self.source, [self.base, self.front, keep_base, keep_front, mixed, regional, no_tags,
                                 dict(self.base, audios=["elsewhere/base.wav"], messages=None)])
        with self.source.open("ab") as handle:
            handle.write(b'\n{"audio":"broken.wav","num":NaN,"messages":[]}\n')
        excluded = self.root / "processed.jsonl"
        excluded.write_text('\n'.join(map(json.dumps, [
            {"audios": [r"Q:\archive\BASE.wav"]}, {"audio": "/other/front.wav"},
            {"source_audio": "/another/base.wav"}, {"audio": "/unmatched/file.wav"}])), encoding="utf-8-sig")
        manifest = plan(self.source, {("zh", "en"): 1}, 42, 1, self.config, excluded_jsonl=excluded)
        stats = manifest["candidate_filter"]
        self.assertEqual((stats["exclusion_rows"], stats["exclusion_unique_names"],
                          stats["exclusion_names_found"], stats["excluded_rows"]), (4, 3, 2, 3))
        self.assertEqual(stats["monolingual_by_language"], {"en": 1, "zh": 1})
        self.assertEqual(stats["eligible_by_language"], {"en": 1, "zh": 1})
        self.assertEqual(manifest["counts"]["multilingual"], 2)
        self.assertEqual(manifest["counts"]["no_language"], 1)
        self.assertEqual(manifest["counts"]["malformed"], 1)
        self.assertEqual(manifest["counts"]["blank"], 1)
        m, = manifest["matches"]
        self.assertEqual((m["base"]["line"], m["foreground"]["line"]), (3, 4))
        self.assertEqual(self.run_build(manifest), (1, 0))

    def test_statistics_rule_and_multiturn_annotation_are_consistent(self):
        row = dict(messages=[{"role": "system", "content": "<ja>"},
                             {"role": "user", "content": "<audio><zh>"},
                             {"role": "assistant", "content": "<EN-us><spk1><|WAIT|>"},
                             {"role": "assistant", "content": "<en-US><abc><eng><EN>"}])
        self.assertEqual(record_languages(row), {"en-us", "abc", "eng", "en"})
        with self.assertRaises(ValueError):
            record_languages({"messages": [*row["messages"], {"role": "assistant", "content": []}]})
        # A monolingual recording with differently cased tags in separate answers.
        # Time-aligned source_text still uses lowercase tags.
        self.front["messages"][-1:] = [
            {"role": "assistant", "content": "<ZH><spk1>重叠"},
            {"role": "user", "content": "<audio>"},
            {"role": "assistant", "content": "<zh><spk1>发言。"}]
        write_jsonl(self.source, [self.base, self.front])
        manifest = self.match()
        self.assertEqual(self.run_build(manifest), (1, 0))
        row = json.loads((self.root / "rows.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["messages"][-1]["content"].count("发言。"), 1)

    def test_unidentifiable_exclusion_reports_line(self):
        excluded = self.root / "processed.jsonl"
        write_jsonl(excluded, [{"audio": "first.wav"}, {"messages": []}])
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            plan(self.source, {("zh", "en"): 1}, 42, 1, self.config, excluded_jsonl=excluded)

    def test_builds_existing_primary_language_plan(self):
        text = json.dumps(self.base).replace("<en>", "<en-US>").replace('"en"', '"en-US"')
        write_jsonl(self.source, [json.loads(text), self.front])
        manifest = self.match({("zh", "en-us"): 1})
        self.assertEqual(self.run_build(manifest), (1, 0))
        manifest["version"] = 1
        manifest.pop("candidate_filter")
        manifest["matches"][0]["base"]["language"] = "en"
        self.assertEqual(self.run_build(manifest), (1, 0))


if __name__ == "__main__":
    unittest.main()
