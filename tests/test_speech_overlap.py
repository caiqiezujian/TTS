import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from codeswitch.overlap import Recording, atomic_json, plan, windows
from codeswitch.overlap_audio import build
from plan_speech_overlaps import LIMITS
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
        return build(file, self.root / "wav", self.root / "rows.jsonl", self.root / "issues.jsonl", 8, 2)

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
        self.assertAlmostEqual(row["overlap"]["achieved_sir_db"], 8, places=3)

    def test_no_post_speech_and_shortfall(self):
        manifest = self.match({("zh", "en"): 2, ("en", "zh"): 1})
        self.assertEqual(manifest["directions"]["zh_over_en"]["missing"], 1)
        self.assertEqual(manifest["directions"]["en_over_zh"]["selected"], 0)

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

    def test_no_cut_through_spoken_span(self):
        rec = Recording({"frames": 18000, "sample_rate": 1000},
                        [(0, 4700), (4700, 10600), (10700, 14500)])
        for window in windows(rec, 3000, 7000, 250):
            self.assertFalse(window.end_min <= 10000 <= window.end_max)
            self.assertFalse(window.start_min <= 10000 <= window.start_max)


if __name__ == "__main__":
    unittest.main()
