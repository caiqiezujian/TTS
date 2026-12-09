"""Verify Fourth timestamps against the waveform clock for two edits of one recording."""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
import soundfile as sf

from codeswitch.annotation_batch import annotate_manifest
from codeswitch.annotation_map import build_record
from codeswitch.audio import render


def recording(path, duration_ms, rate, language, phrases):
    """Create a Fourth record and a PCM file with silence between labeled words."""
    samples = np.zeros(duration_ms * rate // 1000, dtype=np.int16)
    segments, timestamps = [], []
    for index, (start, end, words) in enumerate(phrases, 1):
        body = "".join(word for _, _, word in words)
        marked = f"<{language}><spk1>{body}"
        spans = []
        for left, right, word in words:
            samples[left * rate // 1000:right * rate // 1000] = 1000 * index
            spans.append(dict(start_ms=left, end_ms=right, text_plain=word,
                              language=language, speaker="spk1"))
        timestamps.append(dict(index=index, start_ms=start, end_ms=end, text=marked, text_plain=body,
                               language=language, speaker="spk1", spans=spans))
        segments.append(dict(source_text=marked))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, samples, rate)
    return {"audios": [str(path)],
            "messages": [{"role": "user", "content": "<audio>"},
                         {"role": "assistant", "content": "".join(s["source_text"] for s in segments)}],
            "output": json.dumps({"segments": segments, "error": None}, ensure_ascii=False),
            "timestamps": timestamps}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class SplicedAnnotationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "talk.wav"
        self.original = recording(self.source, 3000, 16000, "ko", [
            (50, 250, [(60, 240, "안녕하세요.")]),
            (390, 670, [(395, 480, " 오늘은"), (535, 660, " 비가")]),
            (730, 900, [(750, 890, " 와요.")]),
            (1100, 1350, [(1110, 1190, " 그런데"), (1220, 1340, " 내일은")]),
            (1820, 2230, [(1830, 1970, " 날씨가"), (2010, 2210, " 맑아요.")]),
            (2490, 2750, [(2510, 2730, " 감사합니다.")]),
        ])
        first = self.root / "ko/talk_text1.wav"
        second = self.root / "ko/talk_text2.wav"
        self.tts = [
            recording(first, 1400, 8000, "zh", [
                (80, 400, [(90, 180, "今"), (220, 390, "天")]),
                (590, 750, [(610, 730, "下雨")]),
                (780, 950, [(790, 940, "了。")]),
            ]),
            recording(second, 400, 16000, "zh", [
                (50, 300, [(60, 160, "晴"), (180, 290, "天。")]),
            ]),
        ]
        self.edits = [
            dict(sentence_index=1, start_ms=350, end_ms=950, source_language="ko", translation_lang="zh",
                 source_text=" 오늘은 비가 와요.", text_translated="今天下雨了。", tts_audio=str(first)),
            dict(sentence_index=2, start_ms=1800, end_ms=2400, source_language="ko", translation_lang="zh",
                 source_text=" 날씨가 맑아요.", text_translated="晴天。", tts_audio=str(second)),
        ]

    def timeline(self, mode, edits=None):
        return render(self.source, self.edits if edits is None else edits, mode, self.root / f"{mode}.wav")

    def assert_record(self, mode, expected, duration_ms):
        timeline = self.timeline(mode)
        row = build_record(timeline, self.original, self.tts)
        self.assertEqual(row["audios"], [timeline["audio"]])
        audio = sf.info(timeline["audio"])
        self.assertEqual(audio.frames * 1000 / audio.samplerate, duration_ms)
        output = row["output"]
        segments = (json.loads(output) if isinstance(output, str) else output)["segments"]
        stamps = row["timestamps"]
        self.assertEqual(len(segments), len(expected))
        self.assertEqual([s["index"] for s in stamps], list(range(1, len(expected) + 1)))
        transcript = []
        speakers = {}
        for index, (original_stamp, offset, voice) in enumerate(expected):
            with self.subTest(mode=mode, phrase=original_stamp["text_plain"]):
                stamp = stamps[index]
                source_text = segments[index]["source_text"]
                self.assertEqual(re.sub("<[^<>]+>", "", source_text), original_stamp["text_plain"])
                transcript.append(source_text)
                self.assertEqual((stamp["start_ms"], stamp["end_ms"]),
                                 (original_stamp["start_ms"] + offset, original_stamp["end_ms"] + offset))
                self.assertEqual([(s["start_ms"], s["end_ms"], s["text_plain"]) for s in stamp["spans"]],
                                 [(s["start_ms"] + offset, s["end_ms"] + offset, s["text_plain"])
                                  for s in original_stamp["spans"]])
                for child in stamp["spans"]:
                    speaker = child["speaker"]
                    self.assertEqual(child["language"], original_stamp["language"])
                    self.assertEqual(speakers.setdefault(voice, speaker), speaker)
                    self.assertRegex(speaker, r"^spk[1-9][0-9]*$")
                self.assertIn(f"<{speakers[voice]}>", source_text)
        assistant, = [msg["content"] for msg in row["messages"] if msg["role"] == "assistant"]
        self.assertEqual(re.sub("<[^<>]+>", "", assistant), re.sub("<[^<>]+>", "", "".join(transcript)))
        self.assertNotIn(speakers["ko"], [speakers["first_zh"], speakers["second_zh"]])

    def test_two_replacements_use_full_wav_durations_and_independent_phrase_times(self):
        intro, _, _, middle, _, tail = self.original["timestamps"]
        today, rain, final = self.tts[0]["timestamps"]
        sunny, = self.tts[1]["timestamps"]
        # 600 ms of Korean becomes 1400 ms, then 600 ms becomes 400 ms.
        self.assert_record("replacement", [(intro, 0, "ko"), (today, 350, "first_zh"),
                                           (rain, 350, "first_zh"), (final, 350, "first_zh"),
                                           (middle, 800, "ko"), (sunny, 2600, "second_zh"), (tail, 600, "ko")],
                           duration_ms=3600)

    def test_two_insertions_keep_all_source_phrases_once_and_shift_later_phrases(self):
        intro, korean1, korean2, middle, korean3, tail = self.original["timestamps"]
        today, rain, final = self.tts[0]["timestamps"]
        sunny, = self.tts[1]["timestamps"]
        self.assert_record("insertion", [(intro, 0, "ko"), (korean1, 0, "ko"), (korean2, 0, "ko"),
                                         (today, 950, "first_zh"), (rain, 950, "first_zh"), (final, 950, "first_zh"),
                                         (middle, 1400, "ko"), (korean3, 1400, "ko"),
                                         (sunny, 3800, "second_zh"), (tail, 1800, "ko")], duration_ms=4800)

    def test_replacement_splits_parent_between_timed_words(self):
        edit = dict(self.edits[0], start_ms=500, source_text=" 비가 와요.")
        row = build_record(self.timeline("replacement", [edit]), self.original, self.tts[:1])
        retained = row["timestamps"][1]
        self.assertEqual(retained["text_plain"], " 오늘은")
        self.assertEqual([(s["text_plain"], s["start_ms"], s["end_ms"]) for s in retained["spans"]],
                         [(" 오늘은", 395, 480)])

    def test_cut_through_a_word_is_rejected(self):
        for mode, changes in [("replacement", {"start_ms": 420}), ("insertion", {"end_ms": 800})]:
            with self.subTest(mode=mode):
                timeline = self.timeline(mode, [dict(self.edits[0], **changes)])
                with self.assertRaises(ValueError):
                    build_record(timeline, self.original, self.tts[:1])

    def test_tts_transcript_line_breaks_and_split_words(self):
        for lang, words, separator, expected in [
            ("zh", ("今天", "下雨。"), "\n", "今天下雨。"),
            ("en", ("Clear", "skies."), "\n", "Clear skies."),
            ("en", ("rain", "fall."), "", "rainfall."),
        ]:
            with self.subTest(text=expected):
                path = self.root / "ko/alternate.wav"
                clip = recording(path, 600, 16000, lang, [
                    (30, 200, [(50, 190, words[0])]), (250, 510, [(260, 500, words[1])]),
                ])
                clip["messages"][-1]["content"] = separator.join(s["text"] for s in clip["timestamps"])
                edit = dict(self.edits[0], tts_audio=str(path), text_translated=expected, translation_lang=lang)
                row = build_record(self.timeline("replacement", [edit]), self.original, [clip])
                timestamps = row["timestamps"][1:3]
                # A Korean sentence ending in a period precedes these two TTS phrases.
                joined = " " + expected if lang == "en" else expected
                self.assertEqual("".join(s["text_plain"] for s in timestamps), joined)
                self.assertEqual("".join(child["text_plain"] for s in timestamps for child in s["spans"]), joined)

    def test_batch_skips_record_with_missing_tts_and_continues(self):
        # First row needs both translations. The next row needs only the first one.
        bad = dict(self.timeline("replacement"), original_jsonl_line=1)
        good = dict(self.timeline("insertion", self.edits[:1]), original_jsonl_line=1)
        manifest, originals, clips, output, issues = [self.root / f"{name}.jsonl" for name in
                                                      ("splice", "original", "tts", "timestamped", "issues")]
        write_jsonl(manifest, [bad, good])
        write_jsonl(originals, [self.original])
        for tts_format in ("jsonl", "json_array"):
            with self.subTest(tts_format=tts_format):
                if tts_format == "jsonl":
                    write_jsonl(clips, self.tts[:1])
                else:
                    clips.write_text(json.dumps(self.tts[:1], indent=2, ensure_ascii=False), encoding="utf-8")
                self.assertEqual(annotate_manifest(manifest, originals, clips, output, issues), (1, 1))
                self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["audios"], [good["audio"]])
                issue = json.loads(issues.read_text(encoding="utf-8"))
                self.assertIn("talk_text2.wav", json.dumps(issue))


if __name__ == "__main__":
    unittest.main()
