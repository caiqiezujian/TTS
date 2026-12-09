"""Map Fourth semantic segments and their timed children onto a rendered splice."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import groupby
import json
import os
import re
import unicodedata

from .audio import _frame
from .plan import canonical_language


TAG = re.compile(r"<([^<>]+)>")
LANGUAGE = re.compile(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*")
SPEAKER = re.compile(r"spk[1-9][0-9]*")
HEADER_TIME = re.compile(r"\[\d+(?:\.\d+)?ms\](?=<(?:spk[1-9][0-9]*|[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*)>)")


@dataclass
class Unit:
    start: int                       # frames in this input WAV
    end: int
    parts: list[tuple[str, str, str]]  # (language, local speaker, text)
    children: list[Unit]
    metadata: dict


def _tagged(text, initial=(None, None), *, layout=False):
    """Read inherited headers; only a newline before a header is semantic layout."""
    if not isinstance(text, str):
        raise ValueError("expected transcript text")
    lang, speaker = initial
    chars = []
    pending = {}
    pos = 0
    for header in [*TAG.finditer(text), None]:
        body = text[pos:header.start() if header else len(text)]
        if "<" in body or ">" in body:
            raise ValueError("malformed transcript header")
        if layout and header and body.endswith(("\n", "\r")):
            # The TTS aligner separates phrases with newlines. A word boundary
            # in a spaced language survives removal of the layout marker.
            body = body.rstrip("\r\n")
            if lang and canonical_language(lang) not in {"zh", "ja", "yue", "th"} and body and not body[-1].isspace():
                body += " "
        if body.strip():
            if lang is None or speaker is None:
                raise ValueError("missing initial language/speaker header")
            pending.clear()
        chars.extend((lang, speaker, c) for c in body)
        if header is None:
            break
        value = header[1]
        if LANGUAGE.fullmatch(value):
            kind, lang = "language", value
        elif SPEAKER.fullmatch(value):
            kind, speaker = "speaker", value
        else:
            raise ValueError(f"unknown transcript header <{value}>")
        if kind in pending and value != pending[kind]:
            raise ValueError(f"conflicting {kind} headers")
        pending[kind] = value
        pos = header.end()
    if pending:
        raise ValueError("trailing transcript header")
    return chars


def _reference(record):
    answers = [m for m in record["messages"] if m.get("role") == "assistant"]
    if len(answers) != 1:
        raise ValueError("expected one assistant transcript")
    content = answers[0]["content"]
    original = answers[0].get("content_original")
    clean = content if original == content else HEADER_TIME.sub("", content)
    if original is not None and original != clean:
        raise ValueError("content_original disagrees with the transcript")
    return _tagged(clean, layout=True)


def _plain(text):
    if not isinstance(text, str):
        raise ValueError("expected segment text")
    return TAG.sub("", text)


def _partition(chars, labels):
    """Assign the exact reference characters to the supplied segment boundaries."""
    bodies = [_plain(label) for label in labels]
    pos = 0
    if "".join(bodies) == "".join(c[2] for c in chars):
        # Preserve exact leading/trailing spaces, including individually timed
        # whitespace when the strict Fourth representation is already available.
        for body in bodies:
            yield chars[pos:pos + len(body)]
            pos += len(body)
        return
    for i, body in enumerate(bodies):
        if i and (bodies[i-1][-1:].isspace() or body[:1].isspace()):
            if not any(c[2].isspace() for c in chars[max(pos-1, 0):pos+1]):
                raise ValueError("annotated word boundary is missing from the assistant reference")
        need = sum(not ch.isspace() for ch in body)
        start = pos
        while pos < len(chars) and need:
            need -= not chars[pos][2].isspace()
            pos += 1
        if need:
            raise ValueError("segment text exceeds the assistant reference")
        if not body.strip() or body[-1].isspace() or i == len(labels) - 1:
            while pos < len(chars) and chars[pos][2].isspace():
                pos += 1
        yield chars[start:pos]
    if pos != len(chars):
        raise ValueError("segments do not cover the assistant reference")


def _parts(chars):
    """Assign leading/trailing layout to the adjacent speech in this unit."""
    states = [c[:2] for c in chars if not c[2].isspace()]
    if states and chars:
        i = 0
        while chars[i][2].isspace():
            chars[i] = (*states[0], chars[i][2])
            i += 1
        i = len(chars) - 1
        while chars[i][2].isspace():
            chars[i] = (*states[-1], chars[i][2])
            i -= 1
    return [(lang, speaker, "".join(c[2] for c in group))
            for (lang, speaker), group in groupby(chars, key=lambda c: c[:2])]


def _words(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _check_text(label, chars):
    expected = "".join(c[2] for c in chars)
    if _words(_plain(label)) != _words(expected):
        raise ValueError(f"segment text differs from reference: {label!r} / {expected!r}")
    if TAG.search(label):
        spoken = [c for c in chars if not c[2].isspace()]
        if not spoken:
            raise ValueError("unexpected header on a spacing-only segment")
        tagged = _tagged(label, spoken[0][:2])
        if [c for c in tagged if not c[2].isspace()] != spoken:
            raise ValueError(f"language or speaker header differs from reference: {label!r}")


def _unit(raw, chars, rate, frames, lower, upper, *, child=False):
    start = _frame(raw["start_ms"], rate, frames)
    end = _frame(raw["end_ms"], rate, frames)
    if not lower <= start < end <= upper:
        raise ValueError("timestamp is empty or outside its parent interval")
    parts = _parts(chars)
    if not parts:
        raise ValueError("timestamp has no corresponding reference text")
    if "text_plain" in raw and TAG.search(raw["text_plain"]):
        raise ValueError("unexpected header in text_plain")
    for key in ("source_text", "text", "text_plain"):
        if key in raw:
            _check_text(raw[key], chars)
    for i, field in enumerate(("language", "speaker")):
        values = {p[i] for p in parts}
        if len(values) == 1 and raw.get(field, parts[0][i]) != parts[0][i]:
            raise ValueError(f"timestamp {field} differs from reference")
        if field + "s" in raw:
            labels = raw[field + "s"]
            if not isinstance(labels, list) or set(labels) != values:
                raise ValueError(f"timestamp {field}s differ from reference")
    children = []
    if raw.get("spans") is not None:
        spans = raw["spans"]
        if child or not isinstance(spans, list) or not spans:
            raise ValueError("invalid timed spans")
        labels = [s.get("text_plain", s.get("text", s.get("source_text"))) for s in spans]
        for s, sub in zip(spans, list(_partition(chars, labels))):
            unit = _unit(s, sub, rate, frames, start, end, child=True)
            if len(unit.parts) != 1 or (children and unit.start < children[-1].start):
                raise ValueError("mixed or unordered timed child span")
            children.append(unit)
        # Rebuild the parent from the same child strings, including whitespace
        # whose owner moved from one header to the next at a word boundary.
        parts = [p for u in children for p in u.parts]
    metadata = {k: raw[k] for k in ("backend", "alignment_text") if k in raw}
    if raw.get("merge_source_units"):
        origins = []
        for origin in raw["merge_source_units"]:
            a, b = (_frame(origin[k], rate, frames) for k in ("start_ms", "end_ms"))
            if not start <= a < b <= end:
                raise ValueError("merge origin outside semantic unit")
            origins.append((a, b, origin))
        metadata["origins"] = origins
    return Unit(start, end, parts, children, metadata)


def _read(record, rate, frames):
    annotation = record["output"]
    if isinstance(annotation, str):
        annotation = json.loads(annotation)
    if annotation.get("error") is not None:
        raise ValueError("unsuccessful segment annotation")
    segments = annotation["segments"]
    stamps = record["timestamps"]
    if not isinstance(segments, list) or not segments or not isinstance(stamps, list) or len(stamps) != len(segments):
        raise ValueError("expected one timestamp per semantic segment")
    if any("index" in s for s in stamps):
        stamps = sorted(stamps, key=lambda s: s["index"])
        if any(type(s["index"]) is not int or s["index"] != i for i, s in enumerate(stamps, 1)):
            raise ValueError("invalid timestamp indices")
    labels = [s["source_text"] for s in segments]
    units = []
    for stamp, label, chars in zip(stamps, labels, list(_partition(_reference(record), labels))):
        if not _plain(label).strip():
            raise ValueError("empty semantic segment")
        _check_text(label, chars)
        unit = _unit(stamp, chars, rate, frames, 0, frames)
        if units and units[-1].start > unit.start:
            raise ValueError("out-of-order segment onsets")
        units.append(unit)
    return units


def _select(units, lower, upper):
    """Split a partially retained semantic segment only between documented children."""
    for unit in units:
        if unit.end <= lower or upper <= unit.start:
            continue
        if lower <= unit.start and unit.end <= upper:
            yield unit
            continue
        kept = []
        for child in unit.children or [unit]:
            if child.end <= lower or upper <= child.start:
                continue
            if child.start < lower or upper < child.end:
                raise ValueError(f"splice cuts inside a spoken span at input frames [{child.start}, {child.end})")
            kept.append(child)
        if kept:
            yield replace(unit, start=kept[0].start, end=max(c.end for c in kept),
                          parts=[p for c in kept for p in c.parts], children=kept)


def _interval_fields(start, end, convert):
    a, b = convert(start), convert(end)
    if a >= b:
        raise ValueError("timestamp collapses after resampling")
    return {"start_ms": a, "end_ms": b}


def _stamp(unit, convert, speakers, *, leading=""):
    parts = [(lang, speakers[spk], (leading if i == 0 else "") + text)
             for i, (lang, spk, text) in enumerate(unit.parts)]
    plain = "".join(text for _, _, text in parts)
    # Collapse repeated identical header pairs across adjacent timed children.
    groups = groupby(parts, key=lambda part: part[:2])
    marked = "".join(f"<{lang}><{spk}>" + "".join(p[2] for p in group) for (lang, spk), group in groups)
    result = dict(_interval_fields(unit.start, unit.end, convert), source_text=marked, text=marked, text_plain=plain)
    for i, field in enumerate(("language", "speaker")):
        values = list(dict.fromkeys(p[i] for p in parts))
        result[field + "s"] = values
        if len(values) == 1:
            result[field] = values[0]
    if not plain.strip():
        # Fourth's timed-span reader accepts an unmarked spacing-only child.
        result["text"] = result["source_text"] = plain
    if unit.children:
        result["spans"] = [_stamp(c, convert, speakers, leading=leading if i == 0 else "")
                           for i, c in enumerate(unit.children)]
    result.update((k, v) for k, v in unit.metadata.items() if k != "origins")
    origins = [dict(origin, **_interval_fields(a, b, convert)) for a, b, origin in unit.metadata.get("origins", [])
               if unit.start <= a and b <= unit.end]
    if origins:
        result["merge_source_units"] = origins
    return result


def _separator(previous, following):
    if not previous or not following or previous[-1].isspace() or following[0].isspace():
        return ""
    # Spliced pieces are independent utterances. Separate adjacent written
    # words in alphabetic scripts while leaving Han/Kana boundaries intact.
    scripts = ("LATIN ", "CYRILLIC ", "ARABIC ", "HANGUL ", "GREEK ")

    def word(ch):
        return ch.isdigit() or unicodedata.name(ch, "").startswith(scripts)

    right, left = following[0], previous[-1]
    return " " if word(right) and (word(left) or left in '.!?,:;…') else ""


def _text(units):
    return "".join(text for u in units for _, _, text in u.parts)


def _check_edit(piece, units, target=False):
    parts = [p for u in units for p in u.parts if p[2].strip()]
    language = canonical_language(piece["translation_lang" if target else "source_language"])
    if not parts or not language or any(canonical_language(p[0]) != language for p in parts):
        raise ValueError("TTS target language mismatch" if target else "source language or edit interval mismatch")
    if not target and piece.get("source_speaker") and any(p[1] != piece["source_speaker"] for p in parts):
        raise ValueError("edit contains a different source speaker")
    expected = piece["text_translated"] if target else piece.get("source_text")
    if target and (not isinstance(expected, str) or not expected.strip()):
        raise ValueError("missing TTS translation")
    if expected is not None and _words(expected) != _words(_text(units)):
        raise ValueError(f"{'TTS translation' if target else 'source sentence'} text differs: {expected!r} / {_text(units)!r}")


def _build(timeline, original, tts_records):
    rate, source_frames = timeline["sample_rate"], timeline["source_frames"]
    if any(type(n) is not int or n <= 0 for n in (rate, source_frames, timeline["frames"])):
        raise ValueError("expected positive integer sample rate and frame counts")
    originals = _read(original, rate, source_frames)
    old_ids = {spk for u in originals for _, spk, _ in u.parts}
    source_speakers = {spk: spk for spk in old_ids}
    next_id = 1 + max(int(spk[3:]) for spk in old_ids)
    tts_ids = {}
    stamps = []
    out_cursor = source_cursor = tts_index = 0
    mode = timeline["mode"]
    if mode not in ("replacement", "insertion"):
        raise ValueError("unknown splice mode")
    for piece in timeline["pieces"]:
        start, end = piece["input_start_frame"], piece["input_end_frame"]
        out, stop = piece["output_start_frame"], piece["output_end_frame"]
        in_rate = piece["input_sample_rate"]
        if not all(type(i) is int for i in (start, end, out, stop, in_rate)) or not 0 <= start < end or in_rate <= 0:
            raise ValueError("invalid splice input frame range/rate")
        written_frames = ((end - start) * rate + in_rate - 1) // in_rate
        if out != out_cursor or stop - out != written_frames:
            raise ValueError("invalid splice output frame range")
        if piece["kind"] == "original":
            if in_rate != rate or start != source_cursor or end > source_frames:
                raise ValueError("invalid original input frame range")
            units = list(_select(originals, start, end))
            speakers = source_speakers
            source_cursor = end
        elif piece["kind"] == "tts":
            a, b = piece["source_start_frame"], piece["source_end_frame"]
            seam = a if mode == "replacement" else b
            if not 0 <= a < b <= source_frames or source_cursor != seam:
                raise ValueError("source edit interval does not match the splice")
            bounds = tuple(_frame(piece[k], rate, source_frames) for k in ("source_start_ms", "source_end_ms"))
            if (a, b) != bounds:
                raise ValueError("source edit frame bounds differ from its timestamps")
            if canonical_language(piece["source_language"]) == canonical_language(piece["translation_lang"]):
                raise ValueError("source and TTS translation languages coincide")
            if start != 0 or tts_index >= len(tts_records):
                raise ValueError("missing full local TTS annotation")
            try:
                # An insertion retains the entire sentence. Its declared onset
                # can be inside a timed phrase without cutting any audio there.
                ambiguous_onset = mode == "insertion" and any(
                    leaf.start < a < leaf.end for u in originals for leaf in (u.children or [u]))
                if not ambiguous_onset:
                    _check_edit(piece, list(_select(originals, a, b)))
                units = _read(tts_records[tts_index], in_rate, end)
                _check_edit(piece, units, target=True)
            except ValueError as exc:
                raise ValueError(f"{piece['input_audio']}: {exc}") from exc
            source_cursor = b
            tts_index += 1
            path = os.path.normcase(os.path.normpath(piece["input_audio"]))
            voice_id = piece.get("voice_id")
            identity = ("voice", voice_id.strip()) if isinstance(voice_id, str) and voice_id.strip() else ("file", path)
            speakers = tts_ids.setdefault(identity, {})
            for u in units:
                for _, spk, _ in u.parts:
                    if spk not in speakers:
                        speakers[spk] = f"spk{next_id}"
                        next_id += 1
        else:
            raise ValueError("unknown piece kind")

        def convert(frame):
            # Use the same sample grids as render(). A polyphase resample can
            # round the complete WAV length up to the next output frame.
            offset = ((frame - start) * rate * 2 + in_rate) // (2 * in_rate)
            mapped = stop if frame == end else out + offset
            return mapped * 1000 / rate

        for i, u in enumerate(units):
            leading = _separator(stamps[-1]["text_plain"], u.parts[0][2]) if stamps and i == 0 else ""
            stamp = _stamp(u, convert, speakers, leading=leading)
            if not stamp["text_plain"].strip() or (stamps and stamp["start_ms"] < stamps[-1]["start_ms"]):
                raise ValueError("empty or out-of-order mapped segment")
            stamp["index"] = len(stamps) + 1
            stamps.append(stamp)
        out_cursor = stop
    if not stamps or out_cursor != timeline["frames"] or source_cursor != source_frames or tts_index != len(tts_records):
        raise ValueError("incomplete splice coverage or extra TTS annotations")
    segments = [{"source_text": s["source_text"], "action": "DIRECT"} for s in stamps]
    annotation = {"segments": segments, "flush": False, "error": None}
    assistant = {"role": "assistant", "content": "".join(s["source_text"] for s in stamps)}
    messages = [assistant if m["role"] == "assistant" else dict(m) for m in original["messages"]]
    return {"audios": [timeline["audio"]], "messages": messages,
            "output": json.dumps(annotation, ensure_ascii=False, separators=(",", ":")),
            "timestamps": stamps, "tags": ["<|DIRECT|>"] * len(stamps)}


def build_record(timeline, original: dict, tts_records: list[dict]) -> dict:
    """Build one pre-recast row. TTS records must follow the timeline's TTS piece order."""
    try:
        return _build(timeline, original, tts_records)
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid splice annotation: {exc}") from exc
