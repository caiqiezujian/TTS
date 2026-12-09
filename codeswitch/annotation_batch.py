"""Join the splice timeline to the original and TTS Fourth annotations."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import io
import json
import os
from pathlib import Path
import tempfile

import soundfile as sf

from .annotation_map import build_record
from .plan import _name_key, _source_key, canonical_language


def _audio_path(record):
    audios = record.get("audios")
    if not isinstance(audios, list) or len(audios) != 1 or not isinstance(audios[0], str) or not audios[0]:
        raise ValueError("expected exactly one audio path in audios")
    return audios[0]


def _tts_key(path, language=None):
    clip = Path(path.replace("\\", "/"))
    lang = canonical_language(clip.parent.name)
    if language is not None and canonical_language(language) != lang:
        raise ValueError(f"TTS source language {language!r} disagrees with WAV directory: {path}")
    if not lang or clip.suffix.lower() != ".wav":
        raise ValueError(f"expected TTS path ending in source_language/filename.wav: {path}")
    return lang, _name_key(clip.name)


def _tts_keys(timeline):
    return [_tts_key(p["input_audio"], p.get("source_language", timeline.get("source_language")))
            for p in timeline["pieces"] if p["kind"] == "tts"]


def _source_line(timeline):
    number = timeline["original_jsonl_line"]
    if type(number) is not int or number < 1:
        raise ValueError(f"invalid original_jsonl_line: {number!r}")
    return number


def _json_lines(handle):
    offset = 0
    for number, line in enumerate(handle, 1):
        start = offset
        offset += len(line)
        if line.strip():
            try:
                yield number, start, json.loads(line), None
            except ValueError as exc:
                yield number, start, None, str(exc)


def _array_records(handle):
    """Incrementally decode a top-level array, keeping only the current record and read-ahead."""
    decoder = json.JSONDecoder()
    buf = ""

    def token():
        nonlocal buf
        buf = buf.lstrip()
        while not buf:
            chunk = handle.read(65536)
            if not chunk:
                return ""
            buf = chunk.lstrip()
        return buf[0]

    def consume(expected):
        nonlocal buf
        if token() != expected:
            raise ValueError(f"invalid TTS JSON array, expected {expected!r}")
        buf = buf[1:]

    consume("[")
    number = 0
    if token() != "]":
        while True:
            number += 1
            token()
            while True:
                try:
                    record, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError as exc:
                    # Only a string can be incomplete more than a short JSON literal
                    # away from the buffer end. Do not read the rest of a large file
                    # into memory after a syntax error in an earlier record.
                    if exc.pos + 10 < len(buf) and not exc.msg.startswith("Unterminated string"):
                        raise ValueError(f"invalid TTS JSON array at record {number}: {exc}") from exc
                    # Grow geometrically for an individual record larger than a block.
                    chunk = handle.read(max(65536, len(buf)))
                    if not chunk:
                        raise ValueError(f"invalid TTS JSON array at record {number}: {exc}") from exc
                    buf += chunk
            buf = buf[end:]
            yield number, None, record, None
            if token() == "]":
                break
            consume(",")
    consume("]")
    if token():
        raise ValueError("unexpected text following TTS JSON array")


def _is_array(handle):
    chunk = handle.read(4096).removeprefix(b"\xef\xbb\xbf")
    while chunk and not chunk.strip():
        chunk = handle.read(4096)
    handle.seek(0)
    return chunk.lstrip().startswith(b"[")


def _json_line(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_issue(handle, row):
    handle.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8", "backslashreplace"))


def _tts_index(path, wanted, stack, problems):
    source = stack.enter_context(path.open("rb"))
    array = _is_array(source)
    if array:
        records = _array_records(stack.enter_context(io.TextIOWrapper(source, encoding="utf-8-sig")))
        data = stack.enter_context(tempfile.TemporaryFile(dir=Path(problems.name).parent))
    else:
        records, data = _json_lines(source), source

    offsets = {}
    for number, offset, row, error in records:
        try:
            if error:
                raise ValueError(error)
            if not isinstance(row, dict):
                raise ValueError("expected a TTS record object")
            key = _tts_key(_audio_path(row))
            if key not in wanted:
                continue
            if key in offsets:
                # Mark all copies unusable, including the first one.
                offsets[key] = None
            else:
                if array:
                    payload = _json_line(row)
                    offset = data.tell()
                    data.write(payload)
                offsets[key] = offset
        except ValueError as exc:
            _write_issue(problems, {"file": str(path), "record" if array else "line": number, "reason": str(exc)})
    return data, offsets


def _original_offsets(handle, wanted):
    offsets = {}
    if wanted:
        offset, last = 0, max(wanted)
        for number, line in enumerate(handle, 1):
            if number in wanted:
                offsets[number] = offset
            if number == last:
                break
            offset += len(line)
    return offsets


def _validate_source(timeline, original, original_jsonl):
    audio = _audio_path(original)
    # The renderer records absolute input paths even when the translations JSONL used
    # relative paths from another directory. Use the recorded original JSONL base too
    # when an existing manifest and annotation file have since been relocated.
    bases = [original_jsonl.parent]
    if timeline.get("original_jsonl"):
        bases.append(Path(timeline["original_jsonl"].replace("\\", "/")).parent)
    expected = {_source_key(audio, base) for base in bases}
    source = timeline["source_audio"]
    source_path = Path(source.replace("\\", "/"))
    if os.path.normcase(source_path.name) != os.path.normcase(Path(audio.replace("\\", "/")).name):
        raise ValueError(f"original_jsonl_line {timeline['original_jsonl_line']} belongs to "
                         f"{audio!r}, expected source {source!r}")
    paths = {p["input_audio"] for p in timeline["pieces"] if p["kind"] == "original"}
    if "resolved_source_audio" in timeline:
        paths.add(timeline["resolved_source_audio"])
    if not paths or source_path.is_absolute():
        paths.add(source)
    for path in paths:
        actual = {_source_key(path, base) for base in bases}
        if actual.isdisjoint(expected) and not any(Path(a).exists() and Path(b).exists() and os.path.samefile(a, b)
                                                  for a in actual for b in expected):
            raise ValueError(f"original_jsonl_line {timeline['original_jsonl_line']} belongs to "
                             f"{audio!r}, expected source {path!r}")


def _check_wav(timeline, base):
    wav = (base / timeline["audio"].replace("\\", "/")).resolve()
    info = sf.info(str(wav))
    if (info.samplerate, info.frames) != (timeline["sample_rate"], timeline["frames"]):
        raise ValueError(f"{wav}: WAV has {info.frames} frames at {info.samplerate} Hz, manifest claims "
                         f"{timeline['frames']} frames at {timeline['sample_rate']} Hz")
    cursor = 0
    for p in timeline["pieces"]:
        left, right = p["output_start_frame"], p["output_end_frame"]
        if type(left) is not int or type(right) is not int or left != cursor or right <= left:
            raise ValueError(f"invalid {p['kind']} interval [{left}, {right}) at output frame {cursor}")
        cursor = right
    if cursor != info.frames:
        raise ValueError(f"timeline ends at frame {cursor}, WAV has {info.frames} frames")
    timeline["audio"] = str(wav)


@contextmanager
def _staged(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.close()
            os.replace(tmp, path)
        finally:
            handle.close()
            tmp.unlink(missing_ok=True)


def _aliases(left, right):
    return left.resolve() == right.resolve() or (right.exists() and left.exists() and left.samefile(right))


def _protect_audio(timeline, base, destinations, existing):
    paths = [timeline.get("audio"), timeline.get("source_audio"), timeline.get("resolved_source_audio")]
    pieces = timeline.get("pieces")
    if isinstance(pieces, list):
        paths.extend(p.get("input_audio") for p in pieces if isinstance(p, dict))
    for raw in paths:
        if isinstance(raw, str) and raw and "\0" not in raw:
            wav = base / raw.replace("\\", "/")
            if Path(os.path.abspath(wav)) in destinations:
                raise ValueError(f"annotation outputs would overwrite audio: {wav}")
            if existing:
                try:
                    stat = wav.stat()
                except (OSError, ValueError):
                    continue
                if (stat.st_dev, stat.st_ino) in existing:
                    raise ValueError(f"annotation outputs would overwrite audio: {wav}")


def annotate_manifest(manifest: Path, original_jsonl: Path, tts_annotations: Path,
                      output: Path, issues: Path) -> tuple[int, int]:
    """Write Fourth records in manifest order. Counts refer to accepted/rejected manifest rows."""
    manifest, original_jsonl, tts_annotations, output, issues = (
        Path(os.path.abspath(path)) for path in (manifest, original_jsonl, tts_annotations, output, issues))
    destinations = {Path(os.path.abspath(path)) for path in (output, issues)}
    if _aliases(output, issues) or any(_aliases(src, dst) for dst in destinations
                                      for src in (manifest, original_jsonl, tts_annotations)):
        raise ValueError("annotation output and issue paths must be distinct from each other and inputs")

    existing = {(s.st_dev, s.st_ino) for s in (dst.stat() for dst in destinations if dst.exists())}
    row_errors = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)
    record_errors = row_errors + (OSError, RuntimeError)
    wanted_lines, wanted_clips = set(), set()
    accepted = rejected = 0
    with manifest.open("rb") as timelines, original_jsonl.open("rb") as originals:
        for _, _, timeline, error in _json_lines(timelines):
            if error or not isinstance(timeline, dict):
                continue
            _protect_audio(timeline, manifest.parent, destinations, existing)
            try:
                wanted_lines.add(_source_line(timeline))
                wanted_clips.update(_tts_keys(timeline))
            except row_errors:
                continue  # Report this row once, in manifest order on the second pass.
        line_offsets = _original_offsets(originals, wanted_lines)
        timelines.seek(0)
        with _staged(output) as result, _staged(issues) as problems, ExitStack() as stack:
            tts, clip_offsets = _tts_index(tts_annotations, wanted_clips, stack, problems)
            for number, _, timeline, error in _json_lines(timelines):
                try:
                    if error or not isinstance(timeline, dict):
                        raise ValueError(error or "expected a manifest record object")
                    line = _source_line(timeline)
                    if line not in line_offsets:
                        raise ValueError(f"{original_jsonl} has no line {line}")
                    originals.seek(line_offsets[line])
                    original = json.loads(originals.readline())
                    _validate_source(timeline, original, original_jsonl)
                    records = []
                    for key in _tts_keys(timeline):
                        if key not in clip_offsets or clip_offsets[key] is None:
                            reason = "missing" if key not in clip_offsets else "duplicate"
                            raise ValueError(f"{reason} TTS annotation for {key[0]}/{key[1]} in {tts_annotations}")
                        tts.seek(clip_offsets[key])
                        records.append(json.loads(tts.readline()))
                    _check_wav(timeline, manifest.parent)
                    payload = _json_line(build_record(timeline, original, records))
                except record_errors as exc:
                    issue = {"manifest_line": number, "reason": str(exc)}
                    if isinstance(timeline, dict):
                        issue.update((k, timeline[k]) for k in ("audio", "source_audio", "original_jsonl_line")
                                     if type(timeline.get(k)) in (str, int))
                    _write_issue(problems, issue)
                    rejected += 1
                    continue
                result.write(payload)
                accepted += 1
    return accepted, rejected
