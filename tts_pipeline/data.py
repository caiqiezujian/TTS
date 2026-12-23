"""CPU-only preparation for reproducible, resumable batch speech generation.

Paths are resolved by the configuration loader before calling ``prepare_jobs``.
No model or CUDA is loaded. Incremental runs inspect previous audio headers. Reference recordings
are content-hashed once, so replacing a recording invalidates the run fingerprint.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter, deque
from pathlib import Path
from typing import Any


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_SENTENCE_END = re.compile(r'''[。！？!?；;](?:["'”’）)\]]*)\s*|\.(?=\s|$)\s*|\n+''')


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _language(value: Any, *, text: str = "", voice: bool = False) -> str:
    name = str(value or "auto").strip().lower()
    if name in {"zh", "zh-cn", "zh_cn", "chinese", "中文", "mandarin"}:
        return "Chinese"
    if name in {"en", "en-us", "en_us", "english", "英文", "英语"}:
        return "English"
    if name in {"auto", "common", "any", ""}:
        if voice:
            return "Common"
        return "Chinese" if _HAN.search(text) else "English"
    raise ValueError(f"Unsupported language {value!r}; use Chinese/zh, English/en, or auto")


def _nonempty_text(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: text must be a non-empty string")
    return value.strip().replace("\r\n", "\n").replace("\r", "\n")


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def split_text(text: str, max_chars: int) -> list[str]:
    """Split at sentence boundaries, then spaces, without losing any characters.

    ``max_chars`` is a hard character ceiling. An unusually long unbroken token
    is split only when no sentence/space boundary fits. Chunks retain their
    whitespace so ``''.join(chunks) == text``. Whitespace-only tails are attached
    to the preceding chunk; normal prepared texts have already been stripped.
    """
    _positive_int(max_chars, "max_chars")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot segment empty text")
    chunks: list[str] = []
    offset = 0
    while len(text) - offset > max_chars:
        window = text[offset:offset + max_chars]
        sentence_cuts = [match.end() for match in _SENTENCE_END.finditer(window)
                         if window[:match.end()].strip()]
        if sentence_cuts:
            cut = sentence_cuts[-1]
        else:
            space_cuts = [match.end() for match in re.finditer(r"\s+", window)
                          if window[:match.end()].strip()]
            cut = space_cuts[-1] if space_cuts else max_chars
        chunk = text[offset:offset + cut]
        if not chunk.strip():
            # Prepared input is stripped, but the helper also supports callers
            # with a long run of leading/inter-sentence whitespace.
            if chunks:
                chunks[-1] += chunk
            else:
                next_nonspace = re.search(r"\S", text[offset:])
                if next_nonspace is None:
                    break
                cut = next_nonspace.start() + 1
                chunk = text[offset:offset + cut]
                chunks.append(chunk)
        else:
            chunks.append(chunk)
        offset += cut
    tail = text[offset:]
    if tail.strip():
        chunks.append(tail)
    elif tail:
        chunks[-1] += tail
    return chunks


def _jsonl_rows(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield number, row


def _json_rows(path: Path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}:{error.lineno}: invalid JSON: {error.msg}") from error
    rows = [value] if isinstance(value, dict) else value
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON object or array of objects")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}:item-{number}: expected a JSON object")
        yield number, row


_INPUT_FORMATS = {".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
                  ".csv": "csv", ".txt": "txt"}


def _file_input_rows(path: Path, file_format: str, id_prefix: str = ""):
    if file_format == "auto":
        file_format = _INPUT_FORMATS.get(path.suffix.lower(), "")
    if file_format in {"json", "jsonl"}:
        read_rows = _json_rows if file_format == "json" else _jsonl_rows
        label = "item" if file_format == "json" else "line"
        for number, row in read_rows(path):
            yield f"{path}:{label}-{number}", {"id": f"{id_prefix}{label}-{number}", **row}
    elif file_format == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "text" not in reader.fieldnames:
                raise ValueError(f"{path}: CSV must contain a 'text' column")
            for number, row in enumerate(reader, 2):
                row = {key: value for key, value in row.items() if key is not None}
                if not row.get("id"):
                    row["id"] = f"{id_prefix}line-{number}"
                yield f"{path}:{number}", row
    elif file_format == "txt":
        with path.open("r", encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    yield f"{path}:{number}", {"id": f"{id_prefix}line-{number}", "text": line}
    else:
        raise ValueError(f"Unknown input format for {path}; set input.format to json, jsonl, csv, or txt")


def _input_rows(settings: dict):
    raw_path = settings.get("path")
    if not raw_path:
        raise ValueError("input.path is required")
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    file_format = str(settings.get("format", "auto")).lower()
    if path.is_dir():
        files = sorted(file for file in path.rglob("*") if file.is_file())
        json_files = [file for file in files if _INPUT_FORMATS.get(file.suffix.lower()) in {"json", "jsonl"}]
        if file_format in {"auto", "json", "jsonl"} and (json_files or file_format != "auto"):
            for file in json_files:
                actual_format = _INPUT_FORMATS[file.suffix.lower()]
                if file_format != "auto" and actual_format != file_format:
                    continue
                relative = file.relative_to(path).as_posix()
                yield from _file_input_rows(file, actual_format, id_prefix=f"{relative}:")
            return
        if file_format not in {"auto", "txt"}:
            raise ValueError("Directory input.format must be auto, json, jsonl, or txt")
        for file in files:
            if file.suffix.lower() != ".txt":
                continue
            relative = file.relative_to(path).as_posix()
            yield relative, {"id": relative, "text": file.read_text(encoding="utf-8-sig")}
        return
    yield from _file_input_rows(path, file_format)


def _source_audio(value: Any, location: str) -> tuple[str, str, str]:
    """Validate a source identifier without opening it, on either OS path style."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: audio must be a non-empty source audio path")
    audio = value.strip()
    normalized = audio.replace("\\", "/")
    parts = normalized.split("/")
    basename = parts[-1]
    stem = basename.rsplit(".", 1)[0] if "." in basename else basename
    invalid_chars = '<>:"/\\|?*'
    if (".." in parts or not stem or stem in {".", ".."}
            or stem.endswith((".", " ")) or basename.endswith((".", " "))
            or any(char in invalid_chars or ord(char) < 32 or ord(char) == 127 for char in basename)):
        raise ValueError(f"{location}: audio has an unsafe or invalid filename stem: {audio!r}")
    return audio, normalized, stem


def _term_rows(path):
    # Keep large JSONL inputs streaming, including files with a .json suffix.
    with path.open(encoding="utf-8-sig") as handle:
        first = next((line.strip() for line in handle if line.strip()), "")
    if first.startswith("[") or (first.startswith("{") and not first.endswith("}")):
        yield from _json_rows(path)
    else:
        yield from _jsonl_rows(path)


def _previous_terms(path):
    if not path.is_file():
        raise FileNotFoundError(f"input.previous_path does not exist: {path}")
    index = {}
    for number, row in _term_rows(path):
        text = _nonempty_text(row.get("句子"), f"{path}:{number}.句子")
        value = row.get("audio")
        if text not in index:
            index[text] = deque()
        if isinstance(value, str) and value.strip():
            index[text].append(value)
    return index


def _usable_wav(folder, value):
    import soundfile as sf

    try:
        path = (folder / Path(value.strip()).expanduser()).resolve(strict=True)
        if not path.is_file():
            return None
        stat = path.stat()
        with path.open("rb") as handle:
            # libsndfile may silently shorten a truncated PCM file to the
            # available frames. Also check the RIFF size from the original WAV.
            header = handle.read(8)
            if header[:4] == b"RIFF" and int.from_bytes(header[4:], "little") + 8 > stat.st_size:
                return None
            handle.seek(0)
            with sf.SoundFile(handle) as wav:
                if wav.format not in {"WAV", "WAVEX", "RF64"} or wav.frames < 1 or wav.samplerate < 1:
                    return None
                wav.seek(wav.frames - 1)
                if not wav.buffer_read(1, dtype="int16"):
                    return None
                return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                        "frames": wav.frames, "sample_rate": wav.samplerate}
    except (OSError, RuntimeError, ValueError):
        return None


def _reuse_decision(previous, folder, text, original, readings):
    if text not in previous:
        return {"action": "new"}
    term = original.get("术语")
    if readings.pattern:
        for field in (text, term):
            hit = readings.pattern.search(field) if isinstance(field, str) else None
            if hit:
                return {"action": "regenerate_pronunciation", "matched_term": hit[0]}
    candidates = previous[text]
    while candidates:
        candidate = candidates.popleft()
        source = candidate if isinstance(candidate, dict) else _usable_wav(folder, candidate)
        if source:
            # Rotate through multiple prior takes; extra repeats need no new inference.
            candidates.append(source)
            return {"action": "reuse", "reuse_audio": source}
    return {"action": "regenerate_missing_audio"}


def _expanded_input_rows(settings: dict):
    if settings.get("format") == "terms_jsonl":
        path = Path(settings.get("path") or "").expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"terms_jsonl requires one existing JSON or JSONL file at input.path: {path}")
        # All original fields are metadata, including any user-supplied id,
        # language, or voice_id. Physical line numbers also distinguish repeats.
        field = settings.get("text_field", "句子")
        wanted = set(settings.get("sample_terms", ()))
        for number, original in _term_rows(path):
            if settings.get("sample_terms"):
                label = original.get(settings.get("term_field", "term"))
                if label not in wanted:
                    continue
                wanted.remove(label)
            location = f"{path}:line-{number}"
            text = _nonempty_text(original.get(field), f"{location}.{field}")
            if original.get("audio") not in (None, "") and not settings.get("previous_path"):
                raise ValueError(f"{location}: audio already has a value; use the original input JSONL")
            yield location, {"id": f"term-{number}", "text": text, "language": "Chinese"}, {
                "input_line": number, "input_row": original, "output_filename": f"term_{number:08d}.wav",
            }
            if settings.get("sample_terms") and not wanted:
                break
        if wanted:
            raise ValueError(f"Trial terms missing from input: {sorted(wanted)}")
        return
    for location, row in _input_rows(settings):
        if "sentences" not in row and "translation_lang" not in row:
            yield location, row, {}
            continue
        value = row.get("translation_lang")
        try:
            language = _language(value, voice=True) if isinstance(value, str) and value.strip() else "Common"
        except ValueError as error:
            raise ValueError(f"{location}: translation_lang must explicitly select zh or en: {value!r}") from error
        if language == "Common":
            raise ValueError(f"{location}: translation_lang must explicitly select zh or en: {value!r}")
        language_code = {"Chinese": "zh", "English": "en"}[language]
        audio, normalized_audio, stem = _source_audio(row.get("audio"), location)
        sentences = row.get("sentences")
        if not isinstance(sentences, list) or not sentences:
            raise ValueError(f"{location}: sentences must be a non-empty array")
        for index, sentence in enumerate(sentences, 1):
            sentence_location = f"{location}:sentences[{index}]"
            if not isinstance(sentence, dict):
                raise ValueError(f"{sentence_location}: expected a sentence object")
            text = _nonempty_text(sentence.get("text_translated"), f"{sentence_location}.text_translated")
            source_id = json.dumps(["translation", normalized_audio, language_code, index],
                                   ensure_ascii=False, separators=(",", ":"))
            filename = f"{stem}_text{index}.wav"
            if len(filename.encode("utf-8")) > 255:
                raise ValueError(f"{sentence_location}: output filename exceeds 255 UTF-8 bytes")
            provenance = {"source_audio": audio, "sentence_index": index,
                          "translation_lang": language_code, "output_filename": filename}
            for source, destination in [("start_ms", "source_start_ms"), ("end_ms", "source_end_ms"),
                                        ("speaker", "source_speaker")]:
                if source in sentence:
                    provenance[destination] = sentence[source]
            yield sentence_location, {"id": source_id, "text": text, "language": language}, provenance


def _voice_language(relative: Path) -> str:
    for part in relative.parts[:-1]:
        if part.lower() in {"zh", "chinese", "en", "english", "common"}:
            return _language(part, voice=True)
    return "Common"


def load_voices(settings: dict) -> list[dict]:
    """Load a directory or JSONL manifest, validating each reference recording.

    Directory IDs are relative paths without extensions, e.g. ``zh/alice``.
    Manifest rows use ``id, audio, text?, language?, mode?``; relative ``audio``
    paths are relative to ``voices.root``, or the manifest parent when no root
    is set. A same-stem .txt is used when ``text`` is omitted. ``auto`` chooses
    ICL with a transcript and x-vector-only without one. ``icl`` is strict.
    """
    manifest_value = settings.get("manifest")
    root_value = settings.get("root")
    root = Path(root_value).expanduser().resolve() if root_value else None
    default_mode = str(settings.get("mode", "auto")).lower()
    if default_mode not in {"auto", "icl", "x_vector_only"}:
        raise ValueError("voices.mode must be auto, icl, or x_vector_only")
    raw: list[tuple[dict, Path, str]] = []
    if manifest_value:
        manifest = Path(manifest_value).expanduser().resolve()
        if not manifest.is_file():
            raise FileNotFoundError(f"Voice manifest does not exist: {manifest}")
        base = root or manifest.parent
        for number, row in _jsonl_rows(manifest):
            location = f"{manifest}:{number}"
            if not isinstance(row.get("audio"), str) or not row["audio"].strip():
                raise ValueError(f"{location}: 'audio' must name a reference recording")
            audio = Path(row["audio"]).expanduser()
            if not audio.is_absolute():
                audio = base / audio
            raw.append((row, audio.resolve(), location))
    else:
        if root is None:
            raise ValueError("Set voices.root or voices.manifest")
        if not root.is_dir():
            raise FileNotFoundError(f"Reference voice directory does not exist: {root}")
        for audio in sorted(root.rglob("*")):
            if audio.is_file() and audio.suffix.lower() in AUDIO_EXTENSIONS:
                relative = audio.relative_to(root)
                raw.append(({"id": relative.with_suffix("").as_posix(),
                             "language": _voice_language(relative)}, audio, str(audio)))
    if not raw:
        raise ValueError("Reference voice library is empty; add WAV, FLAC, MP3, or OGG recordings")
    voices: list[dict] = []
    seen: set[str] = set()
    for row, audio, location in raw:
        voice_id = row.get("id")
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise ValueError(f"{location}: voice id must be a non-empty string")
        voice_id = voice_id.strip()
        if voice_id in seen:
            raise ValueError(f"Duplicate voice id {voice_id!r}")
        seen.add(voice_id)
        if not audio.is_file():
            raise FileNotFoundError(f"Reference recording does not exist: {audio}")
        if audio.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported reference recording format: {audio}")
        if audio.stat().st_size == 0:
            raise ValueError(f"Reference recording is empty: {audio}")
        transcript = row.get("text")
        if transcript is None:
            sidecar = audio.with_suffix(".txt")
            transcript = sidecar.read_text(encoding="utf-8-sig") if sidecar.is_file() else ""
        if not isinstance(transcript, str):
            raise ValueError(f"{location}: reference 'text' must be a string")
        transcript = transcript.strip()
        mode = str(row.get("mode", default_mode)).lower()
        if mode == "auto":
            mode = "icl" if transcript else "x_vector_only"
        if mode not in {"icl", "x_vector_only"}:
            raise ValueError(f"{location}: mode must be auto, icl, or x_vector_only")
        if mode == "icl" and not transcript:
            raise ValueError(f"{location}: ICL cloning requires matching reference text (.txt or manifest text)")
        voices.append({"id": voice_id, "audio": str(audio), "text": transcript,
                       "mode": mode, "language": _language(row.get("language"), voice=True),
                       "audio_sha256": _file_hash(audio)})
    return sorted(voices, key=lambda item: item["id"])


def prepare_jobs(config: dict) -> dict:
    """Return records, voices, flat segment jobs, and a semantic fingerprint.

    Record IDs and job IDs are safe output filenames; ``source_id`` retains the
    user ID. Voice selection uses the original ID and run seed, so reordering
    explicit-ID input rows or changing GPU/batch counts cannot change voices.
    Translation records use source audio, target language, and sentence index
    as their stable identity, and expose a readable ``output_filename``.
    Terms JSONL uses the physical line number and preserves each original row
    separately from the pronunciations passed to the model.
    Explicit ``voice_id`` on plain text selects that voice across language pools.
    """
    input_settings = config.get("input", {})
    voice_settings = config.get("voices", {})
    text_settings = config.get("text", {})
    generation = config.get("generation", {})
    output_settings = config.get("output", {})
    naming = output_settings.get("naming", "auto")
    if naming not in {"auto", "hash", "source_sentence"}:
        raise ValueError("output.naming must be auto, hash, or source_sentence")
    terms = input_settings.get("format") == "terms_jsonl"
    previous = glossary = None
    rejected = []
    if input_settings.get("previous_path") and not terms:
        raise ValueError("input.previous_path requires input.format=terms_jsonl")
    if terms:
        from .term_text import TermReadings, split_term_text

        if text_settings.get("workbook"):
            from .glossary import Glossary
            if input_settings.get("previous_path"):
                raise ValueError("Workbook runs require a fresh input without previous_path")
            glossary = Glossary(text_settings)

        readings = TermReadings(text_settings.get("pronunciations"),
                                context=text_settings.get("pronunciation_context"),
                                choice=text_settings.get("pronunciation_choice", "seeded"))

        if naming == "source_sentence":
            raise ValueError("output.naming=source_sentence requires translated sentences with audio")
        language_hint = str(input_settings.get("language", "zh")).strip().lower()
        if language_hint != "auto" and _language(language_hint) != "Chinese":
            raise ValueError("terms_jsonl requires input.language: zh or auto")
        # Never replace the source JSONL with an export or internal metadata.
        source = Path(input_settings.get("path") or "").expanduser().resolve()
        output = Path(output_settings.get("dir") or ".").expanduser().resolve()
        reserved = {"with_audio.jsonl", "with_audio.json", "with_audio.partial.jsonl", "voice_report.json",
                    "manifest.jsonl", "manifest.jsonl.tmp", "plan.json", "voices.json",
                    "summary.json", "failures.json", "config.resolved.json", "state.sqlite3", ".run.lock"}
        reserved |= {f"{name}.tmp" for name in reserved}
        if source.parent == output and source.name.casefold() in reserved:
            raise ValueError("input.path collides with an output file; use a different output.dir")
        if input_settings.get("previous_path"):
            prior = Path(input_settings["previous_path"]).expanduser().resolve()
            if prior.parent == output and prior.name.casefold() in reserved:
                raise ValueError("input.previous_path collides with an output file; use a different output.dir")
            previous = _previous_terms(prior)
            last_report = time.monotonic()
            interval = config.get("runtime", {}).get("progress_seconds", 10)
            counts = dict.fromkeys(("reuse", "new", "regenerate_pronunciation", "regenerate_missing_audio"), 0)
    seed = generation.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("generation.seed must be an integer")
    limits = {"Chinese": _positive_int(text_settings.get("max_chars_zh", 180), "text.max_chars_zh"),
              "English": _positive_int(text_settings.get("max_chars_en", 600), "text.max_chars_en")}
    voices = None
    assignment = Counter()
    balanced = voice_settings.get("selection") == "balanced"
    limit = input_settings.get("limit")
    if limit is not None:
        _positive_int(limit, "input.limit")
    records: list[dict] = []
    jobs: list[dict] = []
    seen: set[str] = set()
    filenames: dict[str, str] = {}
    from itertools import islice
    for location, row, provenance in islice(_expanded_input_rows(input_settings), limit):
        text = _nonempty_text(row.get("text"), location)
        original_id = row.get("id")
        if isinstance(original_id, bool) or not isinstance(original_id, (str, int)):
            raise ValueError(f"{location}: id must be a string or integer")
        source_id = str(original_id).strip()
        if not source_id:
            raise ValueError(f"{location}: id must not be empty")
        if source_id in seen:
            detail = " (duplicate translated source sentence)" if provenance else ""
            raise ValueError(f"{location}: duplicate input id {source_id!r}{detail}")
        seen.add(source_id)
        record_id = "r_" + hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]
        if naming == "source_sentence" and not provenance:
            raise ValueError(f"{location}: output.naming=source_sentence requires translated sentences with audio")
        filename = provenance["output_filename"] if provenance and naming != "hash" else f"{record_id}.wav"
        filename_key = unicodedata.normalize("NFC", filename).casefold()
        if filename_key in filenames:
            raise ValueError(f"{location}: duplicate output filename {filename!r}; already used at "
                             f"{filenames[filename_key]}. Use unique source audio basenames or output.naming=hash")
        filenames[filename_key] = location
        if provenance:
            provenance["output_filename"] = filename
        language = _language(row.get("language") or input_settings.get("language", "auto"), text=text)
        if previous is not None:
            provenance.update(_reuse_decision(previous, prior.parent, text, provenance["input_row"], readings))
            counts[provenance["action"]] += 1
            if time.monotonic() - last_report >= interval:
                print(f"[prepare] checked={sum(counts.values())} reuse={counts['reuse']} "
                      f"to_generate={sum(counts.values()) - counts['reuse']}", file=sys.stderr, flush=True)
                last_report = time.monotonic()
            if "reuse_audio" in provenance:
                records.append({"id": record_id, "source_id": source_id, "text": text,
                                "language": language, "voice_id": None, "job_ids": [], **provenance})
                continue
        if voices is None:
            if voice_settings.get("extract"):
                from .references import select_references
                voices, rejected = select_references(voice_settings, output_settings["dir"])
            else:
                voices = load_voices(voice_settings)
            voice_by_id = {voice["id"]: voice for voice in voices}
            pools = {lang: [v for v in voices if not voice_settings.get("match_language", True)
                            or v["language"] in {lang, "Common"}] for lang in limits}
            if balanced:
                for candidates in pools.values():
                    candidates.sort(key=lambda v: _canonical_hash([seed, v["id"]]))
        selected = row.get("voice_id")
        if selected:
            if selected not in voice_by_id:
                raise ValueError(f"{location}: unknown voice_id {selected!r}")
        else:
            pool = pools[language]
            if not pool:
                raise ValueError(f"No reference voice available for {language}; add a matching or common voice")
            choice = (assignment[language] if balanced else int(_canonical_hash([seed, source_id]), 16)) % len(pool)
            selected = pool[choice]["id"]
            assignment[language] += 1
        if terms:
            try:
                if glossary:
                    field = input_settings.get("term_field", "term")
                    target = _nonempty_text(provenance["input_row"].get(field), field)
                    segments = glossary.split(text, target, limits[language], f"{seed}:{source_id}")
                else:
                    segments = split_term_text(text, limits[language], readings, row_key=f"{seed}:{source_id}")
            except ValueError as error:
                raise ValueError(f"{location}: {error}") from error
        else:
            segments = split_text(text, limits[language])
        if terms and output_settings.get("pause_ms"):
            pauses = []
            for n, segment in enumerate(segments[:-1]):
                last = segment.rstrip(' \t\n”’"）】》')[-1:]
                kind = ("sentence" if last in "。！？!?…." else "clause" if last in "，、：；,;:" else "other")
                low, high = output_settings["pause_ms"][kind]
                if not 0 <= low <= high <= 5000:
                    raise ValueError(f"Invalid output.pause_ms.{kind}")
                pauses.append(low + int(_canonical_hash([seed, source_id, n, kind]), 16) % (high-low+1))
            provenance["pause_ms"] = pauses
        record_jobs = []
        for index, segment in enumerate(segments):
            job_id = f"{record_id}_{index:06d}"
            record_jobs.append(job_id)
            jobs.append({"job_id": job_id, "record_id": record_id,
                         "segment_index": index, "text": segment,
                         "language": language, "voice_id": selected,
                         "seed": int(_canonical_hash([seed, job_id])[:8], 16) % (2 ** 31)})
        records.append({"id": record_id, "source_id": source_id, "text": text,
                        "language": language, "voice_id": selected, "job_ids": record_jobs, **provenance})
        if glossary and len(records) % 10000 == 0:
            print(f"[prepare] rows={len(records)} segments={len(jobs)}", file=sys.stderr, flush=True)
    if not records:
        raise ValueError("Input contains no text records")
    voices = voices or []
    semantic_output = {"gap_ms": output_settings.get("gap_ms", 120)}
    # The default flat-text layout preserves existing run fingerprints. For
    # translated records, auto and source_sentence are equivalent; plain text
    # auto and hash are equivalent. Include only changed naming semantics.
    if naming == "hash" and any("translation_lang" in record for record in records):
        semantic_output["naming"] = "hash"
    audio_subdir = output_settings.get("audio_subdir", "audio")
    if audio_subdir != "audio":
        semantic_output["audio_subdir"] = audio_subdir
    semantic_settings = {"format_version": 1, "model": config.get("model", {}),
                         "generation": {**generation, "seed": seed},
                         "text": limits, "voices": voice_settings,
                         "output": semantic_output,
                         "records": sorted(records, key=lambda item: item["id"]),
                         "voices_resolved": voices,
                         "jobs": sorted(jobs, key=lambda item: item["job_id"])}
    plan = {"records": records, "voices": voices, "jobs": jobs,
            "fingerprint": _canonical_hash(semantic_settings)}
    if previous is not None:
        plan["incremental"] = counts
    if glossary:
        plan["glossary"] = glossary.stats
    if voice_settings.get("extract"):
        usage = Counter(rec["voice_id"] for rec in records)
        totals = [usage[v["id"]] for v in voices]
        plan["voice_report"] = {"usable": len(voices), "assigned": sum(n > 0 for n in totals),
                                "skipped": len(rejected), "min_rows": min(totals), "max_rows": max(totals)}
        plan["rejected"] = rejected
    return plan
