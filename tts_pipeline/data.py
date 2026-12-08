"""CPU-only preparation for reproducible, resumable batch speech generation.

Paths are resolved by the configuration loader before calling ``prepare_jobs``.
No model, CUDA, NumPy, or audio decoder is imported here. Reference recordings
are content-hashed once, so replacing a recording invalidates the run fingerprint.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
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


def _input_rows(settings: dict):
    raw_path = settings.get("path")
    if not raw_path:
        raise ValueError("input.path is required")
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_dir():
        for file in sorted(path.rglob("*.txt")):
            relative = file.relative_to(path).as_posix()
            yield relative, {"id": relative, "text": file.read_text(encoding="utf-8-sig")}
        return
    file_format = str(settings.get("format", "auto")).lower()
    if file_format == "auto":
        file_format = {".jsonl": "jsonl", ".ndjson": "jsonl",
                       ".csv": "csv", ".txt": "txt"}.get(path.suffix.lower(), "")
    if file_format == "jsonl":
        for number, row in _jsonl_rows(path):
            yield f"{path}:{number}", {"id": f"line-{number}", **row}
    elif file_format == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "text" not in reader.fieldnames:
                raise ValueError(f"{path}: CSV must contain a 'text' column")
            for number, row in enumerate(reader, 2):
                row = {key: value for key, value in row.items() if key is not None}
                if not row.get("id"):
                    row["id"] = f"line-{number}"
                yield f"{path}:{number}", row
    elif file_format == "txt":
        with path.open("r", encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    yield f"{path}:{number}", {"id": f"line-{number}", "text": line}
    else:
        raise ValueError(f"Unknown input format for {path}; set input.format to jsonl, csv, or txt")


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
    Explicit ``voice_id`` selects that voice even across language pools.
    """
    input_settings = config.get("input", {})
    voice_settings = config.get("voices", {})
    text_settings = config.get("text", {})
    generation = config.get("generation", {})
    seed = generation.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("generation.seed must be an integer")
    limits = {"Chinese": _positive_int(text_settings.get("max_chars_zh", 180), "text.max_chars_zh"),
              "English": _positive_int(text_settings.get("max_chars_en", 600), "text.max_chars_en")}
    voices = load_voices(voice_settings)
    voice_by_id = {voice["id"]: voice for voice in voices}
    pools = {language: [v for v in voices if not voice_settings.get("match_language", True)
                       or v["language"] in {language, "Common"}]
             for language in limits}
    records: list[dict] = []
    jobs: list[dict] = []
    seen: set[str] = set()
    for location, row in _input_rows(input_settings):
        text = _nonempty_text(row.get("text"), location)
        original_id = row.get("id")
        if isinstance(original_id, bool) or not isinstance(original_id, (str, int)):
            raise ValueError(f"{location}: id must be a string or integer")
        source_id = str(original_id).strip()
        if not source_id:
            raise ValueError(f"{location}: id must not be empty")
        if source_id in seen:
            raise ValueError(f"{location}: duplicate input id {source_id!r}")
        seen.add(source_id)
        record_id = "r_" + hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]
        language = _language(row.get("language") or input_settings.get("language", "auto"), text=text)
        selected = row.get("voice_id")
        if selected:
            if selected not in voice_by_id:
                raise ValueError(f"{location}: unknown voice_id {selected!r}")
        else:
            pool = pools[language]
            if not pool:
                raise ValueError(f"No reference voice available for {language}; add a matching or common voice")
            choice = int(_canonical_hash([seed, source_id]), 16) % len(pool)
            selected = pool[choice]["id"]
        segments = split_text(text, limits[language])
        record_jobs = []
        for index, segment in enumerate(segments):
            job_id = f"{record_id}_{index:06d}"
            record_jobs.append(job_id)
            jobs.append({"job_id": job_id, "record_id": record_id,
                         "segment_index": index, "text": segment,
                         "language": language, "voice_id": selected,
                         "seed": int(_canonical_hash([seed, job_id])[:8], 16) % (2 ** 31)})
        records.append({"id": record_id, "source_id": source_id, "text": text,
                        "language": language, "voice_id": selected, "job_ids": record_jobs})
    if not records:
        raise ValueError("Input contains no text records")
    semantic_settings = {"format_version": 1, "model": config.get("model", {}),
                         "generation": {**generation, "seed": seed},
                         "text": limits, "voices": voice_settings,
                         "output": {"gap_ms": config.get("output", {}).get("gap_ms", 120)},
                         "records": sorted(records, key=lambda item: item["id"]),
                         "voices_resolved": voices,
                         "jobs": sorted(jobs, key=lambda item: item["job_id"])}
    return {"records": records, "voices": voices, "jobs": jobs,
            "fingerprint": _canonical_hash(semantic_settings)}
