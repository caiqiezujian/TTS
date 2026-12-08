"""Match translated sentences to finished TTS files and assign recording-level modes."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import unicodedata


_LANGUAGES = {
    "chinese": "zh", "mandarin": "zh", "中文": "zh", "汉语": "zh", "zho": "zh", "chi": "zh",
    "english": "en", "英文": "en", "英语": "en", "eng": "en",
    "german": "de", "deutsch": "de", "deu": "de", "ger": "de",
    "french": "fr", "fra": "fr", "fre": "fr", "japanese": "ja", "jpn": "ja",
    "korean": "ko", "kor": "ko", "spanish": "es", "spa": "es", "russian": "ru", "rus": "ru",
    "portuguese": "pt", "por": "pt", "italian": "it", "ita": "it", "arabic": "ar", "ara": "ar",
}


def canonical_language(value):
    """Read an explicit language label or BCP-47 tag; unknown labels stay unknown."""
    if not isinstance(value, str):
        return None
    name = value.strip().casefold().replace("_", "-")
    if name in _LANGUAGES:
        return _LANGUAGES[name]
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]{1,8})*", name):
        return None
    primary = name.split("-", 1)[0]
    return None if primary in {"und", "mul", "zxx", "mis", "any"} else _LANGUAGES.get(primary, primary)


def _source_key(raw, base):
    return os.path.normcase(os.path.normpath(os.path.join(base, raw.replace("\\", "/"))))


def _name_key(name):
    return unicodedata.normalize("NFC", name).casefold()


def _json_lines(path, issues):
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                issues.append({"file": str(path), "line": line_number, "reason": str(exc)})
                continue
            yield line_number, row


def _wav_index(tts_dir):
    """Index WAVs under the closest run manifest, pruning internal segments."""
    if not tts_dir.is_dir():
        raise NotADirectoryError(tts_dir)
    if tts_dir.name.casefold() == "segments":
        raise ValueError(f"Expected the final TTS directory, got a segments directory: {tts_dir}")
    owned, loose = {}, defaultdict(list)
    parent_manifest = tts_dir.parent / "manifest.jsonl"
    scopes = {tts_dir.parent: parent_manifest if parent_manifest.is_file() else None}
    for directory, children, files in os.walk(tts_dir):
        directory = Path(directory)
        children[:] = sorted(name for name in children if name.casefold() != "segments")
        owner = directory / "manifest.jsonl" if "manifest.jsonl" in files else scopes[directory.parent]
        scopes[directory] = owner
        index = loose if owner is None else owned.setdefault(owner, defaultdict(list))
        for name in sorted(files):
            if name.lower().endswith(".wav"):
                index[_name_key(name)].append(directory / name)
    return owned, loose


def _manifest_file(manifest, row, index):
    """Use an in-scope manifest path, or its unique local copy after a run moved."""
    audio = row.get("audio")
    leaf = Path(audio.replace("\\", "/")).name if isinstance(audio, str) else ""
    name = row.get("output_filename", leaf)
    if not isinstance(name, str) or not name or (leaf and leaf != name):
        raise ValueError("TTS manifest has a missing or conflicting output filename")
    candidates = index.get(_name_key(name), ())
    if leaf:
        direct = manifest.parent / audio.replace("\\", "/")
        if direct in candidates:
            return direct
    if len(candidates) != 1:
        raise ValueError("TTS manifest WAV is missing or ambiguous within its run")
    return candidates[0]


def _read_manifests(owned, base, issues):
    records, claims = defaultdict(list), defaultdict(set)
    for manifest, index in owned.items():
        for number, row in _json_lines(manifest, issues):
            source, sentence = row.get("source_audio"), row.get("sentence_index")
            if not isinstance(source, str) or not source.strip() or type(sentence) is not int or sentence < 1:
                issues.append({"file": str(manifest), "line": number, "reason": "TTS row lacks sentence identity"})
                continue
            identity = _source_key(source.strip(), base), sentence
            try:
                if row.get("status", "success") != "success":
                    raise ValueError("TTS manifest did not report successful synthesis")
                path = _manifest_file(manifest, row, index)
                claims[path].add(identity)
                records[identity].append((row, path, None))
            except ValueError as exc:
                records[identity].append((row, None, str(exc)))
    return records, claims


def _translated_edit(sentence, number, target):
    if not isinstance(sentence, dict):
        raise ValueError("expected a sentence object")
    labels = sentence.get("languages")
    values = labels if isinstance(labels, list) else [labels]
    languages = {canonical_language(value) for value in values}
    if len(languages) != 1 or None in languages:
        raise ValueError("sentence lacks one explicit source language")
    source = languages.pop()
    if target == source:
        raise ValueError("source and translation languages are the same")
    text = sentence.get("text_translated")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing translated text")
    start, end = sentence.get("start_ms"), sentence.get("end_ms")
    if not all(type(t) in (int, float) and math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
        raise ValueError("invalid sentence start_ms/end_ms")
    edit = dict(sentence_index=number, source_language=source, translation_lang=target,
                text_translated=text.strip(), start_ms=start, end_ms=end)
    if sentence.get("speaker") is not None:
        edit["speaker"] = sentence["speaker"]
    if "text" in sentence:
        if not isinstance(sentence["text"], str):
            raise ValueError("invalid source text")
        edit["source_text"] = sentence["text"]
    return edit


def _match(edit, records, claims, loose, basename_owners):
    if records:
        if len(records) != 1:
            raise ValueError("duplicate TTS manifest records for this source sentence")
        row, path, error = records[0]
        if error:
            raise ValueError(error)
        if len(claims[path]) != 1:
            raise ValueError("TTS WAV is claimed by different source sentences")
        for key in ("translation_lang", "language"):
            if key in row and canonical_language(row[key]) != edit["translation_lang"]:
                raise ValueError(f"TTS manifest {key} disagrees with translation_lang")
        if "text" in row and (not isinstance(row["text"], str)
                              or row["text"].strip().splitlines() != edit["text_translated"].splitlines()):
            raise ValueError("TTS manifest text disagrees with translated text")
        for key, field in (("source_start_ms", "start_ms"), ("source_end_ms", "end_ms"),
                           ("source_speaker", "speaker")):
            if key in row and field in edit and row[key] != edit[field]:
                raise ValueError(f"TTS manifest {key} disagrees with translation record")
        if row.get("voice_id") is not None:
            edit["voice_id"] = row["voice_id"]
        return path
    if not loose:
        raise ValueError("no matching final TTS WAV")
    if len(loose) != 1 or len(basename_owners) != 1:
        raise ValueError("ambiguous TTS filename across WAVs or source recordings")
    return loose[0]


def load_jobs(translations: Path, tts_dir: Path) -> tuple[list[dict], list[dict]]:
    """Preserve raw audio keys and one-based positions, even when sentences are skipped."""
    translations = Path(translations).resolve()
    issues, jobs = [], []
    owned, loose = _wav_index(Path(tts_dir).resolve())
    records, claims = _read_manifests(owned, translations.parent, issues)
    sources, basename_owners = defaultdict(list), defaultdict(set)
    for number, row in _json_lines(translations, issues):
        raw = row.get("audio")
        if not isinstance(raw, str) or not raw.strip():
            issues.append({"line": number, "reason": "translation record lacks audio path"})
            continue
        raw = raw.strip()
        source = _source_key(raw, translations.parent)
        stem = Path(raw.replace("\\", "/")).stem
        sources[source].append((number, raw, stem, row))
        if isinstance(row.get("sentences"), list):
            for i in range(1, len(row["sentences"]) + 1):
                basename_owners[_name_key(f"{stem}_text{i}.wav")].add(source)

    for source, group in sources.items():
        line, raw, stem, row = group[0]
        location = {"source_audio": raw, "line": line}
        if len(group) > 1:
            issues.append({**location, "lines": [record[0] for record in group],
                           "reason": "duplicate translation records for source audio"})
            continue
        target = canonical_language(row.get("translation_lang"))
        if not target or not isinstance(row.get("sentences"), list) or not row["sentences"]:
            issues.append({**location, "reason": "missing explicit translation language or sentence list"})
            continue
        edits = []
        for i, sentence in enumerate(row["sentences"], 1):
            name = _name_key(f"{stem}_text{i}.wav")
            try:
                edit = _translated_edit(sentence, i, target)
                path = _match(edit, records.get((source, i)), claims, loose.get(name), basename_owners[name])
                edit["tts_audio"] = str(path)
                edits.append(edit)
            except ValueError as exc:
                issues.append({**location, "sentence_index": i, "reason": str(exc)})
        if edits:
            languages = {edit["source_language"] for edit in edits}
            if len(languages) != 1:
                issues.append({**location, "reason": "matched sentences span multiple source languages"})
                continue
            jobs.append({"source_audio": raw, "source_language": languages.pop(), "edits": edits})
    return jobs, issues


def _choose_insertions(group, quota_unit):
    if quota_unit == "rows":
        return {job["source_audio"] for job in group[:(len(group) + 4) // 8]}
    weights = [len(job["edits"]) for job in group]
    total = sum(weights)
    # Zero is feasible. Any sum greater than twice the target is farther away.
    limit = total // 4
    mask = (1 << (limit + 1)) - 1
    reachable = 1
    previous = {}
    preferred = (total + 4) // 8
    for index, weight in enumerate(weights):
        if reachable & (1 << preferred):
            break
        if weight > limit:
            continue
        new = ((reachable << weight) & mask) & ~reachable
        reachable |= new
        while new:
            bit = new & -new
            previous[bit.bit_length() - 1] = index
            new ^= bit
    # Use the larger count when two feasible integer sums are equally close.
    count = min((0, *previous), key=lambda n: (abs(8 * n - total), -n))
    selected = set()
    while count:
        index = previous[count]
        selected.add(group[index]["source_audio"])
        count -= weights[index]
    return selected


def assign_modes(jobs, seed, quota_unit="tts") -> dict[str, str]:
    """Choose the achievable insertion count nearest one eighth within each source language."""
    if quota_unit not in {"rows", "tts"}:
        raise ValueError("quota_unit must be 'rows' or 'tts'")
    groups, modes = defaultdict(list), {}
    for job in jobs:
        source = job["source_audio"]
        if source in modes:
            raise ValueError(f"duplicate source_audio in mode assignment: {source}")
        if not job["edits"]:
            raise ValueError(f"no eligible TTS edits for {source}")
        modes[source] = "replacement"
        groups[job["source_language"]].append(job)
    for language, group in groups.items():
        group.sort(key=lambda job: job["source_audio"])
        random.Random(f"{seed}/{language}").shuffle(group)
        for source in _choose_insertions(group, quota_unit):
            modes[source] = "insertion"
    return modes
