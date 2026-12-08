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


def _wav_index(language_dir):
    """Read only finished WAV files directly inside this source-language directory."""
    index = defaultdict(list)
    if language_dir.is_dir():
        for path in language_dir.iterdir():
            if path.suffix.casefold() == ".wav" and path.is_file():
                index[_name_key(path.name)].append(path)
    return index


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


def load_jobs(translations: Path, tts_dir: Path) -> tuple[list[dict], list[dict]]:
    """Match each sentence by source language and filename; keep its original index."""
    translations = Path(translations).resolve()
    tts_dir = Path(tts_dir).resolve()
    if not tts_dir.is_dir():
        raise NotADirectoryError(tts_dir)
    issues, jobs = [], []
    sources, owners = defaultdict(list), defaultdict(set)
    for number, row in _json_lines(translations, issues):
        raw = row.get("audio")
        if not isinstance(raw, str) or not raw.strip():
            issues.append({"line": number, "reason": "translation record lacks audio path"})
            continue
        raw = raw.strip()
        source = _source_key(raw, translations.parent)
        location = {"source_audio": raw, "line": number}
        edits = []
        sources[source].append((location, edits))
        target = canonical_language(row.get("translation_lang"))
        if not target or not isinstance(row.get("sentences"), list) or not row["sentences"]:
            issues.append({**location, "reason": "missing explicit translation language or sentence list"})
            continue
        stem = Path(raw.replace("\\", "/")).stem
        for i, sentence in enumerate(row["sentences"], 1):
            try:
                edit = _translated_edit(sentence, i, target)
            except ValueError as exc:
                issues.append({**location, "sentence_index": i, "reason": str(exc)})
                continue
            name = f"{stem}_text{i}.wav"
            key = edit["source_language"], _name_key(name)
            owners[key].add(source)
            edits.append((edit, name, key))

    indexes = {lang: _wav_index(tts_dir / lang) for lang in sorted({lang for lang, _ in owners})}
    for group in sources.values():
        location, pending = group[0]
        if len(group) > 1:
            issues.append({**location, "lines": [loc["line"] for loc, _ in group],
                           "reason": "duplicate translation records for source audio"})
            continue
        matched = []
        for edit, name, key in pending:
            lang, filename = key
            candidates = indexes[lang].get(filename, ())
            if len(candidates) == 1 and len(owners[key]) == 1:
                matched.append(dict(edit, tts_audio=str(candidates[0])))
            else:
                reason = ("no matching final TTS WAV" if not candidates else
                          "ambiguous TTS filename within source language")
                issues.append({**location, "sentence_index": edit["sentence_index"],
                               "expected_tts": str(tts_dir / lang / name), "reason": reason})
        if matched:
            languages = {e["source_language"] for e in matched}
            if len(languages) != 1:
                issues.append({**location, "reason": "matched sentences span multiple source languages"})
                continue
            jobs.append({"source_audio": location["source_audio"], "source_language": languages.pop(),
                         "edits": matched})
    return jobs, issues


def _choose_insertions(group, quota_unit, insertion_percent):
    if quota_unit == "rows":
        count = (len(group) * insertion_percent + 50) // 100
        return {job["source_audio"] for job in group[:count]}
    weights = [len(job["edits"]) for job in group]
    total = sum(weights)
    target = total * insertion_percent  # Target sentence count in hundredths.
    # Zero is feasible. Any sum greater than twice the target is farther away.
    limit = min(total, 2 * target // 100)
    mask = (1 << (limit + 1)) - 1
    reachable = 1
    previous = {}
    preferred = (target + 50) // 100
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
    count = min((0, *previous), key=lambda n: (abs(100 * n - target), -n))
    selected = set()
    while count:
        index = previous[count]
        selected.add(group[index]["source_audio"])
        count -= weights[index]
    return selected


def assign_modes(jobs, seed, quota_unit="tts", insertion_percent=50) -> dict[str, str]:
    """Choose the achievable insertion count nearest the target within each source language."""
    if type(insertion_percent) is not int or not 0 <= insertion_percent <= 100:
        raise ValueError("insertion_percent must be an integer between 0 and 100")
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
        for source in _choose_insertions(group, quota_unit, insertion_percent):
            modes[source] = "insertion"
    return modes
