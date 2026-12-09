"""Read the two JSONL inputs and sample only unused monolingual recordings."""
from collections import Counter
import hashlib
import json
import re

from .annotation_map import HEADER_TIME
from .plan import _name_key


# Same expression and counting unit as the supplied language distribution report.
LANGUAGE_TAG = re.compile(r"<([A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*)>")


def record_languages(row):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        raise ValueError("messages must be a list")
    found = set()
    for msg in row["messages"]:
        if not isinstance(msg, dict):
            raise ValueError("each message must be an object")
        if msg.get("role") == "assistant":
            if not isinstance(msg.get("content"), str):
                raise ValueError("assistant.content must be a string")
            found.update(code.lower() for code in LANGUAGE_TAG.findall(msg["content"]))
    return found


def annotation_input(row):
    """Prepare a freshly decoded source row for the single-transcript timing reader."""
    def lower_tags(text):
        return LANGUAGE_TAG.sub(lambda m: m[0].lower(), text)

    messages = row["messages"]
    answers = [m for m in messages if m.get("role") == "assistant"]
    parts = []
    for answer in answers:
        text = lower_tags(answer["content"])
        original = answer.get("content_original")
        if original is not None:
            original = lower_tags(original)
            if text != original and HEADER_TIME.sub("", text) != original:
                raise ValueError("content_original disagrees with the transcript")
            text = original
        parts.append(HEADER_TIME.sub("", text))
    if len(answers) == 1:
        answers[0]["content"] = parts[0]
        answers[0].pop("content_original", None)
    else:
        # All these answers must describe the same single recording and match
        # its single ordered set of timestamped segments. _read verifies both.
        system = [m for m in messages if m.get("role") == "system"]
        row["messages"] = [*system, {"role": "user", "content": "<audio>"},
                           {"role": "assistant", "content": "\n".join(parts)}]
    annotation = row["output"]
    if isinstance(annotation, str):
        annotation = json.loads(annotation, parse_constant=_invalid_constant)
        row["output"] = annotation
    for segment in annotation["segments"]:
        segment["source_text"] = lower_tags(segment["source_text"])
    for stamp in row["timestamps"]:
        for item in (stamp, *(stamp.get("spans") or [])):
            for field in ("source_text", "text"):
                if field in item:
                    item[field] = lower_tags(item[field])
            if isinstance(item.get("language"), str):
                item["language"] = item["language"].lower()
            if isinstance(item.get("languages"), list):
                item["languages"] = [lang.lower() for lang in item["languages"]]
    return row


def _invalid_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def _load_line(raw, number):
    text = raw.decode("utf-8-sig" if number == 1 else "utf-8")
    if text.isspace() or not text:
        return None
    row = json.loads(text, parse_constant=_invalid_constant)
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def audio_paths(row):
    """Paths to the actual audio(s), preserving their order in the source row."""
    if "audios" in row:
        paths = row["audios"]
        if not isinstance(paths, list) or not paths:
            raise ValueError("expected a nonempty audios list")
        return paths
    return [row["audio"]] if "audio" in row else []


def audio_names(row, paths):
    # A splice manifest can carry both its rendered WAV and original source.
    values = [*paths]
    for key in ("audio", "source_audio", "resolved_source_audio"):
        if key in row:
            values.append(row[key])
    if not values:
        raise ValueError("missing audio identity (audios, audio or source_audio)")
    names = set()
    for path in values:
        if not isinstance(path, str):
            raise ValueError("audio path must be a string")
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        if not name.strip() or name in (".", ".."):
            raise ValueError(f"empty audio filename: {path!r}")
        names.add(_name_key(name))
    return names


def single_audio(row, dataset):
    paths = audio_paths(row)
    if len(paths) != 1:
        raise ValueError("expected one original recording")
    return (dataset.parent / paths[0].replace("\\", "/")).resolve()


def exclusion_index(path):
    names = {}
    rows = 0
    if path is not None:
        with path.open("rb") as stream:
            for number, raw in enumerate(stream, 1):
                try:
                    row = _load_line(raw, number)
                    if row is not None:
                        names.update(dict.fromkeys(audio_names(row, audio_paths(row)), False))
                        rows += 1
                except (ValueError, TypeError) as exc:
                    # Continuing would allow the unidentifiable item back into the pool.
                    raise ValueError(f"无效排除清单 {path} 第 {number} 行：{exc}") from exc
    return names, rows


def scan(path, languages, limit, rng, excluded_jsonl=None):
    excluded, exclusion_rows = exclusion_index(excluded_jsonl)
    print(f"[exclude] records={exclusion_rows:,} unique_filenames={len(excluded):,}", flush=True)
    pools = {lang: [] for lang in sorted(languages)}
    counts = Counter(dict.fromkeys(("read", "blank", "excluded", "malformed", "valid_after_exclusion",
                                   "no_language", "multilingual", "monolingual",
                                   "missing_single_audio_or_timestamps"), 0))
    combinations = Counter()
    mono = Counter()
    eligible = Counter()
    invalid_examples = []
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            counts["read"] += 1
            if number % 100000 == 0:
                print(f"[scan] {number:,} excluded={counts['excluded']:,} monolingual={counts['monolingual']:,}",
                      flush=True)
            try:
                row = _load_line(raw, number)
                if row is None:
                    counts["blank"] += 1
                    continue
                paths = audio_paths(row)
                hits = [name for name in audio_names(row, paths) if name in excluded]
                if hits:
                    counts["excluded"] += 1
                    for name in hits:
                        excluded[name] = True
                    continue
                langs = record_languages(row)
            except (ValueError, TypeError) as exc:
                counts["malformed"] += 1
                if len(invalid_examples) < 20:
                    invalid_examples.append(dict(line=number, reason=str(exc)))
                continue
            counts["valid_after_exclusion"] += 1
            combinations[tuple(sorted(langs))] += 1
            if not langs:
                counts["no_language"] += 1
                continue
            if len(langs) != 1:
                counts["multilingual"] += 1
                continue
            lang, = langs
            counts["monolingual"] += 1
            mono[lang] += 1
            if lang not in pools:
                continue
            if len(paths) != 1 or not isinstance(row.get("timestamps"), list) or not row["timestamps"]:
                counts["missing_single_audio_or_timestamps"] += 1
                continue
            eligible[lang] += 1
            n = eligible[lang]
            index = n - 1 if n <= limit else rng.randrange(n)
            if index < limit:
                item = (stream.tell() - len(raw), number, hashlib.sha256(raw).hexdigest())
                if n <= limit:
                    pools[lang].append(item)
                else:
                    pools[lang][index] = item
    report = dict(excluded_jsonl=str(excluded_jsonl.resolve()) if excluded_jsonl is not None else None,
                  identity="NFC casefolded audio basename including extension",
                  exclusion_rows=exclusion_rows, exclusion_unique_names=len(excluded),
                  exclusion_names_found=sum(excluded.values()), excluded_rows=counts["excluded"],
                  monolingual_by_language=dict(mono), eligible_by_language=dict(eligible),
                  language_combinations=[dict(languages=list(k), count=v) for k, v in combinations.most_common()],
                  invalid_examples=invalid_examples)
    print(f"[filter] excluded={counts['excluded']:,} mono={counts['monolingual']:,} "
          f"mixed={counts['multilingual']:,} untagged={counts['no_language']:,} invalid={counts['malformed']:,}",
          flush=True)
    # Retain the original per-language candidate counters for existing consumers.
    counts.update(eligible)
    return pools, counts, report
