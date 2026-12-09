"""Plan cross-language overlays on safe boundaries of both recordings."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile

import soundfile as sf

from .annotation_map import _read
from .audio import _DTYPES
from .plan import canonical_language


@dataclass(frozen=True)
class Recording:
    ref: dict
    # Occupied intervals in milliseconds. Intersections are merged; touching
    # intervals stay separate because their shared endpoint is a legal cut.
    speech: list
    whitespace: tuple = ()

    def safe(self, cut):
        return not any(a < cut < b for a, b in self.whitespace)


@dataclass(frozen=True)
class Window:
    rec: Recording
    start_min: int
    start_max: int
    end_min: int
    end_max: int
    last: int

    def lengths(self):
        return self.end_min - self.start_max, self.end_max - self.start_min

    def place(self, duration, rng):
        return rng.randint(max(self.start_min, self.end_min - duration),
                           min(self.start_max, self.end_max - duration))


LANG_TAG = re.compile(r"<([a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*)>")


def language(row):
    answers = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    if len(answers) == 1:
        langs = {canonical_language(m) for m in LANG_TAG.findall(answers[0])}
        if len(langs) == 1:
            return langs.pop()
    return None


def scan(path, languages, limit, rng):
    """Reservoir sampling uses one pass and bounded memory even for millions of rows."""
    pools = {lang: [] for lang in sorted(languages)}
    counts = Counter()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            counts["read"] += 1
            try:
                row = json.loads(raw)
                lang = language(row)
                if lang in pools and row.get("timestamps") and len(row["audios"]) == 1:
                    counts[lang] += 1
                    index = counts[lang] - 1 if counts[lang] <= limit else rng.randrange(counts[lang])
                    if index < limit:
                        item = (stream.tell() - len(raw), number)
                        if index == len(pools[lang]):
                            pools[lang].append(item)
                        else:
                            pools[lang][index] = item
            except (ValueError, TypeError, AttributeError, KeyError):
                counts["malformed"] += 1
            if number % 100000 == 0:
                print(f"[scan] {number:,}", flush=True)
    return pools, counts


def read_recording(stream, dataset, location, lang):
    offset, number = location
    stream.seek(offset)
    raw = stream.readline()
    row = json.loads(raw)
    audio = (dataset.parent / row["audios"][0]).resolve()
    info = sf.info(audio)
    if info.subtype not in _DTYPES or not info.frames:
        raise ValueError("expected a nonempty PCM or floating point recording")
    units = _read(row, info.samplerate, info.frames)
    speech = []
    leaves = sorted((leaf.start, leaf.end) for unit in units for leaf in unit.children or [unit]
                    if any(text.strip() for _, _, text in leaf.parts))
    for a, b in leaves:
        if speech and a < speech[-1][1]:
            speech[-1] = (speech[-1][0], max(b, speech[-1][1]))
        else:
            speech.append((a, b))
    if not speech:
        raise ValueError("no annotated speech")
    whitespace = tuple((leaf.start * 1000 / info.samplerate, leaf.end * 1000 / info.samplerate)
                       for unit in units for leaf in unit.children or [unit]
                       if not any(text.strip() for _, _, text in leaf.parts))
    ref = dict(audio=str(audio), language=lang, offset=offset, line=number,
               sha256=hashlib.sha256(raw).hexdigest(), frames=info.frames,
               sample_rate=info.samplerate, channels=info.channels, subtype=info.subtype)
    return Recording(ref, [(a * 1000 / info.samplerate, b * 1000 / info.samplerate) for a, b in speech],
                     whitespace)


def windows(rec, low, high, margin):
    intervals = rec.speech
    duration = rec.ref["frames"] * 1000 / rec.ref["sample_rate"]
    for i, (onset, _) in enumerate(intervals):
        left = max(intervals[i - 1][1] if i else 0, onset - margin)
        for j in range(i, len(intervals)):
            end = intervals[j][1]
            if end - onset > high:
                break
            right = min(intervals[j + 1][0] if j + 1 < len(intervals) else duration, end + margin)
            w = Window(rec, math.ceil(left), math.floor(onset), math.ceil(end), math.floor(right), j)
            if w.start_min <= w.start_max and w.end_min <= w.end_max:
                shortest, longest = w.lengths()
                if shortest <= high and longest >= low:
                    yield w


def length_in(speech, start, end):
    return sum(max(0, min(b, end) - max(a, start)) for a, b in speech)


def simultaneous(base, front, start, finish, shift):
    i = j = 0
    total = 0
    while i < len(base) and j < len(front):
        a, b = base[i]
        c, d = front[j]
        total += max(0, min(b, d + shift, finish) - max(a, c + shift, start))
        if b <= d + shift:
            i += 1
        else:
            j += 1
    return total


def plan(dataset, targets, seed, pool_size, limits, max_windows=24):
    rng = random.Random(seed)
    low, high = limits["duration_ms"]
    if not 0 < low <= high or pool_size <= 0 or max_windows <= 0:
        raise ValueError("invalid window or pool configuration")
    if any(a == b or n <= 0 for (a, b), n in targets.items()):
        raise ValueError("expected different languages and positive directional quotas")
    locations, counts = scan(dataset, {x for pair in targets for x in pair}, pool_size, rng)
    foregrounds = defaultdict(lambda: defaultdict(list))
    beds = defaultdict(list)
    issues = []
    bucket_size = 250
    with dataset.open("rb") as stream:
        for lang, rows in locations.items():
            known = set()
            for loc in sorted(rows):
                try:
                    rec = read_recording(stream, dataset, loc, lang)
                    if rec.ref["audio"] in known:
                        continue
                    known.add(rec.ref["audio"])
                    slots = list(windows(rec, low, high, limits["edge_padding_ms"]))
                    usable_beds = []
                    for w in slots:
                        if w.last + 1 == len(rec.speech):
                            continue
                        if rec.speech[w.last + 1][0] - w.end_max <= limits["max_resume_gap_ms"]:
                            usable_beds.append(w)
                    beds[lang].extend(rng.sample(usable_beds, min(max_windows, len(usable_beds))))
                    for w in rng.sample(slots, min(max_windows, len(slots))):
                        x, y = w.lengths()
                        for key in range(max(low, x) // bucket_size, min(high, y) // bucket_size + 1):
                            foregrounds[lang][key].append(w)
                except (ValueError, TypeError, IndexError, KeyError, AttributeError, OSError, RuntimeError) as exc:
                    issues.append(dict(line=loc[1], language=lang, reason=str(exc)))
            print(f"[pool] {lang}: sampled={len(rows)} base_windows={len(beds[lang])}", flush=True)

    matches, results = [], {}
    for (front_lang, base_lang), target in targets.items():
        seen = set()
        index = foregrounds[front_lang]
        for _ in range(max(1000, target * 100)):
            if len(seen) == target or not beds[base_lang] or not index:
                break
            bed = rng.choice(beds[base_lang])
            x, y = bed.lengths()
            keys = [k for k in range(max(low, x) // bucket_size, min(high, y) // bucket_size + 1) if k in index]
            if not keys:
                continue
            key = rng.choice(keys)
            fg = rng.choice(index[key])
            x2, y2 = fg.lengths()
            lo, hi = max(low, x, x2, key * bucket_size), min(high, y, y2, (key + 1) * bucket_size - 1)
            pair = (bed.rec.ref["audio"], fg.rec.ref["audio"])
            if lo > hi or pair in seen or pair[0] == pair[1]:
                continue
            duration = rng.randint(lo, hi)
            b = bed.place(duration, rng)
            f = fg.place(duration, rng)
            end = b + duration
            if not (bed.rec.safe(b) and bed.rec.safe(end) and fg.rec.safe(f) and fg.rec.safe(f + duration)):
                continue
            delay = bed.rec.speech[bed.last + 1][0] - end
            # Only speech AFTER the cut contributes to recovery.
            continuation = length_in(bed.rec.speech, end, end + limits["resume_window_ms"])
            shared = simultaneous(bed.rec.speech, fg.rec.speech, b, end, b - f)
            if (delay > limits["max_resume_gap_ms"] or continuation < limits["min_resume_speech_ms"]
                    or shared < duration * limits["min_simultaneous_fraction"]):
                continue
            seen.add(pair)
            def window_ref(rec, start):
                stop = start + duration
                covered = [[u, v] for u, v in rec.speech if start <= u and v <= stop]
                return dict(rec.ref, start_ms=start, end_ms=stop, speech_intervals_ms=covered)

            ref_b = window_ref(bed.rec, b)
            ref_f = window_ref(fg.rec, f)
            identity = f"{ref_b['sha256']}/{b}/{end}/{ref_f['sha256']}/{f}/{seed}"
            match_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
            matches.append(dict(id=match_id, foreground=ref_f, base=ref_b, duration_ms=duration,
                                simultaneous_speech_ms=round(shared, 3), resume_delay_ms=round(delay, 3),
                                resume_first_interval_ms=list(bed.rec.speech[bed.last + 1]),
                                resume_speech_ms=round(continuation, 3)))
        direction = f"{front_lang}_over_{base_lang}"
        results[direction] = dict(requested=target, selected=len(seen), missing=target - len(seen))
        print(f"[pair] {direction}: {len(seen)}/{target}", flush=True)
    return dict(version=1, source_jsonl=str(dataset.resolve()), seed=seed, limits=limits,
                counts=dict(counts), directions=results, source_issues=issues, matches=matches)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("w", encoding="utf-8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.write("\n")
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
