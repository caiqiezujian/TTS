"""Literal speech hints and punctuation-aware chunking for Chinese term JSONL."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import re


_IDENTIFIER = r"[A-Za-z0-9_]"
_WORD = re.compile(r"[A-Za-z0-9_]+(?:[.+’'_-][A-Za-z0-9_]+|(?<=\d)[,:]\d+)*[%％]?")
_CLOSING = """”’"')）】]》」』"""
_BREAK = re.compile(
    r"(?:(?P<sentence>[。！？!?；;…\n.]+)|(?P<clause>[，,、：:]+))"
    rf"[{re.escape(_CLOSING)}]*[ \t]*|(?P<space>\s+)"
)


@lru_cache(maxsize=8)
def _pattern(keys):
    alternatives = []
    for key in sorted(keys, key=len, reverse=True):
        # Python's Unicode \b would reject "从PC导出" at both edges.
        left = rf"(?<!{_IDENTIFIER})" if re.match(_IDENTIFIER, key[0]) else ""
        right = rf"(?!{_IDENTIFIER})" if re.match(_IDENTIFIER, key[-1]) else ""
        if key[0].isdigit():
            left += r"(?<!\d[.,])"
        if key[-1].isdigit():
            right += r"(?![.,]\d)"
        alternatives.append(left + re.escape(key) + right)
    return re.compile("|".join(alternatives))


class TermReadings:
    """Validate and prepare all candidates once for the whole input file."""

    def __init__(self, rules=None, *, context=None, choice="seeded"):
        rules = {} if rules is None else rules
        context = {} if context is None else context
        if not isinstance(rules, dict):
            raise ValueError("text.pronunciations must be a mapping")
        if not isinstance(context, dict):
            raise ValueError("text.pronunciation_context must be a mapping")
        if choice not in ("first", "seeded"):
            raise ValueError("text.pronunciation_choice must be first or seeded")
        self.choice = choice
        self.options = {}
        for term, value in rules.items():
            values = value if isinstance(value, list) else [value]
            if (not isinstance(term, str) or not term.strip() or not values
                    or any(not isinstance(v, str) or not v.strip() for v in values)):
                raise ValueError(f"text.pronunciations[{term!r}] requires nonempty text or a list of readings")
            template = context.get(term, "{}")
            if not isinstance(template, str) or template.count("{}") not in (1, 2):
                raise ValueError(f"Invalid text.pronunciation_context[{term!r}]")
            prefix, *middle, suffix = template.split("{}")
            options = []
            for reading in values:
                if middle:
                    models, _, standard = reading.rpartition("、")
                    if not models.strip() or not standard.strip():
                        raise ValueError(f"text.pronunciation_context[{term!r}] expects two parts separated by 、")
                    reading = models + middle[0] + standard
                options.append(prefix + reading + suffix)
            self.options[term] = options
        self.pattern = _pattern(tuple(self.options)) if self.options else None

    def select(self, term, row_key):
        values = self.options[term]
        if len(values) == 1 or self.choice == "first":
            return values[0]
        digest = hashlib.sha256(f"{row_key}\0{term}".encode("utf-8")).digest()
        return values[int.from_bytes(digest[:8], "big") % len(values)]


def _spoken_form(text, rules, limit, row_key):
    if not isinstance(rules, TermReadings):
        rules = TermReadings(rules)
    if rules.pattern is None:
        return text, []
    parts, protected = [], []
    offset = length = 0
    for match in rules.pattern.finditer(text):
        spoken = rules.select(match[0], row_key)
        if len(spoken) > limit:
            raise ValueError(f"text.pronunciations[{match[0]!r}] exceeds text.max_chars_zh")
        parts.extend((text[offset:match.start()], spoken))
        length += match.start() - offset
        protected.append((length, length + len(spoken)))
        length += len(spoken)
        offset = match.end()
    parts.append(text[offset:])
    return "".join(parts), protected


def split_term_text(text: str, max_chars: int, pronunciations: TermReadings | dict | None = None,
                    *, row_key: str = "") -> list[str]:
    """Return spoken chunks, keeping each configured reading in a single request."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot segment empty 句子")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("text.max_chars_zh must be a positive integer")
    spoken, protected = _spoken_form(text, pronunciations, max_chars, row_key)
    return split_spoken(spoken, protected, max_chars)


def split_spoken(spoken, protected, max_chars):
    """Split rendered speech while keeping every protected interval intact."""
    if len(spoken) <= max_chars:
        return [spoken]

    # Score each potential cut once. Never cut inside a reading or a word
    # that fits in a single request. Longer unbroken identifiers can hard-wrap.
    scores = [0] * (len(spoken) + 1)
    for match in _BREAK.finditer(spoken):
        scores[match.end()] = {"sentence": 3, "clause": 2, "space": 1}[match.lastgroup]
        if match.lastgroup != "space":
            for index in range(match.start(), match.end()):
                scores[index] = -1  # Prefer the punctuation and quote on the left.
    protected.extend(m.span() for m in _WORD.finditer(spoken) if len(m[0]) <= max_chars)
    for start, end in protected:
        scores[start + 1:end] = [-2] * (end - start - 1)

    chunks = []
    start = 0
    while len(spoken) - start > max_chars:
        limit = start + max_chars
        # Ignore an isolated early space when most of the window is Chinese.
        def rank(end):
            score = scores[end]
            if score == 1 and end - start < max_chars // 3:
                score = 0
            return score, end

        cut = max(range(start + 1, limit + 1), key=rank)
        if scores[cut] == -2:
            raise ValueError("Overlapping protected readings exceed text.max_chars_zh")
        if spoken[start:cut].strip():
            chunks.append(spoken[start:cut])
        start = cut
    if spoken[start:].strip():
        chunks.append(spoken[start:])
    return chunks
