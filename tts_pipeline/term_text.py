"""Literal speech hints and punctuation-aware chunking for Chinese term JSONL."""
from __future__ import annotations

from functools import lru_cache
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


def _spoken_form(text, rules, limit):
    if rules is None:
        rules = {}
    if not isinstance(rules, dict) or any(
        not isinstance(item, str) or not item.strip() for pair in rules.items() for item in pair
    ):
        raise ValueError("text.pronunciations must map nonempty strings to nonempty strings")
    if not rules:
        return text, []
    parts, protected = [], []
    offset = length = 0
    for match in _pattern(tuple(rules)).finditer(text):
        spoken = rules[match[0]]
        if len(spoken) > limit:
            raise ValueError(f"text.pronunciations[{match[0]!r}] exceeds text.max_chars_zh")
        parts.extend((text[offset:match.start()], spoken))
        length += match.start() - offset
        protected.append((length, length + len(spoken)))
        length += len(spoken)
        offset = match.end()
    parts.append(text[offset:])
    return "".join(parts), protected


def split_term_text(text: str, max_chars: int, pronunciations: dict[str, str] | None = None) -> list[str]:
    """Return spoken chunks, keeping each configured reading in a single request."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot segment empty 句子")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("text.max_chars_zh must be a positive integer")
    spoken, protected = _spoken_form(text, pronunciations, max_chars)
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
