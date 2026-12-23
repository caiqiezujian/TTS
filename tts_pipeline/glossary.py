"""Compile the master XLSX into full spoken terms without dropping surrounding words."""
from __future__ import annotations

import hashlib
import re
import unicodedata

from .term_text import split_spoken


_SYMBOLS = str.maketrans("零一二三四五六七八九叉点加", "0123456789x.+")
_SPELLING = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z] ){1,}[A-Za-z](?![A-Za-z0-9])")
_ASCII = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _compact(text):
    """Keep offsets into the literal term even when ignoring spaces, slash, dash, etc."""
    chars, offsets = [], []
    for i, char in enumerate(text):
        for unit in unicodedata.normalize("NFKC", char).lower().translate(_SYMBOLS):
            if unit.isalnum() or unit in ".+×":
                chars.append(unit)
                offsets.append(i)
    return "".join(chars), offsets


def _anchor(reading):
    # Only used for locating a span. Model input always uses the workbook's reading.
    value = reading.replace(" and ", "").replace(" to ", "2").replace("两亿", "2亿")
    return _compact(value)[0]


def _expand(term, choices, explicit):
    """Align ordered fragments once, using either reading to locate the same span."""
    source, offsets = _compact(term)
    parts = [s.split("、") for s in choices]
    count = len(parts[0])
    if any(len(row) != count for row in parts):
        raise ValueError("candidate fragment counts differ")
    if isinstance(explicit, str):
        explicit = [explicit]
    if explicit is not None and (not isinstance(explicit, list) or len(explicit) != count):
        raise ValueError("fragment_sources must specify one source per fragment")
    spans, cursor = [], 0
    for n in range(count):
        if explicit is not None:
            # Keep case and punctuation here: the model X in Flexus is not its lowercase x.
            literal = explicit[n]
            if not isinstance(literal, str) or not literal.strip():
                raise ValueError("expected a non-empty literal source")
            start = term.find(literal, cursor)
            if start < 0:
                raise ValueError(f"source {literal!r} not found")
            cursor = start + len(literal)
            spans.append((start, cursor))
            continue
        keys = [_anchor(row[n]) for row in parts]
        if "+" in term:
            keys += [key.replace("plus", "+") for key in keys]
        for key in keys:
            left = source.find(key, cursor)
            if key and left >= 0:
                if count == 1 and source.find(key, left + 1) >= 0:
                    raise ValueError("ambiguous fragment; specify text.fragment_sources or text.overrides")
                cursor = left + len(key)
                spans.append((offsets[left], offsets[cursor - 1] + 1))
                break
        else:
            raise ValueError(f"cannot locate {parts[0][n]!r}; specify text.fragment_sources or text.overrides")
    outputs = []
    for row in parts:
        result, last = "", 0
        for n, ((start, end), fragment) in enumerate(zip(spans, row)):
            between = term[last:start]
            if n and between.strip() in {"&", "/", "、", ""}:
                between = "、"
            result += between + fragment
            last = end
        outputs.append(result + term[last:])
    return outputs


class Glossary:
    def __init__(self, settings):
        from openpyxl import load_workbook

        self.options = {}
        self.choice = settings.get("pronunciation_choice", "first")
        self.style = settings.get("spelling_style", "spaced")
        if self.choice not in ("first", "second", "seeded") or self.style not in ("spaced", "separated"):
            raise ValueError("Invalid pronunciation_choice or spelling_style")
        source_map = settings.get("fragment_sources", {})
        overrides = settings.get("overrides", {})
        book = load_workbook(settings["workbook"], read_only=True, data_only=True)
        try:
            sheet = book[settings.get("sheet", "完整词库")]
            rows = iter(sheet.values)
            header = next(rows)
            columns = [header.index(name) for name in ("原词", "读法片段 1", "读法片段 2")]
            for number, row in enumerate(rows, 2):
                term, one, two = [str(row[i]).strip() if i < len(row) and row[i] is not None else ""
                                  for i in columns]
                if not term:
                    continue
                if term in self.options:
                    raise ValueError(f"Duplicate workbook term at row {number}: {term}")
                choices = [s for s in (one, two) if s]
                try:
                    self.options[term] = ([overrides[term]] if term in overrides else
                                          _expand(term, choices, source_map.get(term)) if choices else [])
                except ValueError as error:
                    raise ValueError(f"{sheet.title} row {number} ({term}): {error}") from error
        finally:
            book.close()
        # A trie avoids trying thousands of regex alternatives at every character.
        self.trie = {}
        for term, options in self.options.items():
            if not options:
                continue
            if not all(isinstance(s, str) and s.strip() for s in options):
                raise ValueError(f"Invalid full reading for {term}")
            node = self.trie
            for char in term:
                node = node.setdefault(char, {})
            node[None] = term
        self.stats = {"terms": len(self.options), "with_readings": sum(map(bool, self.options.values())),
                      "target_matches": 0, "target_unchanged": 0, "target_not_found": 0}

    def _reading(self, term, row_key):
        options = self.options[term]
        if not options:
            return term
        index = int(self.choice == "second")
        if self.choice == "seeded":
            index = hashlib.sha256(f"{row_key}\0{term}".encode()).digest()[0]
        value = options[index % len(options)]
        if self.style == "separated":
            value = _SPELLING.sub(lambda match: match[0].replace(" ", "、"), value)
        return value

    def split(self, text, target, limit, row_key):
        if target not in self.options:
            raise ValueError(f"term absent from master sheet: {target!r}")
        pieces, protected = [], []
        seen = False
        starts = set()
        start = text.find(target)
        while start != -1:
            end = start + len(target)
            if ((start == 0 or target[0] not in _ASCII or text[start-1] not in _ASCII)
                    and (end == len(text) or target[-1] not in _ASCII or text[end] not in _ASCII)):
                starts.add(start)
            start = text.find(target, start + 1)
        i = length = 0
        while i < len(text):
            if i and text[i] in _ASCII and text[i-1] in _ASCII:
                pieces.append(text[i])
                i += 1
                length += 1
                continue
            node, j, best = self.trie, i, None
            while j < len(text) and j not in starts and text[j] in node:
                node = node[text[j]]
                j += 1
                if None in node and (j == len(text) or text[j-1] not in _ASCII or text[j] not in _ASCII):
                    best = node[None]
            # Also protect a target with a blank reading from internal substitutions.
            if i in starts:
                best = target
            if not best:
                pieces.append(text[i])
                length += 1
                i += 1
                continue
            seen |= best == target
            value = self._reading(best, row_key)
            if len(value) > limit:
                raise ValueError(f"Reading exceeds max_chars_zh: {best}")
            pieces.append(value)
            protected.append((length, length + len(value)))
            length += len(value)
            i += len(best)
        key = ("target_not_found" if not seen else
               "target_matches" if self.options[target] else "target_unchanged")
        self.stats[key] += 1
        return split_spoken("".join(pieces), protected, limit)
