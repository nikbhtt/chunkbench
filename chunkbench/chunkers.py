"""Three chunking strategies, all measured in word tokens.

* fixed    - a sliding window of N words with optional overlap (what most tutorials do)
* sentence - whole sentences packed up to N words, paragraphs kept together when they fit
* heading  - markdown sections; long sections are packed by sentence; every chunk is
             prefixed with its heading path so "Refunds" text keeps the word "Billing"
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .text import sentences, words

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    doc: str
    index: int
    text: str

    @property
    def size(self) -> int:
        return len(words(self.text))


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _strip_headings(text: str) -> str:
    return "\n".join(_HEADING_RE.sub(r"\2.", line) for line in text.splitlines())


def chunk_fixed(doc: str, text: str, size: int, overlap: int = 0) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    toks = _strip_headings(text).split()
    step = size - overlap
    out: list[Chunk] = []
    start = 0
    while start < len(toks):
        out.append(Chunk(doc, len(out), " ".join(toks[start : start + size])))
        if start + size >= len(toks):
            break
        start += step
    return out


def _pack(units: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack text units (sentences) into chunks of at most `size` words.

    A unit longer than `size` becomes its own chunk rather than being cut mid-sentence.
    With overlap > 0, trailing whole sentences of the previous chunk (up to `overlap`
    words) are repeated at the start of the next one.
    """
    out: list[list[str]] = []
    cur: list[str] = []
    cur_n = 0
    for u in units:
        n = len(words(u))
        if cur and cur_n + n > size:
            out.append(cur)
            carry: list[str] = []
            carry_n = 0
            for s in reversed(cur):
                sn = len(words(s))
                if carry_n + sn > overlap:
                    break
                carry.insert(0, s)
                carry_n += sn
            cur, cur_n = carry, carry_n
        cur.append(u)
        cur_n += n
    if cur:
        out.append(cur)
    return [" ".join(c) for c in out]


def chunk_sentence(doc: str, text: str, size: int, overlap: int = 0) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    units: list[str] = []
    for para in _paragraphs(_strip_headings(text)):
        units.extend(sentences(para))
    return [Chunk(doc, i, t) for i, t in enumerate(_pack(units, size, overlap))]


def _sections(text: str) -> list[tuple[list[str], str]]:
    """Return (heading path, body) pairs in document order."""
    path: list[str] = []
    out: list[tuple[list[str], str]] = []
    body: list[str] = []

    def flush() -> None:
        if "\n".join(body).strip():
            out.append((list(path), "\n".join(body)))
        body.clear()

    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            del path[level - 1 :]
            path.extend([""] * (level - 1 - len(path)))
            path.append(m.group(2))
        else:
            body.append(line)
    flush()
    return out


def chunk_heading(doc: str, text: str, size: int, overlap: int = 0) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    out: list[Chunk] = []
    for path, body in _sections(text):
        prefix = " > ".join(p for p in path if p)
        prefix = prefix + ". " if prefix else ""
        budget = max(size - len(words(prefix)), size // 2)
        units: list[str] = []
        for para in _paragraphs(body):
            units.extend(sentences(para))
        for piece in _pack(units, budget, overlap):
            out.append(Chunk(doc, len(out), prefix + piece))
    return out


STRATEGIES = {"fixed": chunk_fixed, "sentence": chunk_sentence, "heading": chunk_heading}


def chunk(strategy: str, doc: str, text: str, size: int, overlap: int = 0) -> list[Chunk]:
    try:
        fn = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}") from None
    return fn(doc, text, size, overlap)
