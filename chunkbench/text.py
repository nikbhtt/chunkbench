"""Tokenising and sentence splitting shared by the chunkers and BM25."""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[.'][A-Za-z0-9]+)*")
_SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREV = {"e.g.", "i.e.", "etc.", "vs.", "mr.", "ms.", "dr.", "no.", "approx."}

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how
    i if in into is it its may me might my of on or our should so than that the their them
    then there these they this to too was we were what when where which who why will with
    would you your""".split()
)


def words(text: str) -> list[str]:
    """Whitespace-free word tokens, original case. Used to measure chunk size."""
    return _WORD_RE.findall(text)


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def terms(text: str) -> list[str]:
    """Lower-cased, stop-word-free, lightly stemmed terms for retrieval and evidence matching."""
    return [_stem(w) for w in (t.lower() for t in words(text)) if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split a paragraph into sentences without breaking on common abbreviations."""
    text = " ".join(text.split())
    if not text:
        return []
    parts = _SENT_END_RE.split(text)
    out: list[str] = []
    for p in parts:
        if out and out[-1].split()[-1].lower() in _ABBREV:
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out
