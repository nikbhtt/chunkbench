"""Run a chunking grid against a Q&A set and score retrieval of the evidence."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .bm25 import BM25
from .chunkers import Chunk, chunk
from .text import terms

DOC_SUFFIXES = (".md", ".markdown", ".txt")


class QAError(ValueError):
    """The Q&A file is malformed or points at evidence that is not in the corpus."""


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    doc: str
    evidence: str


@dataclass(frozen=True)
class Config:
    strategy: str
    size: int
    overlap: int

    @property
    def label(self) -> str:
        return f"{self.strategy}:{self.size}:{self.overlap}"

    @classmethod
    def parse(cls, s: str) -> "Config":
        try:
            strategy, size, overlap = s.split(":")
            return cls(strategy, int(size), int(overlap))
        except ValueError:
            raise ValueError(f"config must look like strategy:size:overlap, got {s!r}") from None


@dataclass
class Result:
    config: Config
    chunks: int
    mean_chunk_words: float
    recall: dict[int, float]
    mrr: float
    split_rate: float
    context_words: float
    recall_ci: tuple[float, float]
    hits: list[int] = field(repr=False, default_factory=list)  # 1/0 per question at k
    ranks: list[int | None] = field(repr=False, default_factory=list)


def load_corpus(path: str | Path) -> dict[str, str]:
    root = Path(path)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in DOC_SUFFIXES)
    if not files:
        raise QAError(f"no .md or .txt documents under {root}")
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in files}


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def load_questions(path: str | Path, corpus: dict[str, str]) -> list[Question]:
    out: list[Question] = []
    seen: set[str] = set()
    norm_docs = {d: _norm(t) for d, t in corpus.items()}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise QAError(f"line {n}: not valid JSON ({e.msg})") from None
        missing = [k for k in ("question", "doc", "evidence") if not str(row.get(k, "")).strip()]
        if missing:
            raise QAError(f"line {n}: missing {', '.join(missing)}")
        qid = str(row.get("id") or f"q{n}")
        if qid in seen:
            raise QAError(f"line {n}: duplicate id {qid!r}")
        seen.add(qid)
        if row["doc"] not in corpus:
            raise QAError(f"line {n}: doc {row['doc']!r} is not in the corpus")
        if _norm(row["evidence"]) not in norm_docs[row["doc"]]:
            raise QAError(f"line {n}: evidence for {qid!r} is not found verbatim in {row['doc']}")
        out.append(Question(qid, row["question"], row["doc"], row["evidence"]))
    if not out:
        raise QAError("the Q&A file has no questions")
    return out


def coverage(evidence: str, chunk_text: str) -> float:
    """Share of the evidence's terms (with repeats) that the chunk contains."""
    ev = terms(evidence)
    if not ev:
        return 0.0
    have = set(terms(chunk_text))
    return sum(1 for t in ev if t in have) / len(ev)


def is_hit(q: Question, c: Chunk, threshold: float) -> bool:
    return c.doc == q.doc and coverage(q.evidence, c.text) >= threshold


def _bootstrap(values: list[int], reps: int, seed: int) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return (means[int(0.025 * reps)], means[min(reps - 1, int(0.975 * reps))])


def paired_delta_ci(a: list[int], b: list[int], reps: int = 1000, seed: int = 7) -> tuple[float, float, float]:
    """Mean of a-b with a 95% paired bootstrap interval."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal, non-empty hit lists")
    d = [x - y for x, y in zip(a, b)]
    lo, hi = _bootstrap(d, reps, seed)  # type: ignore[arg-type]
    return (sum(d) / len(d), lo, hi)


def evaluate(
    corpus: dict[str, str],
    questions: list[Question],
    config: Config,
    ks: tuple[int, ...] = (1, 3, 5),
    k: int = 5,
    threshold: float = 0.8,
    reps: int = 1000,
    seed: int = 7,
) -> Result:
    chunks: list[Chunk] = []
    for doc, text in corpus.items():
        chunks.extend(chunk(config.strategy, doc, text, config.size, config.overlap))
    index = BM25([c.text for c in chunks])
    depth = max(max(ks), k, 10)
    ranks: list[int | None] = []
    ctx: list[int] = []
    split = 0
    for q in questions:
        if not any(is_hit(q, c, threshold) for c in chunks if c.doc == q.doc):
            split += 1
        top = index.top(q.question, depth)
        rank = next((r for r, i in enumerate(top, 1) if is_hit(q, chunks[i], threshold)), None)
        ranks.append(rank)
        ctx.append(sum(chunks[i].size for i in top[:k]))
    n = len(questions)
    hits = [1 if r is not None and r <= k else 0 for r in ranks]
    return Result(
        config=config,
        chunks=len(chunks),
        mean_chunk_words=sum(c.size for c in chunks) / len(chunks) if chunks else 0.0,
        recall={kk: sum(1 for r in ranks if r is not None and r <= kk) / n for kk in sorted(set(ks) | {k})},
        mrr=sum(1 / r for r in ranks if r is not None and r <= 10) / n,
        split_rate=split / n,
        context_words=sum(ctx) / n,
        recall_ci=_bootstrap(hits, reps, seed),
        hits=hits,
        ranks=ranks,
    )


def grid(strategies: list[str], sizes: list[int], overlaps: list[float]) -> list[Config]:
    """Overlaps are fractions of the size (0.15 = 15%)."""
    out = []
    for s in strategies:
        for size in sizes:
            for ov in overlaps:
                if not 0 <= ov < 1:
                    raise ValueError("overlap fractions must be in [0, 1)")
                out.append(Config(s, size, int(round(size * ov))))
    return out


def recommend(results: list[Result], k: int, tolerance: float = 0.02, max_context: float | None = None) -> Result:
    """Pick the setting to use.

    The LLM reads all k retrieved chunks, so recall@k is what matters most and the
    order inside the top k matters little. Among settings within `tolerance` of the
    best recall@k, take the one that sends the fewest context words; MRR breaks ties.
    With `max_context`, settings that send more words than that per query are left out.
    """
    if not results:
        raise ValueError("no results")
    pool = results
    if max_context is not None:
        pool = [r for r in results if r.context_words <= max_context]
        if not pool:
            raise ValueError(f"no configuration fits within --max-context {max_context:g} words")
    best_recall = max(r.recall[k] for r in pool)
    pool = [r for r in pool if r.recall[k] >= best_recall - tolerance]
    return min(pool, key=lambda r: (round(r.context_words), -r.recall[k], -r.mrr, r.config.size, r.config.overlap, r.config.label))
