"""Command line: `chunkbench run` and `chunkbench chunks`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bench import Config, QAError, evaluate, grid, load_corpus, load_questions, recommend
from .chunkers import STRATEGIES, chunk
from .report import dumps, to_dict, to_markdown


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _run(a: argparse.Namespace) -> int:
    corpus = load_corpus(a.corpus)
    questions = load_questions(a.qa, corpus)
    strategies = [s.strip() for s in a.strategies.split(",") if s.strip()]
    for s in strategies:
        if s not in STRATEGIES:
            raise ValueError(f"unknown strategy {s!r}")
    configs = grid(strategies, _ints(a.sizes), _floats(a.overlaps))
    baseline_cfg = Config.parse(a.baseline) if a.baseline else None
    if baseline_cfg and baseline_cfg not in configs:
        configs.append(baseline_cfg)
    results = [evaluate(corpus, questions, c, k=a.k, threshold=a.threshold) for c in configs]
    best = recommend(results, a.k, a.tolerance, a.max_context)
    baseline = next((r for r in results if r.config == baseline_cfg), None)
    md = to_markdown(results, best, a.k, baseline, [q.id for q in questions])
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(dumps(to_dict(results, best, a.k, baseline, len(questions))), encoding="utf-8")
    print(md)
    if a.min_recall is not None and best.recall[a.k] < a.min_recall:
        print(f"FAIL: best recall@{a.k} {best.recall[a.k]:.0%} is below --min-recall {a.min_recall:.0%}", file=sys.stderr)
        return 1
    return 0


def _chunks(a: argparse.Namespace) -> int:
    path = Path(a.file)
    for c in chunk(a.strategy, path.name, path.read_text(encoding="utf-8"), a.size, a.overlap):
        print(f"--- chunk {c.index} ({c.size} words)")
        print(c.text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="chunkbench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="benchmark a grid of chunking settings")
    r.add_argument("corpus", help="folder of .md/.txt documents")
    r.add_argument("qa", help="JSONL with question, doc, evidence (and optional id)")
    r.add_argument("--strategies", default="fixed,sentence,heading")
    r.add_argument("--sizes", default="64,128,256", help="chunk sizes in words")
    r.add_argument("--overlaps", default="0,0.15", help="overlap as a fraction of size")
    r.add_argument("--k", type=int, default=5)
    r.add_argument("--threshold", type=float, default=0.8, help="evidence coverage needed for a hit")
    r.add_argument("--tolerance", type=float, default=0.02, help="recall@k slack when preferring a cheaper setting")
    r.add_argument("--max-context", type=float, help="context words per query you can afford at k (LLM budget)")
    r.add_argument("--baseline", help="your current setting, e.g. fixed:256:0, to compare against")
    r.add_argument("--min-recall", type=float, help="exit 1 if the best recall@k is below this (CI gate)")
    r.add_argument("--md", help="write the Markdown report here")
    r.add_argument("--json", help="write the JSON report here")
    r.set_defaults(fn=_run)

    c = sub.add_parser("chunks", help="print how one document is chunked")
    c.add_argument("file")
    c.add_argument("--strategy", default="heading", choices=sorted(STRATEGIES))
    c.add_argument("--size", type=int, default=128)
    c.add_argument("--overlap", type=int, default=0)
    c.set_defaults(fn=_chunks)

    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (QAError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
