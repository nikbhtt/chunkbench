"""Markdown and JSON reports."""
from __future__ import annotations

import json

from .bench import Result, paired_delta_ci


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def to_dict(results: list[Result], best: Result, k: int, baseline: Result | None, n_questions: int) -> dict:
    def row(r: Result) -> dict:
        return {
            "config": r.config.label,
            "strategy": r.config.strategy,
            "size": r.config.size,
            "overlap": r.config.overlap,
            "chunks": r.chunks,
            "mean_chunk_words": round(r.mean_chunk_words, 1),
            "recall": {str(kk): round(v, 4) for kk, v in r.recall.items()},
            "recall_ci95": [round(r.recall_ci[0], 4), round(r.recall_ci[1], 4)],
            "mrr": round(r.mrr, 4),
            "evidence_split_rate": round(r.split_rate, 4),
            "context_words_at_k": round(r.context_words, 1),
            "missed": [i for i, h in enumerate(r.hits) if not h],
        }

    out = {"questions": n_questions, "k": k, "recommended": best.config.label, "results": [row(r) for r in results]}
    if baseline is not None and baseline is not best:
        d, lo, hi = paired_delta_ci(best.hits, baseline.hits)
        out["vs_baseline"] = {
            "baseline": baseline.config.label,
            "recall_delta": round(d, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "context_words_baseline": round(baseline.context_words, 1),
            "context_words_recommended": round(best.context_words, 1),
        }
    return out


def to_markdown(results: list[Result], best: Result, k: int, baseline: Result | None, question_ids: list[str]) -> str:
    ks = sorted(best.recall)
    lines = [
        "# Chunking benchmark",
        "",
        f"{len(question_ids)} questions, {len(results)} configurations, BM25 retrieval. "
        f"A hit means a retrieved chunk from the right document holds the question's evidence.",
        "",
        f"**Recommended: `{best.config.label}`** (strategy:size:overlap in words). "
        f"Recall@{k} {_pct(best.recall[k])} (95% CI {_pct(best.recall_ci[0])} to {_pct(best.recall_ci[1])}), "
        f"MRR {best.mrr:.2f}, {best.context_words:.0f} words of context per query at k={k}.",
        "",
    ]
    if baseline is not None and baseline is not best:
        d, lo, hi = paired_delta_ci(best.hits, baseline.hits)
        verdict = "a real improvement" if lo > 0 else ("worse" if hi < 0 else "not clearly different on this question set")
        saving = 1 - best.context_words / baseline.context_words if baseline.context_words else 0.0
        cost = f"{saving:.0%} fewer" if saving >= 0 else f"{-saving:.0%} more"
        lines += [
            f"Against your current setting `{baseline.config.label}`: recall@{k} {d:+.0%} "
            f"(95% paired CI {lo:+.0%} to {hi:+.0%}), {verdict}; {cost} context words per query.",
            "",
        ]
    head = ["Config", "Chunks", "Avg words"] + [f"R@{kk}" for kk in ks] + ["MRR", "Evidence split", f"Context words @{k}"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in sorted(results, key=lambda r: (-r.recall[k], -r.mrr, r.context_words)):
        mark = " **(rec.)**" if r is best else ""
        cells = [f"`{r.config.label}`{mark}", str(r.chunks), f"{r.mean_chunk_words:.0f}"]
        cells += [_pct(r.recall[kk]) for kk in ks]
        cells += [f"{r.mrr:.2f}", _pct(r.split_rate), f"{r.context_words:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    missed = [question_ids[i] for i, h in enumerate(best.hits) if not h]
    lines += ["", f"Missed at k={k} by the recommended setting: " + (", ".join(missed) if missed else "none") + "."]
    lines += [
        "",
        "Evidence split = share of questions whose evidence no single chunk holds, so no retriever "
        "could return it whole. High values mean the chunks are too small or cut in the wrong place.",
    ]
    return "\n".join(lines) + "\n"


def dumps(d: dict) -> str:
    return json.dumps(d, indent=2)
