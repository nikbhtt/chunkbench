import json

import pytest

from chunkbench.bench import (
    Config, QAError, Result, coverage, evaluate, grid, load_questions, paired_delta_ci, recommend,
)
from chunkbench.bm25 import BM25

CORPUS = {
    "billing.md": "# Billing\n\n## Annual plans\n\n### Refunds\n\nYou can ask for a prorated refund within the first 60 days.\n\n"
    "## Monthly plans\n\n### Refunds\n\nWe do not refund partial months.\n",
    "api.md": "# API\n\n## Rate limits\n\nEach API key may make 600 requests per minute.\n\n"
    "## Pagination\n\nA cursor expires after 24 hours.\n",
}


def _qa(tmp_path, rows):
    p = tmp_path / "qa.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_bm25_ranks_matching_chunk_first():
    idx = BM25(["refunds for annual plans", "api rate limits per minute", "pagination cursor"])
    assert idx.top("how many requests per minute does the API allow", 2)[0] == 1
    assert idx.top("zebra", 3) == []


def test_coverage_counts_evidence_terms():
    assert coverage("cursor expires after 24 hours", "A cursor expires after 24 hours.") == 1.0
    assert coverage("cursor expires after 24 hours", "The cursor is opaque.") == pytest.approx(0.2)  # 1 of 5 terms: cursor


def test_load_questions_rejects_evidence_not_in_doc(tmp_path):
    p = _qa(tmp_path, [{"question": "q?", "doc": "api.md", "evidence": "A cursor expires after 48 hours."}])
    with pytest.raises(QAError, match="not found verbatim"):
        load_questions(p, CORPUS)
    p = _qa(tmp_path, [{"question": "q?", "doc": "nope.md", "evidence": "x"}])
    with pytest.raises(QAError, match="not in the corpus"):
        load_questions(p, CORPUS)
    p = _qa(tmp_path, [{"id": "a", "question": "q", "doc": "api.md", "evidence": "A cursor"}] * 2)
    with pytest.raises(QAError, match="duplicate id"):
        load_questions(p, CORPUS)


def test_evaluate_recall_mrr_and_split(tmp_path):
    qs = load_questions(
        _qa(tmp_path, [
            {"id": "annual", "question": "refund on an annual plan", "doc": "billing.md",
             "evidence": "You can ask for a prorated refund within the first 60 days."},
            {"id": "cursor", "question": "how long is a pagination cursor valid", "doc": "api.md",
             "evidence": "A cursor expires after 24 hours."},
        ]),
        CORPUS,
    )
    good = evaluate(CORPUS, qs, Config("heading", 64, 0), ks=(1, 3), k=3, reps=200)
    assert good.recall[1] == 1.0 and good.mrr == 1.0 and good.split_rate == 0.0
    tiny = evaluate(CORPUS, qs, Config("fixed", 3, 0), ks=(1, 3), k=3, reps=200)
    assert tiny.split_rate > 0  # 3-word windows cannot hold either evidence sentence
    assert tiny.recall[3] < good.recall[3]


def _res(label, recall, mrr, ctx):
    s, size, ov = label.split(":")
    return Result(Config(s, int(size), int(ov)), 1, 1.0, {5: recall}, mrr, 0.0, ctx, (0, 1))


def test_recommend_prefers_cheaper_context_within_tolerance():
    rs = [_res("fixed:256:0", 0.90, 0.80, 700), _res("heading:128:0", 0.89, 0.70, 200), _res("fixed:32:0", 0.60, 0.5, 90)]
    assert recommend(rs, 5).config.label == "heading:128:0"
    assert recommend(rs, 5, tolerance=0.0).config.label == "fixed:256:0"
    assert recommend(rs, 5, max_context=100).config.label == "fixed:32:0"
    with pytest.raises(ValueError, match="max-context"):
        recommend(rs, 5, max_context=10)


def test_grid_and_config_parse():
    cfgs = grid(["fixed", "heading"], [100], [0, 0.15])
    assert [c.label for c in cfgs] == ["fixed:100:0", "fixed:100:15", "heading:100:0", "heading:100:15"]
    assert Config.parse("sentence:128:19") == Config("sentence", 128, 19)
    with pytest.raises(ValueError):
        Config.parse("sentence-128")


def test_paired_delta_ci():
    d, lo, hi = paired_delta_ci([1] * 20, [0] * 10 + [1] * 10, reps=500)
    assert d == 0.5 and 0 < lo <= d <= hi
    d, lo, hi = paired_delta_ci([1, 0, 1, 0], [1, 0, 1, 0])
    assert (d, lo, hi) == (0, 0, 0)
