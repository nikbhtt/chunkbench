import pytest

from chunkbench.chunkers import chunk, chunk_fixed, chunk_heading, chunk_sentence
from chunkbench.text import sentences, terms, words

DOC = """# Billing

Intro sentence one. Intro sentence two.

## Annual plans

Annual plans are billed upfront.

### Refunds

You can ask for a prorated refund within the first 60 days. After 60 days the plan is not refundable.
"""


def test_terms_drop_stopwords_and_stem():
    assert terms("The invoices are being refunded") == ["invoic", "being", "refund"]
    assert words("e.g. v1.2 can't") == ["e.g", "v1.2", "can't"]


def test_sentences_keep_abbreviations_together():
    assert sentences("Use a key, e.g. Read only. Then retry.") == ["Use a key, e.g. Read only.", "Then retry."]


def test_fixed_chunks_respect_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(25))
    cs = chunk_fixed("d", text, size=10, overlap=3)
    assert [c.size for c in cs] == [10, 10, 10, 4]
    assert cs[1].text.split()[:3] == cs[0].text.split()[-3:]
    assert cs[-1].text.split()[-1] == "w24"


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_fixed("d", "a b c", size=5, overlap=5)


def test_sentence_chunks_never_cut_a_sentence():
    text = "One two three four. Five six seven eight. Nine ten eleven twelve."
    cs = chunk_sentence("d", text, size=9)
    assert [c.text for c in cs] == ["One two three four. Five six seven eight.", "Nine ten eleven twelve."]
    # a sentence longer than the size stays whole rather than being cut
    long = chunk_sentence("d", "a b c d e f g h.", size=3)
    assert [c.text for c in long] == ["a b c d e f g h."]


def test_sentence_overlap_repeats_whole_trailing_sentences():
    text = "A b. C d. E f. G h."
    cs = chunk_sentence("d", text, size=4, overlap=2)
    assert cs[0].text == "A b. C d."
    assert cs[1].text.startswith("C d.")


def test_heading_chunks_carry_heading_path():
    cs = chunk_heading("billing.md", DOC, size=64)
    refund = [c for c in cs if "prorated" in c.text][0]
    assert refund.text.startswith("Billing > Annual plans > Refunds. ")
    assert len(cs) == 3


def test_heading_splits_long_sections_by_sentence():
    body = " ".join(f"Sentence number {i} is here." for i in range(20))
    cs = chunk_heading("d", "# Guide\n\n" + body, size=20)
    assert len(cs) > 1
    assert all(c.text.startswith("Guide. ") for c in cs)
    assert all(c.text.endswith(".") for c in cs)


def test_unknown_strategy():
    with pytest.raises(ValueError, match="unknown strategy"):
        chunk("semantic", "d", "text", 10)
