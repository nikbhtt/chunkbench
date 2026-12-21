# chunkbench

Pick the chunking setting for a RAG system from evidence instead of guesswork.

Most RAG projects choose "512 tokens with 10% overlap" because a tutorial did. That choice decides whether the passage that answers a question can be retrieved at all, and how many tokens every query sends to the LLM. chunkbench runs a grid of chunking strategies, sizes and overlaps over **your own documents** and a small set of questions with known evidence, and tells you which setting finds the evidence most often for the fewest context words.

Pure Python, no dependencies, runs in seconds on a laptop.

## What it measures

For each setting (strategy, size, overlap) it chunks the corpus, builds a BM25 index and asks every question:

| Metric | Meaning |
|---|---|
| Recall@k | Share of questions where a chunk from the right document that holds the evidence is in the top k |
| MRR | Mean reciprocal rank of the first such chunk (top 10) |
| Evidence split | Share of questions whose evidence no single chunk holds. No retriever can return it whole, so this is a pure chunking defect |
| Context words @k | Words the top k chunks send to the LLM per query: your token bill |
| 95% CI | Bootstrap interval for recall@k, so a 20-question set does not look more certain than it is |

A chunk "holds the evidence" when it contains at least 80% of the evidence's terms (`--threshold`).

**Recommendation rule.** The LLM reads all k chunks, so recall@k matters most and the order inside the top k matters little. Among settings within 2 points of the best recall@k (`--tolerance`), chunkbench picks the one that sends the fewest context words, with MRR as the tie-break. `--max-context` leaves out settings over your budget. With `--baseline` it compares the pick with your current setting using a paired bootstrap, so you know whether a change is a real gain or noise.

## Strategies

- `fixed`: a sliding window of N words, with overlap. Cuts sentences and ignores structure.
- `sentence`: whole sentences packed up to N words; overlap repeats whole trailing sentences.
- `heading`: one chunk per markdown section, long sections packed by sentence, and every chunk prefixed with its heading path (`Billing > Annual plans > Refunds.`), so a section that never says "annual" can still be found by an "annual plan" question.

## Install and run

```bash
pip install -e .
chunkbench run examples/corpus examples/qa.jsonl --k 3 --baseline fixed:256:0 --md report.md --json report.json
chunkbench chunks examples/corpus/billing.md --strategy heading --size 64   # see what the chunks look like
```

Options: `--strategies fixed,sentence,heading`, `--sizes 64,128,256` (words), `--overlaps 0,0.15` (fraction of size), `--k 5`, `--threshold 0.8`, `--tolerance 0.02`, `--max-context N`, `--baseline strategy:size:overlap`, `--min-recall 0.9` (exit 1 below it, for CI).

Exit codes: 0 done, 1 below `--min-recall`, 2 bad input (the message says which line).

## Question file

JSON Lines, one question per line. `evidence` must be copied verbatim from the document (whitespace and case are ignored); chunkbench refuses the file if it is not, so a typo cannot quietly turn into a "miss".

```json
{"id": "bill-annual-refund", "question": "Can I get my money back on an annual plan?", "doc": "billing.md", "evidence": "You can ask for a prorated refund within the first 60 days."}
```

25 to 50 questions written from real support tickets or search logs are enough to separate good settings from bad ones. Paraphrase the questions; copying words from the document makes every setting look good.

## Example result

`examples/` is a synthetic help centre for a fictional invoicing product: 7 markdown pages (about 1,500 words) and 35 questions. With `--k 3 --baseline fixed:256:0`:

| Config | Chunks | R@1 | R@3 | MRR | Evidence split | Context words @3 |
|---|---|---|---|---|---|---|
| `fixed:256:0` (baseline) | 7 | 97% | 100% | 0.99 | 0% | 602 |
| `sentence:128:0` | 14 | 97% | 100% | 0.99 | 0% | 331 |
| `heading:64:0` (recommended) | 44 | 89% | 100% | 0.93 | 0% | 106 |
| `fixed:128:0` | 14 | 91% | 94% | 0.94 | 3% | 331 |
| `fixed:64:0` | 27 | 63% | 80% | 0.73 | 11% | 183 |

The heading-aware setting keeps recall@3 at 100% while sending 82% fewer words per query than the 256-word baseline. Small fixed windows cut answers in half: at 64 words, 11% of the evidence sentences are split across chunks and recall@3 falls to 80%.

These pages are small, so here every heading section fits in 64 words and the heading sizes give the same chunks. On real documentation with long sections, the size matters, which is what the grid is for.

## Limits

- Retrieval is BM25. A dense or hybrid retriever will score differently, but the evidence-split rate is the same for any retriever, and the relative ranking of chunkers usually holds. Run it with your own retriever by swapping `chunkbench/bm25.py`.
- Sizes are counted in words, not model tokens (about 1.3 tokens per English word).
- The heading strategy does not merge very short sections, so on pages with many one-line sections it makes tiny chunks.
- Results are only as good as the question set: 35 questions give an interval about ±10 points wide.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

19 tests cover the tokeniser, the three chunkers (size, overlap, no cut sentences, heading paths), BM25 ranking, evidence coverage, question-file validation, recall, MRR and split rate, the recommendation rule, the bootstrap intervals and the CLI.

## License

MIT
