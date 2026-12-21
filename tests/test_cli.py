import json
from pathlib import Path

from chunkbench.cli import main

EX = Path(__file__).resolve().parent.parent / "examples"


def test_cli_run_on_examples(tmp_path, capsys):
    md, js = tmp_path / "r.md", tmp_path / "r.json"
    rc = main(["run", str(EX / "corpus"), str(EX / "qa.jsonl"), "--k", "3", "--baseline", "fixed:256:0",
               "--md", str(md), "--json", str(js)])
    assert rc == 0
    data = json.loads(js.read_text())
    assert data["questions"] == 35
    assert data["recommended"].startswith("heading:")
    assert data["vs_baseline"]["context_words_recommended"] < data["vs_baseline"]["context_words_baseline"]
    assert "Recommended:" in md.read_text()


def test_cli_gate_and_errors(tmp_path, capsys):
    assert main(["run", str(EX / "corpus"), str(EX / "qa.jsonl"), "--strategies", "fixed", "--sizes", "64",
                 "--overlaps", "0", "--k", "1", "--min-recall", "0.9"]) == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n")
    assert main(["run", str(EX / "corpus"), str(bad)]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_cli_chunks_preview(capsys):
    assert main(["chunks", str(EX / "corpus" / "billing.md"), "--strategy", "heading", "--size", "64"]) == 0
    assert "Billing > Annual plans > Refunds." in capsys.readouterr().out
