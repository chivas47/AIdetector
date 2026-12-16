import json
from pathlib import Path

import pytest

from aidetect.baseline import analyze_baseline, normalize, predict_proba
from aidetect.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_normalize_strips_hc3_formatting_artifacts():
    assert normalize("word , other .Next  line\nend") == "word, other. Next line end"
    assert normalize("stocks.Small-cap") == "stocks. Small-cap"


def test_probability_is_bounded_and_ranks_samples():
    ai = predict_proba((EXAMPLES / "sample_ai_like.txt").read_text(encoding="utf-8"))
    human = predict_proba((EXAMPLES / "sample_human_like.txt").read_text(encoding="utf-8"))
    assert 0.0 <= human < ai <= 1.0


def test_short_text_is_insufficient():
    result = analyze_baseline("Too short to judge.")
    assert result.verdict == "insufficient_text"
    assert result.caveats


def test_cli_baseline_json(tmp_path, capsys):
    sample = tmp_path / "s.txt"
    sample.write_text((EXAMPLES / "sample_ai_like.txt").read_text(encoding="utf-8"), encoding="utf-8")
    assert main([str(sample), "--model", "baseline", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["model"] == "hc3_baseline"
    assert 0 <= data["score"] <= 100


def test_formatting_alone_does_not_change_score():
    text = (EXAMPLES / "sample_human_like.txt").read_text(encoding="utf-8")
    spaced = text.replace(",", " ,").replace(". ", " .\n")
    assert predict_proba(text) == pytest.approx(predict_proba(spaced), abs=1e-9)
