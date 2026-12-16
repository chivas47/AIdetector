import json
from pathlib import Path

from aidetect.cli import main
from aidetect.features import extract
from aidetect.indicators import analyze_indicators, load_model, predict_proba

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MD = """## Key Benefits

Remote work offers **flexibility**, **autonomy**, and **balance**. Furthermore, it plays a crucial role — not only for employees, but also for employers.

- Efficient, accessible, and reliable.

Ultimately, this highlights the importance of a multifaceted approach. Overall, a balanced, human approach works.
"""


def _by_id(text):
    return {i.id: i for i in extract(text)}


def test_detects_listed_indicators_with_evidence():
    f = _by_id(MD)
    assert f["F001"].evidence == ["—"]                      # em dash, not bullet markers
    assert f["F013"].evidence[:3] == ["flexibility", "autonomy", "balance"]
    assert f["F014"].evidence == ["## Key Benefits"]
    assert "not only for employees, but also" in f["R-not_on"].evidence
    assert "Efficient, accessible, reliable" in f["F007"].evidence
    assert f["E-expl"].evidence == ["this highlights the importance of"]  # longest match only, no double count
    assert f["X003"].value == 1.0                                # every list uses the Oxford comma


def test_paragraph_indicators_need_three_paragraphs():
    assert "F004" not in _by_id("One short paragraph with enough words to count here.")
    assert "F004" in _by_id(MD + "\n\n" + MD)


def test_formatting_is_reported_but_not_scored():
    model = load_model()
    cats = {f["category"] for f in model["features"].values()}
    assert not cats & {"formatting", "paragraph"}
    result = analyze_indicators(MD * 3)
    assert any(i["category"] == "formatting" for i in result.observed_unscored)
    assert not result.categories["formatting"]["scored"]


def test_ranks_examples_and_cli_json(tmp_path, capsys):
    ai = predict_proba((EXAMPLES / "sample_ai_like.txt").read_text(encoding="utf-8"))
    human = predict_proba((EXAMPLES / "sample_human_like.txt").read_text(encoding="utf-8"))
    assert 0 <= human < ai <= 1
    sample = tmp_path / "s.txt"
    sample.write_text(MD * 3, encoding="utf-8")
    assert main([str(sample), "--model", "indicators", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["model"] == "indicators_v1" and data["top_indicators"]
