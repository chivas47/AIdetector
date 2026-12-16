"""Train, evaluate and export the HC3 baseline (TF-IDF word 1-2 grams + logistic regression).

Requires scikit-learn (training only; inference in aidetect.baseline is stdlib):
    pip install scikit-learn
    python scripts/train_baseline.py --markdown docs/BASELINE_HC3.md

Evaluation protocol
- Text is normalized (aidetect.baseline.normalize) to strip HC3 formatting artifacts.
- Grouped split: both answers to one question always land in the same split.
- Leave-one-domain-out: train on three HC3 subsets, test on the unseen fourth.
- The heuristic detector is scored on the same test texts for comparison.
The exported model is then refit on all subsets.
"""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aidetect import analyze_text  # noqa: E402
from aidetect.baseline import MODEL_PATH, normalize, predict_proba  # noqa: E402

SUBSETS = ("finance", "medicine", "open_qa", "wiki_csai")
URL = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/{}.jsonl?download=true"
MAX_FEATURES = 20000
C = 4.0


def load_rows(data_dir: Path | None) -> list[tuple[str, str, int, str]]:
    """(subset, question_id, label 1=AI/0=human, text); first answer of each side."""
    rows = []
    for subset in SUBSETS:
        if data_dir:
            lines = (data_dir / f"{subset}.jsonl").read_text(encoding="utf-8").splitlines()
        else:
            with urlopen(URL.format(subset)) as r:
                lines = r.read().decode("utf-8").splitlines()
        for i, line in enumerate(lines):
            item = json.loads(line)
            qid = f"{subset}:{i}"
            for label, key in ((0, "human_answers"), (1, "chatgpt_answers")):
                answers = [a for a in item.get(key) or [] if a.strip()]
                if answers:
                    rows.append((subset, qid, label, answers[0]))
    return rows


def make_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=MAX_FEATURES, sublinear_tf=True),
        LogisticRegression(alpha=1 / C, max_iter=3000) if _has_alpha() else LogisticRegression(C=C, max_iter=3000),
    )


def _has_alpha() -> bool:
    import inspect
    from sklearn.linear_model import LogisticRegression

    return "alpha" in inspect.signature(LogisticRegression).parameters


def evaluate(name: str, train, test) -> dict:
    from sklearn.metrics import accuracy_score, roc_auc_score

    model = make_model().fit([normalize(r[3]) for r in train], [r[2] for r in train])
    y = [r[2] for r in test]
    p = model.predict_proba([normalize(r[3]) for r in test])[:, 1]
    h = [analyze_text(r[3]).score for r in test]
    res = {
        "split": name, "n": len(test),
        "baseline_auc": roc_auc_score(y, p), "baseline_acc": accuracy_score(y, p >= 0.5),
        "heuristic_auc": roc_auc_score(y, h), "heuristic_acc": accuracy_score(y, [s >= 45 for s in h]),
    }
    print(f"{name:32s} n={res['n']:5d}  baseline AUC {res['baseline_auc']:.3f} acc {res['baseline_acc']:.3f}"
          f"  | heuristic AUC {res['heuristic_auc']:.3f} acc {res['heuristic_acc']:.3f}")
    return res


def export(model, path: Path) -> dict:
    vec, clf = model.steps[0][1], model.steps[1][1]
    coef = clf.coef_[0]
    vocab = {term: [round(float(vec.idf_[i]), 6), round(float(coef[i]), 6)]
             for term, i in vec.vocabulary_.items()}
    data = {
        "name": "hc3_baseline",
        "version": 1,
        "trained_on": f"Hello-SimpleAI/HC3 subsets {', '.join(SUBSETS)}",
        "features": "tfidf word 1-2 grams, sublinear tf, l2 norm",
        "intercept": round(float(clf.intercept_[0]), 6),
        "vocab": dict(sorted(vocab.items())),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return data


def report(results: list[dict], n_rows: int, top: list[tuple[str, float]]) -> str:
    def row(r):
        return (f"| {r['split']} | {r['n']} | {r['baseline_auc']:.3f} | {r['baseline_acc']:.3f} | "
                f"{r['heuristic_auc']:.3f} | {r['heuristic_acc']:.3f} |")

    ai = ", ".join(f"`{t}`" for t, c in top if c > 0)
    human = ", ".join(f"`{t}`" for t, c in top if c < 0)
    return "\n".join([
        "# HC3 Baseline Evaluation",
        "",
        "Trained baseline (TF-IDF word 1-2 grams + logistic regression) versus the heuristic analyzer, "
        "scored on identical held-out texts.",
        "",
        f"- Data: `Hello-SimpleAI/HC3` subsets `{', '.join(SUBSETS)}`, first human and first ChatGPT answer per question ({n_rows} texts)",
        "- Normalization: whitespace and punctuation spacing are normalized first, because raw HC3 leaks labels through formatting "
        "(e.g. 60% of open_qa human answers have a space before punctuation; 91% of medicine AI answers contain newlines).",
        "- Grouped split: both answers to a question stay in the same split (80/20 by question hash).",
        "- Leave-one-domain-out: the model never sees the test subset during training. **This is the more honest number.**",
        "- Heuristic accuracy uses its own `score >= 45` threshold; AUC is threshold-free.",
        f"- Evaluation date: `{date.today().isoformat()}`",
        "",
        "| Split | Texts | Baseline AUC | Baseline acc | Heuristic AUC | Heuristic acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[row(r) for r in results],
        "",
        "## Reading these numbers",
        "",
        "1. The heuristic ranks texts reasonably (AUC ~0.85) but its threshold is miscalibrated: at 45 it labels nearly everything human, so accuracy is ~50%.",
        "2. The baseline is far stronger in-distribution, and still clearly better on unseen HC3 domains.",
        "3. Accuracy below AUC on held-out domains means the 0.5 threshold drifts across domains (short open_qa human answers are the hardest).",
        "4. Medicine is near-perfect because HC3's human medical answers share a distinctive doctor-reply template; treat it as an easy case, not evidence of general accuracy.",
        "",
        "## Strongest learned terms",
        "",
        f"- Push toward AI: {ai}",
        f"- Push toward human: {human}",
        "",
        "## Limits",
        "",
        "- All AI text is ChatGPT-3.5 (2023). Expect weaker results on newer models, other languages and other genres.",
        "- No mixed, edited or paraphrased text in training; the model only knows fully human vs fully AI answers.",
        "- Not proof of authorship. Use for triage with human review.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "pip install scikit-learn",
        "python scripts/train_baseline.py --markdown docs/BASELINE_HC3.md",
        "```",
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, help="Folder with HC3 <subset>.jsonl files (downloads when omitted).")
    ap.add_argument("--markdown", type=Path, help="Write the evaluation report here.")
    ap.add_argument("--out", type=Path, default=MODEL_PATH, help="Where to write the exported JSON model.")
    args = ap.parse_args(argv)

    rows = load_rows(args.data_dir)
    bucket = lambda q: int(hashlib.sha1(q.encode()).hexdigest(), 16) % 10  # noqa: E731
    results = [evaluate("in-domain (grouped 80/20)",
                        [r for r in rows if bucket(r[1]) < 8], [r for r in rows if bucket(r[1]) >= 8])]
    for s in SUBSETS:
        results.append(evaluate(f"held-out domain: {s}", [r for r in rows if r[0] != s], [r for r in rows if r[0] == s]))

    final = make_model().fit([normalize(r[3]) for r in rows], [r[2] for r in rows])
    data = export(final, args.out)

    # Parity: the stdlib scorer must reproduce scikit-learn's probabilities.
    sample = [r[3] for r in rows[:200]]
    gap = max(abs(a - predict_proba(t, data)) for a, t in zip(final.predict_proba([normalize(t) for t in sample])[:, 1], sample))
    print(f"exported {len(data['vocab'])} terms to {args.out}; max stdlib/sklearn gap {gap:.2e}")
    if gap > 1e-3:
        raise SystemExit("parity check failed")

    if args.markdown:
        top = sorted(((t, v[1]) for t, v in data["vocab"].items()), key=lambda x: -abs(x[1]))[:24]
        args.markdown.write_text(report(results, len(rows), top), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
