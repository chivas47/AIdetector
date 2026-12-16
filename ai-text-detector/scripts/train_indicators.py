"""Learn weights for the human-visible indicators and evaluate them.

    pip install scikit-learn pandas pyarrow
    python scripts/train_indicators.py --markdown docs/INDICATORS.md

Uses the same data and splits as train_baseline.py (HC3 + HAP-E, held-out HAP-E documents,
GPT-4o and Llama-3-70B-Instruct unseen), plus Anthropic/persuasion as an unseen Claude test.
Only the punctuation, sentence, expressions, vocabulary and structures categories are scored.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
import json
from multiprocessing import Pool
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_baseline as tb  # noqa: E402
from aidetect import analyze_text  # noqa: E402
from aidetect import baseline  # noqa: E402
from aidetect.baseline import normalize  # noqa: E402
from aidetect.features import extract  # noqa: E402
from aidetect.indicators import MODEL_PATH, UNSCORED, predict_proba, transform  # noqa: E402

PERSUASION_URL = "https://huggingface.co/datasets/Anthropic/persuasion/resolve/main/persuasion_data.csv"
C = 1.0
# Aggregates of other indicators: scoring them alongside their parts flips weight signs and makes
# explanations misleading. They are still extracted and shown, just not scored.
REDUNDANT = {"F008", "X022", "F003", "F016"}


def _feats(text: str) -> dict:
    return {i.id: (transform(i), i.category, i.name) for i in extract(normalize(text)) if i.category not in UNSCORED}


def featurize(rows: list[dict]) -> None:
    with Pool() as pool:
        for r, f in zip(rows, pool.map(_feats, [r["text"] for r in rows], chunksize=200)):
            r["f"] = f


def matrix(rows, ids):
    import numpy as np
    return np.array([[r["f"].get(i, (0.0,))[0] for i in ids] for r in rows])


def fit(rows, ids):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(
        matrix(rows, ids), [r["label"] for r in rows])


def load_persuasion(csv: Path | None) -> list[dict]:
    import pandas as pd
    d = pd.read_csv(csv or PERSUASION_URL).drop_duplicates(["claim", "argument", "source"])
    d = d[d.source != "Control"]
    return [{"src": "persuasion", "gen": s, "label": int(s != "Human"), "text": t}
            for s, t in zip(d.source, d.argument)]


def evaluate(sets: dict[str, tuple[list, list]], ind_model, ids, base_model) -> list[dict]:
    """sets: name -> (human_rows, ai_rows). Scores indicators, baseline, average of both, heuristic."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    def scores(rows):
        pi = ind_model.predict_proba(matrix(rows, ids))[:, 1]
        pb = base_model.predict_proba([normalize(r["text"]) for r in rows])[:, 1]
        ph = np.array([analyze_text(r["text"]).score / 100 for r in rows])
        return {"indicators": pi, "baseline": pb, "combined": (pi + pb) / 2, "heuristic": ph}

    out = []
    for name, (human, ai) in sets.items():
        sh, sa = scores(human), scores(ai)
        y = [0] * len(human) + [1] * len(ai)
        row = {"set": name, "n_h": len(human), "n_ai": len(ai)}
        for k in sh:
            cut = 0.45 if k == "heuristic" else 0.5
            row[k] = {"auc": roc_auc_score(y, np.r_[sh[k], sa[k]]),
                      "caught": float((sa[k] >= cut).mean()), "fpr": float((sh[k] >= cut).mean())}
        print(f"{name:34s} " + "  ".join(f"{k}: AUC {v['auc']:.3f} caught {v['caught']:.1%} FP {v['fpr']:.1%}"
                                         for k, v in row.items() if isinstance(v, dict)))
        out.append(row)
    return out


def export(model, ids, meta, path: Path) -> dict:
    sc, clf = model.steps[0][1], model.steps[1][1]
    feats = {i: {"name": meta[i][1], "category": meta[i][0], "mean": round(float(sc.mean_[k]), 6),
                 "std": round(float(sc.scale_[k]) or 1.0, 6), "coef": round(float(clf.coef_[0][k]), 6)}
             for k, i in enumerate(ids)}
    data = {"name": "indicators_v1", "version": 1,
            "trained_on": "HC3 + HAP-E (human chunk 2, GPT-4o, GPT-4o-mini, Llama-3-8B/70B-Instruct)",
            "intercept": round(float(clf.intercept_[0]), 6), "features": feats}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return data


def report(results, data) -> str:
    def row(r):
        cells = [f"{r[k]['caught']:.1%} / {r[k]['fpr']:.1%} / {r[k]['auc']:.3f}" for k in ("indicators", "baseline", "combined", "heuristic")]
        return f"| {r['set']} | {r['n_h']} / {r['n_ai']} | " + " | ".join(cells) + " |"

    by_cat = defaultdict(list)
    for i, f in data["features"].items():
        by_cat[f["category"]].append((i, f))
    weight_rows = []
    for cat, fs in sorted(by_cat.items()):
        for i, f in sorted(fs, key=lambda x: -abs(x[1]["coef"])):
            weight_rows.append(f"| {cat} | {i} | {f['name']} | {f['coef']:+.3f} | "
                               f"{'AI' if f['coef'] > 0.05 else 'human' if f['coef'] < -0.05 else '~none'} |")
    share = {c: sum(abs(f["coef"]) for _, f in fs) for c, fs in by_cat.items()}
    tot = sum(share.values())
    return "\n".join([
        "# Indicator Model Evaluation",
        "",
        "`ai-detect --model indicators` scores human-visible writing indicators (punctuation, sentence construction, "
        "AI-style expressions, vocabulary, repetitive structures) with weights **learned from data**, and reports "
        "formatting and paragraph indicators without scoring them (no training data has markdown or usable paragraphs).",
        f"Evaluation date: `{date.today().isoformat()}`.",
        "",
        "## Results",
        "",
        "Each cell: AI caught / human wrongly flagged / AUC. *Combined* is the average of indicator and baseline probabilities.",
        "",
        "| Test set | Human / AI texts | Indicators | Baseline | Combined | Heuristic |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[row(r) for r in results],
        "",
        "## Learned category weight (share of total |coefficient|)",
        "",
        "| Category | Share |",
        "| --- | ---: |",
        *[f"| {c} | {share[c] / tot:.0%} |" for c in sorted(share, key=lambda c: -share[c])],
        "| formatting | not scored |",
        "| paragraph | not scored |",
        "",
        "## Learned indicator weights",
        "",
        "Positive pushes toward AI, negative toward human (per standard deviation of the indicator).",
        "",
        "| Category | ID | Indicator | Weight | Points to |",
        "| --- | --- | --- | ---: | --- |",
        *weight_rows,
        "",
        "## Reading these numbers",
        "",
        "1. Several commonly cited AI tells point the *other* way in this data: human writers use more semicolons, parentheses, ellipses and questions than the models tested.",
        "2. The models here are 2023-2024 (ChatGPT-3.5, GPT-4o 2024-08, Llama 3, Claude 1-3). Later habits, such as heavy em-dash use, are not represented.",
        "3. Indicators are useful as explanation. Check the results table before relying on them as a detector.",
        "4. Weights are multivariate: each one is the effect *given the others*, so overlapping indicators can carry small opposite signs. Aggregates (F008, X022, F003, F016) are shown but not scored for this reason.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "pip install scikit-learn pandas pyarrow",
        "python scripts/train_indicators.py --markdown docs/INDICATORS.md",
        "```",
        "",
    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hc3-dir", type=Path)
    ap.add_argument("--hape-dir", type=Path)
    ap.add_argument("--persuasion-csv", type=Path)
    ap.add_argument("--markdown", type=Path)
    ap.add_argument("--out", type=Path, default=MODEL_PATH)
    args = ap.parse_args(argv)

    hc3, hape, pers = tb.load_hc3(args.hc3_dir), tb.load_hape(args.hape_dir), load_persuasion(args.persuasion_csv)
    hape_test = [r for r in hape if tb._bucket(r["doc"]) >= 7]
    hape_train = [r for r in hape if tb._bucket(r["doc"]) < 7 and tb.trainable(r)]
    hc3_test = [r for r in hc3 if tb._bucket(r["doc"]) >= 8]
    hc3_train = [r for r in hc3 if tb._bucket(r["doc"]) < 8]
    featurize(hc3 + hape + pers)

    meta = {}
    for r in hc3[:2000]:
        for i, (_, cat, name) in r["f"].items():
            meta[i] = (cat, name)
    ids = sorted(i for i in meta if i not in REDUNDANT)

    train = hc3_train + hape_train
    ind_model, base_model = fit(train, ids), tb.fit(train)
    hh = [r for r in hape_test if r["gen"] == "human"]
    sets = {"HC3 held-out questions": ([r for r in hc3_test if not r["label"]], [r for r in hc3_test if r["label"]])}
    for g in (*tb.HAPE_UNSEEN_MODELS, *tb.HAPE_BASE_MODELS):
        sets[f"HAP-E {g} (unseen)"] = (hh, [r for r in hape_test if r["gen"] == g])
    ph = [r for r in pers if not r["label"]]
    for g in ("Claude 3 Opus", "Claude 3 Haiku"):
        sets[f"Claude: {g} (unseen family)"] = (ph, [r for r in pers if r["gen"] == g])
    sets["Claude: all five models"] = (ph, [r for r in pers if r["label"]])
    results = evaluate(sets, ind_model, ids, base_model)

    final_rows = hc3 + [r for r in hape if r["gen"] == "human" or r["gen"] in (*tb.HAPE_TRAIN_MODELS, *tb.HAPE_UNSEEN_MODELS)]
    final = fit(final_rows, ids)
    data = export(final, ids, meta, args.out)
    gap = max(abs(predict_proba(r["text"], data) - p) for r, p in
              zip(pers[:50], final.predict_proba(matrix(pers[:50], ids))[:, 1]))
    print(f"exported {len(ids)} indicators to {args.out}; stdlib/sklearn gap {gap:.2e}")
    if gap > 1e-3:
        raise SystemExit("parity check failed")
    if args.markdown:
        args.markdown.write_text(report(results, data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
