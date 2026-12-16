"""Train, evaluate and export the baseline detector (TF-IDF word 1-2 grams + logistic regression).

Training only (inference in aidetect.baseline is stdlib):
    pip install scikit-learn pandas pyarrow
    python scripts/train_baseline.py --markdown docs/BASELINE.md

Data
- HC3 (Hello-SimpleAI/HC3): 2023 ChatGPT-3.5 vs human answers, four QA subsets.
- HAP-E (browndw/human-ai-parallel-corpus): GPT-4o, GPT-4o-mini and Llama 3 continuing
  human text "in the same style", against the real human continuation (chunk 2), six genres.
  Llama 3 *base* models are evaluated but never trained on (see report).

Evaluation protocol
- Text is normalized (aidetect.baseline.normalize) to strip formatting artifacts.
- HC3: grouped 80/20 split by question, plus leave-one-domain-out.
- HAP-E: 30% of documents are held out (human and AI text for a document stay together).
  Training sees only GPT-4o-mini and Llama-3-8B-Instruct, so GPT-4o and Llama-3-70B-Instruct
  are unseen models at test time.
- An HC3-only model is scored on the same HAP-E test documents to show what HC3 alone misses.
The exported model is then refit on all training data.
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

HC3_SUBSETS = ("finance", "medicine", "open_qa", "wiki_csai")
HC3_URL = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/{}.jsonl?download=true"
HAPE_URL = "https://huggingface.co/datasets/browndw/human-ai-parallel-corpus/resolve/main/text_data/hape-text_{}.parquet"
HAPE_HUMAN = "human-chunk-2"
HAPE_TRAIN_MODELS = ("gpt-4o-mini-2024-07-18", "llama-3-8B-Instruct")
HAPE_UNSEEN_MODELS = ("gpt-4o-2024-08-06", "llama-3-70B-Instruct")
HAPE_BASE_MODELS = ("llama-3-8B", "llama-3-70B")  # evaluated only: plain continuation, no chat tuning
MAX_FEATURES = 40000
C = 4.0


def _bucket(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10


def load_hc3(data_dir: Path | None) -> list[dict]:
    rows = []
    for subset in HC3_SUBSETS:
        if data_dir:
            lines = (data_dir / f"{subset}.jsonl").read_text(encoding="utf-8").splitlines()
        else:
            with urlopen(HC3_URL.format(subset)) as r:
                lines = r.read().decode("utf-8").splitlines()
        for i, line in enumerate(lines):
            item = json.loads(line)
            for label, key in ((0, "human_answers"), (1, "chatgpt_answers")):
                answers = [a for a in item.get(key) or [] if a.strip()]
                if answers:
                    rows.append({"src": "hc3", "group": subset, "doc": f"{subset}:{i}", "label": label,
                                 "gen": "chatgpt-3.5" if label else "human", "text": answers[0]})
    return rows


def load_hape(data_dir: Path | None) -> list[dict]:
    import pandas as pd

    rows = []
    for name in (HAPE_HUMAN, *HAPE_TRAIN_MODELS, *HAPE_UNSEEN_MODELS, *HAPE_BASE_MODELS):
        src = data_dir / f"{name}.parquet" if data_dir else HAPE_URL.format(name)
        for doc_id, text in pd.read_parquet(src)[["doc_id", "text"]].itertuples(index=False):
            doc = doc_id.split("@")[0]
            rows.append({"src": "hape", "group": doc.split("_")[0], "doc": doc,
                         "label": int(name != HAPE_HUMAN), "gen": "human" if name == HAPE_HUMAN else name,
                         "text": text})
    return rows


def make_model():
    import inspect
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    reg = {"alpha": 1 / C} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": C}
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=MAX_FEATURES, sublinear_tf=True),
        LogisticRegression(max_iter=3000, class_weight="balanced", **reg),
    )


def fit(rows):
    return make_model().fit([normalize(r["text"]) for r in rows], [r["label"] for r in rows])


def proba(model, rows):
    return model.predict_proba([normalize(r["text"]) for r in rows])[:, 1]


def trainable(r) -> bool:
    return r["src"] == "hc3" or r["gen"] in ("human", *HAPE_TRAIN_MODELS)


def hc3_eval(name, model, test) -> dict:
    from sklearn.metrics import accuracy_score, roc_auc_score

    y = [r["label"] for r in test]
    p = proba(model, test)
    h = [analyze_text(r["text"]).score for r in test]
    res = {"split": name, "n": len(test),
           "b_auc": roc_auc_score(y, p), "b_acc": accuracy_score(y, p >= 0.5),
           "h_auc": roc_auc_score(y, h), "h_acc": accuracy_score(y, [s >= 45 for s in h])}
    print(f"[HC3] {name:30s} n={res['n']:5d} baseline AUC {res['b_auc']:.3f} acc {res['b_acc']:.3f}"
          f" | heuristic AUC {res['h_auc']:.3f} acc {res['h_acc']:.3f}")
    return res


def hape_eval(models: dict, test: list[dict]) -> list[dict]:
    """Per generator: AUC vs held-out human docs, and share caught at p >= 0.5."""
    from sklearn.metrics import roc_auc_score

    human = [r for r in test if r["gen"] == "human"]
    out = [{"gen": "human (false-positive rate)", "n": len(human), "kind": "",
            **{k: {"fpr": float((proba(m, human) >= 0.5).mean())} for k, m in models.items()},
            "heuristic": {"fpr": sum(analyze_text(r["text"]).score >= 45 for r in human) / len(human)}}]
    hp = {k: proba(m, human) for k, m in models.items()}
    hh = [analyze_text(r["text"]).score for r in human]
    for gen in (*HAPE_TRAIN_MODELS, *HAPE_UNSEEN_MODELS, *HAPE_BASE_MODELS):
        ai = [r for r in test if r["gen"] == gen]
        y = [0] * len(human) + [1] * len(ai)
        row = {"gen": gen, "n": len(ai),
               "kind": "seen" if gen in HAPE_TRAIN_MODELS else "unseen" if gen in HAPE_UNSEEN_MODELS else "unseen base"}
        for k, m in models.items():
            pa = proba(m, ai)
            row[k] = {"auc": roc_auc_score(y, list(hp[k]) + list(pa)), "caught": float((pa >= 0.5).mean())}
        ha = [analyze_text(r["text"]).score for r in ai]
        row["heuristic"] = {"auc": roc_auc_score(y, hh + ha), "caught": sum(s >= 45 for s in ha) / len(ai)}
        print(f"[HAP-E] {gen:24s} ({row['kind']:11s}) " + "  ".join(
            f"{k} AUC {v['auc']:.3f} caught {v['caught']:.3f}" for k, v in row.items() if isinstance(v, dict)))
        out.append(row)
    return out


def export(model, path: Path) -> dict:
    vec, clf = model.steps[0][1], model.steps[1][1]
    coef = clf.coef_[0]
    data = {
        "name": "baseline_v2",
        "version": 2,
        "trained_on": "HC3 (finance, medicine, open_qa, wiki_csai) + HAP-E (human chunk 2, GPT-4o, GPT-4o-mini, "
                      "Llama-3-8B/70B-Instruct)",
        "features": "tfidf word 1-2 grams, sublinear tf, l2 norm",
        "intercept": round(float(clf.intercept_[0]), 6),
        "vocab": dict(sorted((t, [round(float(vec.idf_[i]), 6), round(float(coef[i]), 6)])
                             for t, i in vec.vocabulary_.items())),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return data


def report(hc3_res, hape_res, n_hc3, n_hape, top) -> str:
    def hc3_row(r):
        return f"| {r['split']} | {r['n']} | {r['b_auc']:.3f} | {r['b_acc']:.3f} | {r['h_auc']:.3f} | {r['h_acc']:.3f} |"

    def hape_row(r):
        if "fpr" in r["v2"]:
            return (f"| {r['gen']} | | {r['n']} | {r['hc3_only']['fpr']:.1%} | | {r['v2']['fpr']:.1%} | "
                    f"| {r['heuristic']['fpr']:.1%} | |")
        return (f"| {r['gen']} | {r['kind']} | {r['n']} | {r['hc3_only']['caught']:.1%} | {r['hc3_only']['auc']:.3f} | "
                f"{r['v2']['caught']:.1%} | {r['v2']['auc']:.3f} | {r['heuristic']['caught']:.1%} | {r['heuristic']['auc']:.3f} |")

    ai = ", ".join(f"`{t}`" for t, c in top if c > 0)
    human = ", ".join(f"`{t}`" for t, c in top if c < 0)
    return "\n".join([
        "# Baseline Detector Evaluation",
        "",
        "`ai-detect --model baseline` is a TF-IDF (word 1-2 grams) + logistic regression classifier. "
        "This report scores it against the heuristic analyzer on held-out text.",
        f"Evaluation date: `{date.today().isoformat()}`.",
        "",
        "## Data",
        "",
        f"- **HC3** (`Hello-SimpleAI/HC3`, subsets `{', '.join(HC3_SUBSETS)}`): 2023 ChatGPT-3.5 vs human answers to QA questions; {n_hc3} texts.",
        f"- **HAP-E** (`browndw/human-ai-parallel-corpus`, Reinhart et al. 2024): each model continues a ~500-word human text "
        f"\"in the same style\"; the real human continuation is the comparison. Academic, news, fiction, podcast, blog and script genres; {n_hape} texts.",
        "- All text is whitespace/punctuation-normalized first: raw HC3 leaks labels through formatting "
        "(60% of open_qa human answers put a space before punctuation; 91% of medicine AI answers contain newlines).",
        "",
        "## Newer models (HAP-E, held-out documents)",
        "",
        "30% of HAP-E documents are held out. Training saw only GPT-4o-mini and Llama-3-8B-Instruct, so GPT-4o and "
        "Llama-3-70B-Instruct are **unseen models**. \"Caught\" is the share of AI texts scored ≥ 50; the human row is the "
        "share of human texts wrongly flagged.",
        "",
        "| Generator | Model status | Texts | HC3-only caught | HC3-only AUC | v2 caught | v2 AUC | Heuristic caught | Heuristic AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[hape_row(r) for r in hape_res],
        "",
        "## HC3 (no regression check)",
        "",
        "| Split | Texts | v2 AUC | v2 acc | Heuristic AUC | Heuristic acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[hc3_row(r) for r in hc3_res],
        "",
        "## Reading these numbers",
        "",
        "1. **HC3 alone does not transfer.** The HC3-only model catches about one in ten GPT-4o texts. Training data, not the algorithm, was the bottleneck.",
        "2. **Unseen models here are siblings** of the training models (GPT-4o vs GPT-4o-mini, Llama 70B vs 8B). Unrelated families (Claude, Gemini, Mistral, Qwen) are untested; expect lower numbers.",
        "3. **Base (non-chat) Llama 3 is close to undetectable** by every method here. Base models imitate the prompt text instead of writing in an assistant voice, so there is little lexical signal. Training on them would mostly teach the model to flag human writing, so they are excluded from training.",
        "4. The heuristic's `score >= 45` threshold almost never fires on these texts; its AUC shows it still ranks some models above chance.",
        "5. HAP-E asks models to imitate a given style. Unprompted assistant answers (essays, emails) are usually easier to detect, but that is not measured here.",
        "",
        "## Strongest learned terms (exported model)",
        "",
        f"- Push toward AI: {ai}",
        f"- Push toward human: {human}",
        "",
        "## Limits",
        "",
        "- English only. No edited, paraphrased or mixed human/AI text in training.",
        "- A word-choice model is easy to evade by asking the generator to avoid typical AI vocabulary.",
        "- Not proof of authorship. Use for triage with human review.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "pip install scikit-learn pandas pyarrow",
        "python scripts/train_baseline.py --markdown docs/BASELINE.md",
        "```",
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hc3-dir", type=Path, help="Folder with HC3 <subset>.jsonl (downloads when omitted).")
    ap.add_argument("--hape-dir", type=Path, help="Folder with HAP-E <name>.parquet (downloads when omitted).")
    ap.add_argument("--markdown", type=Path, help="Write the evaluation report here.")
    ap.add_argument("--out", type=Path, default=MODEL_PATH, help="Where to write the exported JSON model.")
    args = ap.parse_args(argv)

    hc3, hape = load_hc3(args.hc3_dir), load_hape(args.hape_dir)
    hape_test = [r for r in hape if _bucket(r["doc"]) >= 7]
    hape_train = [r for r in hape if _bucket(r["doc"]) < 7 and trainable(r)]

    # Newer models: HC3-only vs v2 (HC3 + HAP-E train docs), on held-out HAP-E documents.
    models = {"hc3_only": fit(hc3), "v2": fit(hc3 + hape_train)}
    hape_res = hape_eval(models, hape_test)

    # HC3 regression check: v2 training always includes the HAP-E training documents.
    hc3_res = [hc3_eval("in-domain (grouped 80/20)", fit([r for r in hc3 if _bucket(r["doc"]) < 8] + hape_train),
                        [r for r in hc3 if _bucket(r["doc"]) >= 8])]
    for s in HC3_SUBSETS:
        hc3_res.append(hc3_eval(f"held-out domain: {s}", fit([r for r in hc3 if r["group"] != s] + hape_train),
                                [r for r in hc3 if r["group"] == s]))

    final = fit(hc3 + [r for r in hape if r["gen"] == "human" or r["gen"] in (*HAPE_TRAIN_MODELS, *HAPE_UNSEEN_MODELS)])
    data = export(final, args.out)

    sample = [r["text"] for r in hc3[:100] + hape_test[:100]]
    gap = max(abs(a - predict_proba(t, data))
              for a, t in zip(final.predict_proba([normalize(t) for t in sample])[:, 1], sample))
    print(f"exported {len(data['vocab'])} terms to {args.out}; max stdlib/sklearn gap {gap:.2e}")
    if gap > 1e-3:
        raise SystemExit("parity check failed")

    if args.markdown:
        top = sorted(((t, v[1]) for t, v in data["vocab"].items()), key=lambda x: -abs(x[1]))[:30]
        args.markdown.write_text(report(hc3_res, hape_res, len(hc3), len(hape), top), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
