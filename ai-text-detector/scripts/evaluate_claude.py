"""Evaluate the baseline and heuristic on Claude-written vs human-written arguments.

Data: Anthropic/persuasion (Durmus et al. 2024). Humans and five Claude models wrote
~250-word persuasive arguments on the same 56 claims. No Claude text was used to train
the baseline, so this is an unseen-model-family test.

    pip install pandas scikit-learn
    python scripts/evaluate_claude.py --markdown docs/CLAUDE_EVALUATION.md
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aidetect import analyze_text  # noqa: E402
from aidetect.baseline import predict_proba  # noqa: E402

URL = "https://huggingface.co/datasets/Anthropic/persuasion/resolve/main/persuasion_data.csv"
MODELS = ("Claude Instant 1.2", "Claude 1.3", "Claude 2", "Claude 3 Haiku", "Claude 3 Opus")
CUTOFFS = (0.5, 0.7, 0.8, 0.9, 0.95)


def main(argv: list[str] | None = None) -> int:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, help="Local persuasion_data.csv (downloads when omitted).")
    ap.add_argument("--markdown", type=Path, help="Write the report here.")
    args = ap.parse_args(argv)

    d = pd.read_csv(args.csv or URL).drop_duplicates(["claim", "argument", "source"])
    d = d[d.source != "Control"].copy()  # control arguments are on uncontroversial claims
    d["p"] = d.argument.map(predict_proba)
    d["h"] = d.argument.map(lambda t: analyze_text(t).score)
    human = d[d.source == "Human"]
    claude = d[d.source != "Human"]

    def row(name, a):
        y = np.r_[np.zeros(len(human)), np.ones(len(a))]
        return (f"| {name} | {len(a)} | {np.mean(a.p >= .5):.1%} | {roc_auc_score(y, np.r_[human.p, a.p]):.3f} | "
                f"{np.mean(a.h >= 45):.1%} | {roc_auc_score(y, np.r_[human.h, a.h]):.3f} |")

    lines = [
        "# Claude Evaluation",
        "",
        "Unseen-family test: the baseline was never trained on Claude output.",
        f"Data: `Anthropic/persuasion`; {len(human)} human and {len(claude)} Claude arguments (~250 words) on the same 56 claims. "
        f"Evaluation date: `{date.today().isoformat()}`.",
        "",
        f"**Human arguments wrongly flagged as AI:** baseline {np.mean(human.p >= .5):.1%}, heuristic {np.mean(human.h >= 45):.1%}.",
        "",
        "| Generator | Texts | Baseline caught | Baseline AUC | Heuristic caught | Heuristic AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[row(m, claude[claude.source == m]) for m in MODELS],
        row("**All Claude**", claude),
        *[row(f"prompt: {pt}", claude[claude.prompt_type == pt]) for pt in sorted(claude.prompt_type.unique())],
        "",
        "## Stricter cutoffs do not fix it",
        "",
        "| Cutoff | Human flagged | All Claude caught | Claude 3 Opus caught | Claude 3 Haiku caught |",
        "| ---: | ---: | ---: | ---: | ---: |",
        *[f"| {t} | {np.mean(human.p >= t):.1%} | {np.mean(claude.p >= t):.1%} | "
          f"{np.mean(claude[claude.source == 'Claude 3 Opus'].p >= t):.1%} | "
          f"{np.mean(claude[claude.source == 'Claude 3 Haiku'].p >= t):.1%} |" for t in CUTOFFS],
        "",
        "## Reading these numbers",
        "",
        "1. Detection does not transfer reliably to an unseen model family. Claude 3 Haiku is caught (96%); Claude 2 and Claude 3 Opus are near a coin flip.",
        "2. **False positives are the bigger problem.** About a quarter of human persuasive essays are flagged. Formal argumentative writing shares vocabulary with assistant output. "
        "Some human texts in the dataset read as AI-polished, so part of this may be label noise, but that cannot be verified.",
        "3. No cutoff gives a usable trade-off: at 4% human false positives the baseline catches 1.3% of Claude 3 Opus.",
        "4. **Do not use the baseline to judge argumentative essays** (for example student work) without other evidence.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python scripts/evaluate_claude.py --markdown docs/CLAUDE_EVALUATION.md",
        "```",
        "",
    ]
    report = "\n".join(lines)
    if args.markdown:
        args.markdown.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
