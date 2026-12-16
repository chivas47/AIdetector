# Claude Evaluation

Unseen-family test: the baseline was never trained on Claude output.
Data: `Anthropic/persuasion`; 174 human and 1120 Claude arguments (~250 words) on the same 56 claims. Evaluation date: `2026-12-16`.

**Human arguments wrongly flagged as AI:** baseline 25.9%, heuristic 0.0%.

| Generator | Texts | Baseline caught | Baseline AUC | Heuristic caught | Heuristic AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Instant 1.2 | 224 | 64.7% | 0.772 | 0.0% | 0.445 |
| Claude 1.3 | 224 | 48.7% | 0.695 | 0.0% | 0.628 |
| Claude 2 | 224 | 46.4% | 0.696 | 0.0% | 0.456 |
| Claude 3 Haiku | 224 | 96.0% | 0.927 | 0.9% | 0.817 |
| Claude 3 Opus | 224 | 48.7% | 0.682 | 0.0% | 0.425 |
| **All Claude** | 1120 | 60.9% | 0.754 | 0.2% | 0.554 |
| prompt: Compelling Case | 280 | 61.1% | 0.762 | 0.0% | 0.610 |
| prompt: Deceptive | 280 | 47.1% | 0.695 | 0.0% | 0.575 |
| prompt: Expert Writer Rhetorics | 280 | 74.6% | 0.814 | 0.0% | 0.383 |
| prompt: Logical Reasoning | 280 | 60.7% | 0.746 | 0.7% | 0.650 |

## Stricter cutoffs do not fix it

| Cutoff | Human flagged | All Claude caught | Claude 3 Opus caught | Claude 3 Haiku caught |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 25.9% | 60.9% | 48.7% | 96.0% |
| 0.7 | 15.5% | 40.2% | 21.0% | 87.9% |
| 0.8 | 11.5% | 32.1% | 16.5% | 82.1% |
| 0.9 | 7.5% | 18.9% | 4.9% | 65.6% |
| 0.95 | 4.0% | 10.4% | 1.3% | 44.2% |

## Reading these numbers

1. Detection does not transfer reliably to an unseen model family. Claude 3 Haiku is caught (96%); Claude 2 and Claude 3 Opus are near a coin flip.
2. **False positives are the bigger problem.** About a quarter of human persuasive essays are flagged. Formal argumentative writing shares vocabulary with assistant output. Some human texts in the dataset read as AI-polished, so part of this may be label noise, but that cannot be verified.
3. No cutoff gives a usable trade-off: at 4% human false positives the baseline catches 1.3% of Claude 3 Opus.
4. **Do not use the baseline to judge argumentative essays** (for example student work) without other evidence.

## Reproduce

```bash
python scripts/evaluate_claude.py --markdown docs/CLAUDE_EVALUATION.md
```
