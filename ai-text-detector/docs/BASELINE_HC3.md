# HC3 Baseline Evaluation

Trained baseline (TF-IDF word 1-2 grams + logistic regression) versus the heuristic analyzer, scored on identical held-out texts.

- Data: `Hello-SimpleAI/HC3` subsets `finance, medicine, open_qa, wiki_csai`, first human and first ChatGPT answer per question (14418 texts)
- Normalization: whitespace and punctuation spacing are normalized first, because raw HC3 leaks labels through formatting (e.g. 60% of open_qa human answers have a space before punctuation; 91% of medicine AI answers contain newlines).
- Grouped split: both answers to a question stay in the same split (80/20 by question hash).
- Leave-one-domain-out: the model never sees the test subset during training. **This is the more honest number.**
- Heuristic accuracy uses its own `score >= 45` threshold; AUC is threshold-free.
- Evaluation date: `2026-12-16`

| Split | Texts | Baseline AUC | Baseline acc | Heuristic AUC | Heuristic acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| in-domain (grouped 80/20) | 2809 | 0.997 | 0.978 | 0.848 | 0.501 |
| held-out domain: finance | 7866 | 0.967 | 0.892 | 0.866 | 0.502 |
| held-out domain: medicine | 2494 | 1.000 | 0.993 | 0.948 | 0.501 |
| held-out domain: open_qa | 2374 | 0.888 | 0.770 | 0.838 | 0.500 |
| held-out domain: wiki_csai | 1684 | 0.941 | 0.770 | 0.818 | 0.501 |

## Reading these numbers

1. The heuristic ranks texts reasonably (AUC ~0.85) but its threshold is miscalibrated: at 45 it labels nearly everything human, so accuracy is ~50%.
2. The baseline is far stronger in-distribution, and still clearly better on unseen HC3 domains.
3. Accuracy below AUC on held-out domains means the 0.5 threshold drifts across domains (short open_qa human answers are the hardest).
4. Medicine is near-perfect because HC3's human medical answers share a distinctive doctor-reply template; treat it as an easy case, not evidence of general accuracy.

## Strongest learned terms

- Push toward AI: `important`, `important to`, `including`, `it is`, `and the`, `such as`, `it important`, `financial`, `it`, `that`, `and`, `is important`, `help`, `to`, `typically`, `and it`, `was born`, `and is`, `of the`, `to note`
- Push toward human: `so`, `but`, `only`, `like`

## Limits

- All AI text is ChatGPT-3.5 (2023). Expect weaker results on newer models, other languages and other genres.
- No mixed, edited or paraphrased text in training; the model only knows fully human vs fully AI answers.
- Not proof of authorship. Use for triage with human review.

## Reproduce

```bash
pip install scikit-learn
python scripts/train_baseline.py --markdown docs/BASELINE_HC3.md
```
