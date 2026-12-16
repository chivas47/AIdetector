# Baseline Detector Evaluation

`ai-detect --model baseline` is a TF-IDF (word 1-2 grams) + logistic regression classifier. This report scores it against the heuristic analyzer on held-out text.
Evaluation date: `2026-12-16`.

## Data

- **HC3** (`Hello-SimpleAI/HC3`, subsets `finance, medicine, open_qa, wiki_csai`): 2023 ChatGPT-3.5 vs human answers to QA questions; 14418 texts.
- **HAP-E** (`browndw/human-ai-parallel-corpus`, Reinhart et al. 2024): each model continues a ~500-word human text "in the same style"; the real human continuation is the comparison. Academic, news, fiction, podcast, blog and script genres; 58030 texts.
- All text is whitespace/punctuation-normalized first: raw HC3 leaks labels through formatting (60% of open_qa human answers put a space before punctuation; 91% of medicine AI answers contain newlines).

## Newer models (HAP-E, held-out documents)

30% of HAP-E documents are held out. Training saw only GPT-4o-mini and Llama-3-8B-Instruct, so GPT-4o and Llama-3-70B-Instruct are **unseen models**. "Caught" is the share of AI texts scored ≥ 50; the human row is the share of human texts wrongly flagged.

| Generator | Model status | Texts | HC3-only caught | HC3-only AUC | v2 caught | v2 AUC | Heuristic caught | Heuristic AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| human (false-positive rate) | | 2530 | 2.8% | | 0.8% | | 0.0% | |
| gpt-4o-mini-2024-07-18 | seen | 2530 | 7.1% | 0.680 | 99.4% | 0.999 | 0.5% | 0.565 |
| llama-3-8B-Instruct | seen | 2530 | 24.0% | 0.694 | 97.7% | 0.997 | 6.7% | 0.814 |
| gpt-4o-2024-08-06 | unseen | 2530 | 9.6% | 0.708 | 98.8% | 0.999 | 0.4% | 0.578 |
| llama-3-70B-Instruct | unseen | 2530 | 23.0% | 0.681 | 98.0% | 0.998 | 6.3% | 0.756 |
| llama-3-8B | unseen base | 2530 | 4.7% | 0.529 | 6.1% | 0.661 | 1.0% | 0.607 |
| llama-3-70B | unseen base | 2530 | 3.5% | 0.523 | 4.4% | 0.625 | 0.6% | 0.533 |

## HC3 (no regression check)

| Split | Texts | v2 AUC | v2 acc | Heuristic AUC | Heuristic acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| in-domain (grouped 80/20) | 2809 | 0.995 | 0.965 | 0.848 | 0.501 |
| held-out domain: finance | 7866 | 0.982 | 0.921 | 0.866 | 0.502 |
| held-out domain: medicine | 2494 | 0.999 | 0.986 | 0.948 | 0.501 |
| held-out domain: open_qa | 2374 | 0.868 | 0.770 | 0.838 | 0.500 |
| held-out domain: wiki_csai | 1684 | 0.965 | 0.898 | 0.818 | 0.501 |

## Reading these numbers

1. **HC3 alone does not transfer.** The HC3-only model catches about one in ten GPT-4o texts. Training data, not the algorithm, was the bottleneck.
2. **Unseen models here are siblings** of the training models (GPT-4o vs GPT-4o-mini, Llama 70B vs 8B). Unrelated families (Claude, Gemini, Mistral, Qwen) are untested; expect lower numbers.
3. **Base (non-chat) Llama 3 is close to undetectable** by every method here. Base models imitate the prompt text instead of writing in an assistant voice, so there is little lexical signal. Training on them would mostly teach the model to flag human writing, so they are excluded from training.
4. The heuristic's `score >= 45` threshold almost never fires on these texts; its AUC shows it still ranks some models above chance.
5. HAP-E asks models to imitate a given style. Unprompted assistant answers (essays, emails) are usually easier to detect, but that is not measured here.

## Strongest learned terms (exported model)

- Push toward AI: `important to`, `including`, `important`, `and the`, `as the`, `about the`, `let`, `it important`, `significant`, `and it`, `such as`, `eyes`, `who`, `ah`, `not just`, `to note`, `nthe`, `potential`, `example if`
- Push toward human: `very`, `so`, `an`, `etc`, `is`, `said`, `because`, `really`, `two`, `although`, `no`

## Limits

- English only. No edited, paraphrased or mixed human/AI text in training.
- A word-choice model is easy to evade by asking the generator to avoid typical AI vocabulary.
- Not proof of authorship. Use for triage with human review.

## Reproduce

```bash
pip install scikit-learn pandas pyarrow
python scripts/train_baseline.py --markdown docs/BASELINE.md
```
