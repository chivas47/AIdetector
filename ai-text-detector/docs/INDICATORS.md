# Indicator Model Evaluation

`ai-detect --model indicators` scores human-visible writing indicators (punctuation, sentence construction, AI-style expressions, vocabulary, repetitive structures) with weights **learned from data**, and reports formatting and paragraph indicators without scoring them (no training data has markdown or usable paragraphs).
Evaluation date: `2026-12-16`.

## Results

Each cell: AI caught / human wrongly flagged / AUC. *Combined* is the average of indicator and baseline probabilities.

| Test set | Human / AI texts | Indicators | Baseline | Combined | Heuristic |
| --- | ---: | ---: | ---: | ---: | ---: |
| HC3 held-out questions | 1405 / 1404 | 81.5% / 7.8% / 0.935 | 95.2% / 2.1% / 0.995 | 92.4% / 1.6% / 0.992 | 0.2% / 0.0% / 0.848 |
| HAP-E gpt-4o-2024-08-06 (unseen) | 2530 / 2530 | 95.4% / 9.6% / 0.981 | 98.8% / 0.7% / 0.999 | 98.9% / 1.2% / 0.999 | 0.4% / 0.0% / 0.578 |
| HAP-E llama-3-70B-Instruct (unseen) | 2530 / 2530 | 92.4% / 9.6% / 0.969 | 97.7% / 0.7% / 0.998 | 98.3% / 1.2% / 0.999 | 6.3% / 0.0% / 0.756 |
| HAP-E llama-3-8B (unseen) | 2530 / 2530 | 49.0% / 9.6% / 0.769 | 5.6% / 0.7% / 0.658 | 19.8% / 1.2% / 0.790 | 1.0% / 0.0% / 0.607 |
| HAP-E llama-3-70B (unseen) | 2530 / 2530 | 38.1% / 9.6% / 0.704 | 4.1% / 0.7% / 0.624 | 12.8% / 1.2% / 0.729 | 0.6% / 0.0% / 0.533 |
| Claude: Claude 3 Opus (unseen family) | 174 / 224 | 69.2% / 48.3% / 0.641 | 45.5% / 28.7% / 0.648 | 60.7% / 35.1% / 0.673 | 0.0% / 0.0% / 0.425 |
| Claude: Claude 3 Haiku (unseen family) | 174 / 224 | 95.1% / 48.3% / 0.893 | 94.2% / 28.7% / 0.914 | 96.9% / 35.1% / 0.931 | 0.9% / 0.0% / 0.817 |
| Claude: all five models | 174 / 1120 | 73.7% / 48.3% / 0.684 | 59.5% / 28.7% / 0.726 | 70.8% / 35.1% / 0.737 | 0.2% / 0.0% / 0.554 |

## Learned category weight (share of total |coefficient|)

| Category | Share |
| --- | ---: |
| sentence | 40% |
| punctuation | 20% |
| vocabulary | 18% |
| expressions | 17% |
| structures | 5% |
| formatting | not scored |
| paragraph | not scored |

## Learned indicator weights

Positive pushes toward AI, negative toward human (per standard deviation of the indicator).

| Category | ID | Indicator | Weight | Points to |
| --- | --- | --- | ---: | --- |
| expressions | E-stoc | Stock expressions | +0.605 | AI |
| expressions | E-tran | Transition expressions | -0.508 | human |
| expressions | E-intr | Introductory expressions | +0.461 | AI |
| expressions | F018 | Sentence-initial discourse markers | +0.394 | AI |
| expressions | E-conc | Concluding expressions | +0.219 | AI |
| expressions | X016 | Reused expressions | -0.218 | human |
| expressions | X015 | Expression combinations | +0.061 | AI |
| expressions | E-expl | Explanatory expressions | -0.043 | ~none |
| punctuation | F012 | Parenthetical frequency | -0.859 | human |
| punctuation | X003 | Oxford comma consistency | +0.565 | AI |
| punctuation | F001 | Em dash frequency | -0.531 | human |
| punctuation | F002 | Semicolon frequency | -0.372 | human |
| punctuation | X001 | En dash frequency | -0.301 | human |
| punctuation | X002 | Colons introducing lists | +0.221 | AI |
| punctuation | X005 | Short quoted phrases | +0.118 | AI |
| punctuation | X004 | Ellipsis frequency | +0.029 | ~none |
| sentence | F019 | Syntactic repetition | +1.592 | AI |
| sentence | X009 | Sentence length uniformity | -1.196 | human |
| sentence | X013 | Rhetorical questions | +0.842 | AI |
| sentence | X014 | Single-idea sentences | -0.756 | human |
| sentence | F006 | Repeated openings | +0.700 | AI |
| sentence | X011 | Medium sentences | +0.416 | AI |
| sentence | X010 | Short sentences | +0.254 | AI |
| sentence | X012 | Introductory phrases | +0.173 | AI |
| sentence | F015 | Contrast constructions | -0.038 | ~none |
| structures | R-formul | Formulaic conclusion | +0.398 | AI |
| structures | F007 | Three-part lists | +0.118 | AI |
| structures | R-not_on | Not only but also | +0.101 | AI |
| structures | R-reinfo | Reinforcement | -0.077 | human |
| structures | R-summar | Summary | +0.076 | AI |
| vocabulary | X017 | AI-associated vocabulary | +0.967 | AI |
| vocabulary | F017 | Lexical sophistication | -0.628 | human |
| vocabulary | X020 | Abstract nouns | +0.443 | AI |
| vocabulary | X018 | Generic descriptive adjectives | +0.358 | AI |
| vocabulary | F009 | Vocabulary repetition | +0.105 | AI |
| vocabulary | X019 | Repeated adjectives | -0.097 | human |
| vocabulary | X021 | Informal / personal markers | +0.076 | AI |

## Reading these numbers

1. Several commonly cited AI tells point the *other* way in this data: human writers use more semicolons, parentheses, ellipses and questions than the models tested.
2. The models here are 2023-2024 (ChatGPT-3.5, GPT-4o 2024-08, Llama 3, Claude 1-3). Later habits, such as heavy em-dash use, are not represented.
3. Indicators are useful as explanation. Check the results table before relying on them as a detector.
4. Weights are multivariate: each one is the effect *given the others*, so overlapping indicators can carry small opposite signs. Aggregates (F008, X022, F003, F016) are shown but not scored for this reason.

## Reproduce

```bash
pip install scikit-learn pandas pyarrow
python scripts/train_indicators.py --markdown docs/INDICATORS.md
```
