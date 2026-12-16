"""Trained baseline (HC3 + HAP-E): TF-IDF (word 1-2 grams) + logistic regression.

Inference is pure standard library. Weights live in ``models/baseline.json``
and are produced by ``scripts/train_baseline.py`` (which needs scikit-learn).
The JSON format is plain data, so loading it never executes code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re

MODEL_PATH = Path(__file__).with_name("models") / "baseline.json"
_TOKEN = re.compile(r"(?u)\b\w\w+\b")  # scikit-learn's default token_pattern
MIN_WORDS = 30


def normalize(text: str) -> str:
    """Remove whitespace/punctuation-spacing artifacts that leak labels in HC3.

    Training and inference must use the same function.
    """
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" +([,.;:?!%)])", r"\1", text)
    text = re.sub(r"([(]) +", r"\1", text)
    text = re.sub(r"([a-z])([.?!])([A-Z])", r"\1\2 \3", text)
    return text.strip()


def _features(text: str) -> dict[str, int]:
    tokens = _TOKEN.findall(text.lower())
    counts: dict[str, int] = {}
    for gram in tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]:
        counts[gram] = counts.get(gram, 0) + 1
    return counts


@lru_cache(maxsize=4)
def load_model(path: str | None = None) -> dict:
    with open(path or MODEL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_proba(text: str, model: dict | None = None) -> float:
    """Probability that ``text`` is AI-generated, per the baseline."""
    model = model or load_model()
    vocab = model["vocab"]  # term -> [idf, coef]
    weights = {}
    for term, count in _features(normalize(text)).items():
        entry = vocab.get(term)
        if entry:
            weights[term] = (1.0 + math.log(count)) * entry[0]  # sublinear tf * idf
    norm = math.sqrt(sum(w * w for w in weights.values()))
    z = model["intercept"]
    if norm:
        z += sum(w / norm * vocab[t][1] for t, w in weights.items())
    return 1.0 / (1.0 + math.exp(-z))


@dataclass(frozen=True)
class BaselineResult:
    score: int
    verdict: str
    probability: float
    word_count: int
    model: str
    conclusion: str
    caveats: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


_CAVEATS = [
    "Trained on English text from ChatGPT-3.5, GPT-4o(-mini) and Llama 3 Instruct; on unseen families it is much weaker (it caught 49% of Claude 3 Opus essays in testing).",
    "Formal argumentative writing is often misread as AI: in testing, 26% of human persuasive essays were flagged.",
    "Base (non-chat) models and text written to imitate a human style can evade it; a low score is not evidence of human authorship.",
    "Do not use this as proof of authorship or misconduct; require human review for any decision about a person.",
    "Edited, paraphrased or mixed human/AI text is outside what this model was trained to recognise.",
]


def analyze_baseline(text: str) -> BaselineResult:
    model = load_model()
    words = len(normalize(text).split())
    name = model.get("name", "baseline")
    if words < MIN_WORDS:
        return BaselineResult(0, "insufficient_text", 0.0, words, name,
                              f"Only {words} words; the baseline needs at least {MIN_WORDS} for a usable estimate.",
                              _CAVEATS)
    p = predict_proba(text, model)
    score = round(p * 100)
    if p >= 0.8:
        verdict, msg = "high_ai_likelihood", "Wording closely matches the AI answers the baseline was trained on."
    elif p >= 0.5:
        verdict, msg = "leans_ai", "Wording leans toward the AI answers in the training data, without a strong margin."
    elif p >= 0.2:
        verdict, msg = "leans_human", "Wording leans toward the human answers in the training data, without a strong margin."
    else:
        verdict, msg = "low_ai_likelihood", "Wording closely matches the human answers the baseline was trained on."
    return BaselineResult(score, verdict, round(p, 4), words, name, msg, _CAVEATS)
