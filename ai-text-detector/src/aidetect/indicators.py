"""Indicator model: human-visible writing indicators with data-learned weights.

Scored categories (weights learned by ``scripts/train_indicators.py`` from HC3 + HAP-E):
punctuation, sentence, expressions, vocabulary, structures.
Formatting and paragraph indicators are detected and reported but NOT scored: the training
corpora contain no markdown and no usable paragraph breaks, so their weights cannot be calibrated.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from .baseline import normalize
from .features import CATEGORIES, Indicator, extract, word_count

MODEL_PATH = Path(__file__).with_name("models") / "indicators.json"
MIN_WORDS = 30
UNSCORED = ("formatting", "paragraph")


def transform(ind: Indicator) -> float:
    return math.log1p(max(ind.value, 0.0)) if ind.unit.startswith("per 1k") or ind.unit.startswith("repeats") \
        or ind.unit.startswith("distinct phrases") or ind.unit.startswith("multi-category") else ind.value


@lru_cache(maxsize=2)
def load_model(path: str | None = None) -> dict:
    with open(path or MODEL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def score_indicators(scored: list[Indicator], model: dict) -> tuple[float, dict[str, float], list[tuple[Indicator, float]]]:
    """Return (probability, per-category logit contribution, per-indicator contributions)."""
    weights = model["features"]
    z_total = model["intercept"]
    by_cat: dict[str, float] = defaultdict(float)
    contrib = []
    for ind in scored:
        w = weights.get(ind.id)
        if not w:
            continue
        z = (transform(ind) - w["mean"]) / w["std"]
        c = z * w["coef"]
        z_total += c
        by_cat[ind.category] += c
        contrib.append((ind, c))
    return 1.0 / (1.0 + math.exp(-z_total)), dict(by_cat), contrib


def predict_proba(text: str, model: dict | None = None) -> float:
    return score_indicators(extract(normalize(text)), model or load_model())[0]


@dataclass(frozen=True)
class IndicatorResult:
    score: int
    verdict: str
    probability: float
    word_count: int
    model: str
    conclusion: str
    categories: dict  # category -> {"contribution": logit, "direction": ..., "scored": bool}
    top_indicators: list  # strongest scored indicators with evidence
    observed_unscored: list  # formatting / paragraph indicators that fired
    caveats: list

    def to_dict(self) -> dict:
        return asdict(self)


_CAVEATS = [
    "Weaker than --model baseline as a detector: in testing it wrongly flagged ~10% of human text and ~48% of human persuasive essays. Use it to see WHY text reads as AI-like, not to decide.",
    "Surface indicators are a screening layer, not proof: academic and professional writers naturally use formal transitions, lists and em dashes.",
    "Weights were learned from HC3 and HAP-E (ChatGPT-3.5, GPT-4o, Llama 3); on unseen model families and genres accuracy drops.",
    "Formatting and paragraph indicators are shown for review only; no calibrated weights exist for them.",
]


def analyze_indicators(text: str) -> IndicatorResult:
    model = load_model()
    words = word_count(text)
    shown = extract(text)  # raw text: keeps markdown and paragraphs for display
    unscored = [asdict(i) for i in shown if i.category in UNSCORED and i.value and (i.evidence or i.category == "paragraph")]
    if words < MIN_WORDS:
        return IndicatorResult(0, "insufficient_text", 0.0, words, model["name"],
                               f"Only {words} words; indicators need at least {MIN_WORDS}.", {}, [], unscored, _CAVEATS)
    p, by_cat, contrib = score_indicators(extract(normalize(text)), model)
    cats = {c: {"contribution": round(by_cat.get(c, 0.0), 3),
                "direction": "toward AI" if by_cat.get(c, 0.0) > 0.05 else "toward human" if by_cat.get(c, 0.0) < -0.05 else "neutral",
                "scored": c not in UNSCORED} for c in CATEGORIES}
    top = [{"id": i.id, "name": i.name, "category": i.category, "value": i.value, "unit": i.unit,
            "contribution": round(c, 3), "evidence": i.evidence}
           for i, c in sorted(contrib, key=lambda x: -abs(x[1]))[:8] if abs(c) >= 0.05]
    score = round(p * 100)
    if p >= 0.8:
        verdict, msg = "high_ai_likelihood", "Many surface indicators match AI-written text in the training data."
    elif p >= 0.5:
        verdict, msg = "leans_ai", "Surface indicators lean toward AI-written text, without a strong margin."
    elif p >= 0.2:
        verdict, msg = "leans_human", "Surface indicators lean toward human-written text, without a strong margin."
    else:
        verdict, msg = "low_ai_likelihood", "Surface indicators match human-written text in the training data."
    return IndicatorResult(score, verdict, round(p, 4), words, model["name"], msg, cats, top, unscored, _CAVEATS)
