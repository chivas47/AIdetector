"""Human-visible AI-writing indicators (F001-F020 and extras), pure standard library.

``extract(text)`` returns every indicator with its value and the evidence that produced it.
Frequencies are per 1,000 words. Indicators are grouped into the seven categories used for
reporting; which ones affect the score, and by how much, is learned from data
(see ``indicators.py`` and ``scripts/train_indicators.py``), not set by hand.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
import statistics

CATEGORIES = (
    "punctuation", "formatting", "sentence", "expressions", "vocabulary", "paragraph", "structures",
)

# ---------------------------------------------------------------- dictionaries
PHRASES: dict[str, list[str]] = {
    "introductory": [
        "it is important to note", "it's important to note", "it is worth mentioning", "it is worth noting",
        "in today's world", "in today's rapidly evolving", "in today's fast-paced", "in the modern era",
        "in today's digital age", "when it comes to", "at its core", "in this context",
        "it is essential to understand", "it is important to recognise", "it is important to recognize",
        "in the broader context", "let us explore", "let's explore", "let's dive", "at the heart of",
    ],
    "explanatory": [
        "this highlights the importance of", "this highlights", "this suggests that", "this demonstrates how",
        "this demonstrates", "in other words", "more specifically", "to put it simply", "simply put",
        "this can be understood as", "this underscores the need for", "this underscores",
        "this raises important questions", "this means that", "in essence", "this is particularly important because",
    ],
    "transition": [
        "furthermore", "moreover", "additionally", "nevertheless", "consequently", "therefore", "in contrast",
        "on the other hand", "that being said", "with that said", "in addition", "similarly", "likewise",
    ],
    "concluding": [
        "in conclusion", "ultimately", "overall", "to summarise", "to summarize", "in summary", "moving forward",
        "it is essential to recognise", "it is essential to recognize", "all in all", "it cannot be overstated",
        "by doing so", "in the end",
    ],
    "stock": [
        "plays a crucial role", "play a crucial role", "plays a vital role", "plays a pivotal role",
        "a multifaceted approach", "a comprehensive understanding", "delve deeper", "delve into",
        "a testament to", "rich tapestry", "navigate the complexities", "ever-evolving", "ever-changing",
        "a wide range of", "a variety of", "it's not just", "is not just", "the key to",
    ],
}
REPETITIVE_PATTERNS: dict[str, str] = {
    "not_only_but_also": r"\bnot only\b[^.?!]{1,80}\bbut (?:also\b)?",
    "artificial_balance": r"\bon (?:the )?one hand\b|\bon the other hand\b",
    "qualification": r"\b(?:however|but|yet),? (?:it is|it's) (?:important|worth|crucial|essential)\b",
    "summary": r"\bin essence\b|\bthis means that\b|\bin other words\b|\bput simply\b",
    "reinforcement": r"\bthis (?:clearly |further )?(?:demonstrates|highlights|underscores|shows|illustrates|emphasizes|emphasises|reinforces)\b",
    "formulaic_conclusion": r"\bultimately,? (?:this|these|it)\b|\bin conclusion,? (?:this|these|it|the)\b",
    "definition": r"\brefers to\b|\bis defined as\b|\bcan be defined as\b",
    "clarification": r"\bthis is (?:particularly |especially )?(?:important|crucial|significant|essential) because\b",
    "not_x_but_y": r"\b(?:is|was|are|were)n't (?:just|only|merely|about)\b[^.?!]{1,60}[,;—-]+ ?(?:it's|it is|but)\b|\bnot (?:just|merely|simply)\b[^.?!]{1,60}\bbut\b",
}
AI_VOCAB = {
    "crucial", "pivotal", "comprehensive", "multifaceted", "robust", "intricate", "intricacies", "delve",
    "delves", "delving", "leverage", "leveraging", "foster", "fostering", "fosters", "underscore",
    "underscores", "navigate", "navigating", "tapestry", "landscape", "realm", "seamless", "seamlessly",
    "vital", "enhance", "enhancing", "ensure", "ensuring", "notably", "nuanced", "showcase", "showcasing",
    "paramount", "holistic", "dynamic", "transformative", "innovative", "meticulous", "meticulously",
    "vibrant", "profound", "resonate", "resonates", "embark", "elevate", "streamline", "unwavering",
    "commendable", "noteworthy", "endeavor", "endeavour", "bolster", "harness", "facilitate", "optimize",
}
GENERIC_ADJ = {
    "various", "significant", "important", "key", "essential", "effective", "valuable", "diverse",
    "numerous", "overall", "potential", "specific", "unique", "particular", "additional", "positive",
    "negative", "certain", "several", "different", "complex", "critical", "major", "broader",
}
INFORMAL = {
    "lol", "kinda", "gonna", "wanna", "stuff", "yeah", "ok", "okay", "guy", "guys", "pretty", "really",
    "basically", "anyway", "honestly", "totally", "huh", "hey", "dunno", "like", "cool", "awesome", "crap",
}
FUNCTION_WORDS = set("""a an the and or but if then so because as of in on at to for with by from into onto
about over under after before between through during without within this that these those it its they them
their there here is are was were be been being has have had do does did not no can could will would should
may might must i you he she we me him her us my your our his what which who whom whose when where why how
all any each every some such than too very just also only more most""".split())
ABSTRACT_SUFFIX = re.compile(r"(?:tion|sion|ment|ness|ity|ance|ence|ism|ship|hood)s?$")

_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"”’)]*\s+(?=[\"“(]?[A-Z0-9])")
_PHRASE_RES = {cat: [(p, re.compile(r"\b" + re.escape(p).replace("'", "['’]") + r"\b")) for p in ps]
               for cat, ps in PHRASES.items()}
_REP_RES = {k: re.compile(v, re.I) for k, v in REPETITIVE_PATTERNS.items()}
_THREE_LIST = re.compile(r"\b(\w+(?: \w+)?), (\w+(?: \w+)?),? (?:and|or) (\w+(?: \w+)?)\b")
_SERIAL = re.compile(r"\b\w+, \w+(?: \w+)?, (?:and|or) \w+")
_NONSERIAL = re.compile(r"\b\w+, \w+(?: \w+)? (?:and|or) \w+")
_DASH = re.compile(r"—|(?<=\w)--(?=\w|\s)|\s--\s| - ")
_EN_DASH = re.compile(r"(?<!\d)\s?–\s?(?!\d)")
_CONTRAST = re.compile(
    r"\bnot only\b|\bon the other hand\b|\bin contrast\b|\bhowever\b|\bwhile\b|\bwhereas\b|\brather than\b"
    r"|\binstead of\b|\bconversely\b|\bnevertheless\b|\bnonetheless\b|\bdespite\b|\balthough\b", re.I)


@dataclass
class Indicator:
    id: str
    name: str
    category: str
    value: float
    unit: str
    evidence: list[str] = field(default_factory=list)


def sentences(text: str) -> list[str]:
    out = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)]|#))", text):
        block = " ".join(block.split())
        out += [s for s in _SENT_SPLIT.split(block) if s.strip()]
    return out


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip() and len(p.split()) >= 5]


def _per_k(count: float, words: int) -> float:
    return count * 1000.0 / max(words, 1)


def _cv(xs: list[float]) -> float:
    if len(xs) < 2 or not statistics.mean(xs):
        return 0.0
    return statistics.pstdev(xs) / statistics.mean(xs)


def _skeleton(sentence: str) -> tuple[str, ...]:
    """Function-word skeleton, a POS-free proxy for grammatical shape."""
    return tuple(w if w in FUNCTION_WORDS else "W" for w in (x.lower() for x in _WORD.findall(sentence)))


def _ngram_repetition(seqs: list[tuple[str, ...]], n: int = 4) -> float:
    grams = Counter(g for s in seqs for g in {s[i:i + n] for i in range(len(s) - n + 1)})
    total = sum(grams.values())
    return sum(c for c in grams.values() if c > 1) / total if total else 0.0


def _mattr(tokens: list[str], window: int = 50) -> float:
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens) if tokens else 0.0
    vals = [len(set(tokens[i:i + window])) / window for i in range(0, len(tokens) - window + 1, 10)]
    return statistics.mean(vals)


def _first_word(s: str) -> str:
    m = _WORD.search(s)
    return m.group(0).lower() if m else ""


def _phrase_hits(low: str) -> dict[str, list[str]]:
    """Longest non-overlapping dictionary matches, by category."""
    found = sorted(((m.start(), m.end(), cat, p) for cat, res in _PHRASE_RES.items() for p, rx in res
                    for m in rx.finditer(low)), key=lambda x: (x[0], -(x[1] - x[0])))
    hits: dict[str, list[str]] = {cat: [] for cat in PHRASES}
    end = -1
    for start, stop, cat, p in found:
        if start >= end:
            hits[cat].append(p)
            end = stop
    return hits


def _strip_markup(text: str) -> str:
    """Drop headings and list markers so they don't count as sentences or dashes."""
    out = []
    for ln in text.splitlines():
        st = ln.strip()
        if re.match(r"#{1,6}\s", st):
            out.append("")
            continue
        out.append(re.sub(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+", "", ln).replace("**", "").replace("__", ""))
    return "\n".join(out)


def extract(text: str) -> list[Indicator]:
    raw = text
    text = _strip_markup(text)
    flat = " ".join(text.split())
    low = flat.lower()
    tokens = [w.lower() for w in _WORD.findall(flat)]
    n = len(tokens)
    sents = sentences(text)
    slen = [len(_WORD.findall(s)) for s in sents]
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    paras = paragraphs(text)
    ind: list[Indicator] = []

    def add(i, name, cat, value, unit, evidence=None):
        ind.append(Indicator(i, name, cat, round(float(value), 4), unit, (evidence or [])[:5]))

    # ---------------- punctuation
    dashes = _DASH.findall(flat)
    add("F001", "Em dash frequency", "punctuation", _per_k(len(dashes), n), "per 1k words", [d.strip() for d in dashes])
    add("X001", "En dash frequency", "punctuation", _per_k(len(_EN_DASH.findall(flat)), n), "per 1k words")
    add("F002", "Semicolon frequency", "punctuation", _per_k(flat.count(";"), n), "per 1k words")
    colon_lists = re.findall(r":\s*(?:\n\s*(?:[-*•]|\d+[.)])|[^.?!\n]{0,60},[^.?!\n]{0,60},)", raw)
    add("X002", "Colons introducing lists", "punctuation", _per_k(len(colon_lists), n), "per 1k words")
    parens = re.findall(r"\([^()]{1,120}\)", flat)
    add("F012", "Parenthetical frequency", "punctuation", _per_k(len(parens), n), "per 1k words", parens)
    serial, nonserial = len(_SERIAL.findall(flat)), len(_NONSERIAL.findall(flat))
    add("X003", "Oxford comma consistency", "punctuation",
        serial / (serial + nonserial) if serial + nonserial else 0.5, "share of lists with serial comma")
    add("X004", "Ellipsis frequency", "punctuation", _per_k(len(re.findall(r"\.\.\.|…", flat)), n), "per 1k words")
    scare = re.findall(r"[\"“]([^\"”]{1,30})[\"”]", flat)
    add("X005", "Short quoted phrases", "punctuation",
        _per_k(sum(1 for q in scare if len(q.split()) <= 3), n), "per 1k words", scare)

    # ---------------- formatting (raw text; detected and shown, not calibrated)
    bold = re.findall(r"\*\*([^*\n]{1,80})\*\*|__([^_\n]{1,80})__", raw)
    bold_words = sum(len((a or b).split()) for a, b in bold)
    add("F013", "Bold formatting density", "formatting", bold_words / max(n, 1), "bold words / words",
        [a or b for a, b in bold])
    ital = re.findall(r"(?<![*\w])\*([^*\n]{1,60})\*(?!\*)|(?<![_\w])_([^_\n]{1,60})_(?![_\w])", raw)
    add("X006", "Italic emphasis", "formatting", _per_k(len(ital), n), "per 1k words", [a or b for a, b in ital])
    bullets = [ln for ln in lines if re.match(r"[-*•]\s+\S", ln)]
    add("X007", "Bullet points", "formatting", len(bullets) / max(len(lines), 1), "share of lines", bullets)
    numbered = [ln for ln in lines if re.match(r"\d{1,2}[.)]\s+\S", ln)]
    add("X008", "Numbered list items", "formatting", len(numbered) / max(len(lines), 1), "share of lines", numbered)
    heads = [ln for ln in lines if re.match(r"#{1,6}\s", ln)
             or (len(ln.split()) <= 8 and not re.search(r"[.!?,;:]$", ln) and ln[:1].isupper() and len(lines) > 3)]
    add("F014", "Heading frequency", "formatting", _per_k(len(heads), n), "per 1k words", heads)

    # ---------------- sentence construction
    add("F003", "Sentence length variance", "sentence", statistics.pstdev(slen) if len(slen) > 1 else 0.0,
        "std dev (words)")
    add("X009", "Sentence length uniformity", "sentence", _cv(slen), "coefficient of variation (low = uniform)")
    add("X010", "Short sentences", "sentence", sum(x < 8 for x in slen) / max(len(slen), 1), "share < 8 words")
    add("X011", "Medium sentences", "sentence", sum(12 <= x <= 25 for x in slen) / max(len(slen), 1),
        "share 12-25 words")
    firsts = [_first_word(s) for s in sents]
    fc = Counter(firsts)
    add("F006", "Repeated openings", "sentence", sum(c for c in fc.values() if c > 1) / max(len(firsts), 1),
        "share of sentences", [f"{w} ×{c}" for w, c in fc.most_common(5) if c > 1])
    add("F016", "Sentence opening diversity", "sentence", len(fc) / max(len(firsts), 1), "distinct / sentences")
    intro = [s for s in sents if re.match(r"(?:[A-Z]\w*\s){1,5}?\w+,\s", s) and _first_word(s) not in {"yes", "no", "well", "so", "oh"}]
    add("X012", "Introductory phrases", "sentence", len(intro) / max(len(sents), 1), "share of sentences",
        [s[:60] for s in intro])
    rq = [s for s in sents if s.rstrip("\"”’) ").endswith("?")]
    add("X013", "Rhetorical questions", "sentence", _per_k(len(rq), n), "per 1k words", rq)
    contrasts = _CONTRAST.findall(flat)
    add("F015", "Contrast constructions", "sentence", _per_k(len(contrasts), n), "per 1k words",
        [c.lower() for c in contrasts])
    one_idea = [s for s in sents if "," not in s and not re.search(r"\b(?:and|but|because|which|while|although)\b", s, re.I)
                and 5 <= len(_WORD.findall(s)) <= 20]
    add("X014", "Single-idea sentences", "sentence", len(one_idea) / max(len(sents), 1), "share of sentences")
    add("F019", "Syntactic repetition", "sentence", _ngram_repetition([_skeleton(s) for s in sents]),
        "repeated 4-gram skeleton share")

    # ---------------- AI-style expressions
    hits = _phrase_hits(low)
    total = sum(len(v) for v in hits.values())
    add("F008", "Formulaic phrase density", "expressions", _per_k(total, n), "per 1k words",
        [h for v in hits.values() for h in v])
    for cat in ("introductory", "explanatory", "transition", "concluding", "stock"):
        add(f"E-{cat[:4]}", f"{cat.capitalize()} expressions", "expressions", _per_k(len(hits[cat]), n),
            "per 1k words", hits[cat])
    initial = [s for s in sents if any(s.lower().startswith(p) for p in PHRASES["transition"] + PHRASES["concluding"])]
    add("F018", "Sentence-initial discourse markers", "expressions", len(initial) / max(len(sents), 1),
        "share of sentences", [s[:40] for s in initial])
    # repeated combinations: sentences holding phrases from 2+ categories, and phrases reused
    combos = 0
    for s in sents:
        sl = s.lower()
        cats = {c for c, res in _PHRASE_RES.items() if any(rx.search(sl) for _, rx in res)}
        combos += len(cats) >= 2
    add("X015", "Expression combinations", "expressions", _per_k(combos, n), "multi-category sentences per 1k")
    reused = [p for p, c in Counter(h for v in hits.values() for h in v).items() if c > 1]
    add("X016", "Reused expressions", "expressions", len(reused), "distinct phrases used 2+ times", reused)

    # ---------------- vocabulary
    aiv = [t for t in tokens if t in AI_VOCAB]
    add("X017", "AI-associated vocabulary", "vocabulary", _per_k(len(aiv), n), "per 1k words",
        [f"{w} ×{c}" for w, c in Counter(aiv).most_common(5)])
    gen = [t for t in tokens if t in GENERIC_ADJ]
    add("X018", "Generic descriptive adjectives", "vocabulary", _per_k(len(gen), n), "per 1k words",
        [f"{w} ×{c}" for w, c in Counter(gen).most_common(5)])
    adjs = Counter(t for t in tokens if re.search(r"(?:ive|al|ful|ous|ic|able|ible)$", t) and len(t) > 4)
    add("X019", "Repeated adjectives", "vocabulary", _per_k(sum(c - 1 for c in adjs.values() if c > 1), n),
        "repeats per 1k words", [f"{w} ×{c}" for w, c in adjs.most_common(5) if c > 1])
    abstract = [t for t in tokens if len(t) > 6 and ABSTRACT_SUFFIX.search(t)]
    add("X020", "Abstract nouns", "vocabulary", _per_k(len(abstract), n), "per 1k words")
    add("F017", "Lexical sophistication", "vocabulary", sum(len(t) >= 9 for t in tokens) / max(n, 1),
        "share of words ≥ 9 letters")
    add("F009", "Vocabulary repetition", "vocabulary", 1 - _mattr(tokens), "1 - moving type-token ratio")
    informal = [t for t in tokens if t in INFORMAL or re.search(r"['’](?:t|m|re|ve|ll|d)$", t)]
    informal += re.findall(r"!", flat)
    add("X021", "Informal / personal markers", "vocabulary",
        _per_k(len(informal) + sum(t in {"i", "me", "my"} for t in tokens), n), "per 1k words (low = formal)")

    # ---------------- repetitive structures
    rep_total = 0
    for key, rx in _REP_RES.items():
        m = [x.group(0) for x in rx.finditer(flat)]
        rep_total += len(m)
        if key in ("not_only_but_also", "reinforcement", "summary", "formulaic_conclusion"):
            add(f"R-{key[:6]}", key.replace("_", " ").capitalize(), "structures", _per_k(len(m), n), "per 1k words", m)
    add("X022", "Repetitive AI patterns (all)", "structures", _per_k(rep_total, n), "per 1k words")
    markers = set(PHRASES["transition"] + PHRASES["concluding"])
    triples = [", ".join(m) for m in _THREE_LIST.findall(flat) if m[0].split()[0].lower() not in markers]
    add("F007", "Three-part lists", "structures", _per_k(len(triples), n), "per 1k words", triples)

    # ---------------- paragraph level (needs ≥ 3 paragraphs; detected and shown, not calibrated)
    if len(paras) >= 3:
        plen = [len(p.split()) for p in paras]
        psent = [len(sentences(p)) for p in paras]
        add("F004", "Paragraph length variance", "paragraph", _cv(plen), "coefficient of variation (low = uniform)")
        add("X023", "Sentences per paragraph uniformity", "paragraph", _cv(psent), "coefficient of variation")
        opens = [p for p in paras if any(p.lower().startswith(x) for x in
                                         PHRASES["transition"] + PHRASES["introductory"] + PHRASES["concluding"])]
        add("X024", "Paragraphs opening with a discourse marker", "paragraph", len(opens) / len(paras), "share")
        ends = [p for p in paras if (ss := sentences(p)) and re.search(
            r"\b(?:ultimately|overall|in conclusion|in essence|in short|this (?:highlights|shows|demonstrates|underscores))\b",
            ss[-1], re.I)]
        add("F011", "Paragraphs ending with a summary", "paragraph", len(ends) / len(paras), "share",
            [sentences(p)[-1][:60] for p in ends])
        shapes = [tuple(min(len(_WORD.findall(s)) // 10, 3) for s in sentences(p)) for p in paras]
        same = sum(1 for i in range(len(shapes)) for j in range(i + 1, len(shapes)) if shapes[i] == shapes[j])
        pairs = len(shapes) * (len(shapes) - 1) / 2
        add("F020", "Paragraph template similarity", "paragraph", same / pairs, "share of identical paragraph shapes")
        skel = [_skeleton(p) for p in paras]
        add("F010", "Structural uniformity", "paragraph", _ngram_repetition(skel, 5), "shared 5-gram skeleton share")
    return ind


def as_vector(indicators: list[Indicator]) -> dict[str, float]:
    return {i.id: i.value for i in indicators}


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def log1p_safe(x: float) -> float:
    return math.log1p(max(x, 0.0))
