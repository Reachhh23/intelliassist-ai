"""Sentiment analysis, query-intent detection and keyword extraction."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .loaders import split_sentences

log = logging.getLogger(__name__)


# ===========================================================================
# Intent detection (routes each chat message to the right feature)
# ===========================================================================
INTENTS = {
    # intent: (description, regex patterns) - checked in this order
    "greeting": ("Small talk", [r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b",
                                r"^\s*(thanks|thank you|cheers)\b"]),
    "summarise": ("Summarise a document", [r"\bsummar(y|ise|ize|ies)\b", r"\boverview\b",
                                           r"\btl;?dr\b", r"\b(key|main) (points|ideas|takeaways)\b",
                                           r"\bgist\b"]),
    "sentiment": ("Analyse tone / sentiment", [r"\bsentiment\b", r"\btone\b",
                                               r"\b(positive|negative) (or|feedback|comments)\b",
                                               r"\bhow do (customers|people|users) feel\b"]),
    "compare": ("Compare items", [r"\bcompar(e|ison)\b", r"\bdifference(s)?\b", r"\bdiffer\b",
                                  r"\bversus\b", r"\bvs\.?\b", r"\bcontrast\b"]),
    "define": ("Define / explain a concept", [r"^\s*what (is|are) (a|an)\b", r"^\s*what does .+ mean\b",
                                              r"\bdefin(e|ition)\b", r"\bmeaning of\b",
                                              r"^\s*explain\b"]),
    "list": ("List / extract items", [r"^\s*list\b", r"\bwhat are (all|the) (steps|requirements)\b",
                                      r"\b(steps|requirements|deadlines|criteria)\b", r"\benumerate\b"]),
}


@dataclass
class Intent:
    name: str
    description: str
    trigger: str | None = None  # the phrase that matched


def detect_intent(text: str) -> Intent:
    lowered = text.lower()
    for name, (desc, patterns) in INTENTS.items():
        for p in patterns:
            m = re.search(p, lowered)
            if m:
                # a greeting followed by a real question is still a question
                if name == "greeting" and len(lowered.split()) > 5:
                    continue
                return Intent(name, desc, m.group(0).strip())
    return Intent("question", "Answer a question from the documents")


# ===========================================================================
# Sentiment
# ===========================================================================
_hf_pipeline = None
_vader = None


def _get_hf():
    global _hf_pipeline
    if _hf_pipeline is None:
        from transformers import pipeline
        _hf_pipeline = pipeline("sentiment-analysis", model=config.SENTIMENT_MODEL, truncation=True)
    return _hf_pipeline


def _get_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader


def _score_sentences(sentences: list[str]) -> tuple[list[float], str]:
    """Return a score in [-1, 1] for each sentence and the engine name."""
    if config.SENTIMENT_BACKEND != "vader":
        try:
            clf = _get_hf()
            results = clf(sentences, batch_size=16)
            return ([r["score"] if r["label"].upper().startswith("POS") else -r["score"]
                     for r in results], "Hugging Face DistilBERT (SST-2)")
        except Exception as exc:
            log.info("Transformer sentiment unavailable (%s); using VADER.", exc)
    vader = _get_vader()
    return [vader.polarity_scores(s)["compound"] for s in sentences], "VADER (lexicon)"


@dataclass
class SentimentReport:
    label: str
    score: float                   # mean score, -1 (negative) .. +1 (positive)
    positive_share: float
    negative_share: float
    neutral_share: float
    most_positive: list[tuple[str, float]]
    most_negative: list[tuple[str, float]]
    engine: str
    n_sentences: int


def analyse_sentiment(text: str, max_sentences: int = 400) -> SentimentReport:
    sentences = split_sentences(text)[:max_sentences]
    if not sentences:
        return SentimentReport("Neutral", 0.0, 0, 0, 1, [], [], "n/a", 0)
    scores, engine = _score_sentences(sentences)
    arr = np.array(scores)
    # VADER is near 0 for neutral text; DistilBERT is always confident, so use a wider band.
    band = 0.05 if engine.startswith("VADER") else 0.6
    pos, neg = float((arr > band).mean()), float((arr < -band).mean())
    mean = float(arr.mean())
    label = "Positive" if mean > band / 2 else "Negative" if mean < -band / 2 else "Neutral / Mixed"
    order = np.argsort(arr)
    top_pos = [(sentences[i], float(arr[i])) for i in order[::-1][:3] if arr[i] > band]
    top_neg = [(sentences[i], float(arr[i])) for i in order[:3] if arr[i] < -band]
    return SentimentReport(label, mean, pos, neg, 1 - pos - neg, top_pos, top_neg, engine, len(sentences))


# ===========================================================================
# Keywords & document statistics
# ===========================================================================
def top_keywords(text: str, n: int = 10) -> list[str]:
    """Most distinctive terms in one document (TF-IDF across its paragraphs)."""
    paragraphs = [p for p in re.split(r"\n\s*\n|\n", text) if len(p.split()) > 3] or [text]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
    try:
        m = vec.fit_transform(paragraphs)
    except ValueError:
        return []
    scores = np.asarray(m.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    picked: list[str] = []
    for i in np.argsort(-scores):
        t = terms[i]
        if any(t in p or p in t for p in picked):  # skip overlaps like "leave" / "annual leave"
            continue
        picked.append(t)
        if len(picked) == n:
            break
    return picked


def document_stats(text: str, pages: int) -> dict:
    words = len(text.split())
    return {
        "pages": pages,
        "words": words,
        "sentences": len(split_sentences(text, min_words=1)),
        "reading_time_min": max(1, round(words / 230)),
    }
