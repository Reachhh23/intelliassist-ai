"""Text summarisation.

* With an LLM: map-reduce (summarise batches of chunks, then combine).
* Without an LLM: extractive summary - pick the sentences most similar to
  the document's overall TF-IDF "centroid", keep them in original order.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .llm import complete
from .loaders import split_sentences

LENGTHS = {"Short": 3, "Medium": 6, "Detailed": 10}  # sentences / bullet points


def extractive_summary(text: str, n_sentences: int = 5) -> list[str]:
    sentences = list(dict.fromkeys(split_sentences(text, min_words=6)))  # dedupe, keep order
    if len(sentences) <= n_sentences:
        return sentences
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    m = vec.fit_transform(sentences)
    centroid = np.asarray(m.mean(axis=0))
    sim = (m @ centroid.T).ravel()
    # small bonus for early sentences - intros usually state the main point
    position = 1.0 - np.arange(len(sentences)) / len(sentences)
    score = sim / (sim.max() or 1) + 0.15 * position
    picked = sorted(np.argsort(-score)[:n_sentences])
    return [sentences[i] for i in picked]


MAP_PROMPT = """Summarise the following part of the document "{source}" in at most 5 bullet points.
Keep concrete facts: names, numbers, dates, deadlines and requirements.

{text}"""

REDUCE_PROMPT = """Below are partial summaries of the document "{source}".
Write one final summary as {n} concise bullet points, most important first.
Start with a one-sentence overview of what the document is about.
Do not invent anything that is not in the partial summaries.

{text}"""


def llm_summary(llm, source: str, text: str, n_points: int = 5, batch_chars: int = 12000) -> str:
    batches, current = [], ""
    for para in text.split("\n"):
        if len(current) + len(para) > batch_chars and current:
            batches.append(current)
            current = ""
        current += para + "\n"
    if current.strip():
        batches.append(current)

    if len(batches) == 1:
        return complete(llm, REDUCE_PROMPT.format(source=source, n=n_points, text=batches[0]))
    partials = [complete(llm, MAP_PROMPT.format(source=source, text=b)) for b in batches]
    return complete(llm, REDUCE_PROMPT.format(source=source, n=n_points, text="\n\n".join(partials)))


def summarise(text: str, source: str, llm=None, length: str = "Medium") -> str:
    n = LENGTHS.get(length, 6)
    if llm is not None:
        return llm_summary(llm, source, text, n)
    sents = extractive_summary(text, n)
    return "\n".join(f"- {s}" for s in sents) if sents else "_Not enough text to summarise._"
