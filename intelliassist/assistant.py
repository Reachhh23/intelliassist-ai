"""Step 4-5: the RAG chatbot.

ask() detects the intent of the message, then either
  * answers from retrieved chunks (Retrieval-Augmented Generation),
  * summarises the relevant document(s), or
  * runs sentiment analysis on them,
and always returns the sources it used so the UI can show citations.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .analysis import Intent, analyse_sentiment, detect_intent
from .knowledge_base import KnowledgeBase, SearchHit
from .llm import complete
from .loaders import split_sentences
from .summarizer import summarise

NOT_FOUND = ("I couldn't find anything about that in your documents. Try rephrasing, "
             "or check that the right files are selected in the sidebar.")

SYSTEM_PROMPT = """You are IntelliAssist, an assistant that answers ONLY from the user's documents.

Rules:
1. Use only the numbered context passages below. If they do not contain the answer, say:
   "I couldn't find that in your documents." Do not use outside knowledge.
2. Cite every fact with the passage number in square brackets, e.g. [1] or [2][3].
3. Be concise and well-structured. {style}

Context passages:
{context}"""

STYLE_BY_INTENT = {
    "compare": "Present the comparison as a short markdown table, then one summary sentence.",
    "list": "Answer as a bulleted or numbered list.",
    "define": "Start with a one-sentence definition, then add key details.",
    "question": "Answer directly in 1-3 short paragraphs.",
}

FOLLOW_UP_RE = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she)\b"
                          r"|^\s*(and|what about|how about)\b", re.I)


@dataclass
class Answer:
    text: str
    intent: Intent
    hits: list[SearchHit] = field(default_factory=list)
    engine: str = ""
    seconds: float = 0.0
    documents: list[str] = field(default_factory=list)  # docs used for summary/sentiment


class Assistant:
    def __init__(self, kb: KnowledgeBase, llm=None, llm_name: str = "",
                 top_k: int = config.TOP_K, search_mode: str = "hybrid"):
        self.kb, self.llm, self.top_k, self.search_mode = kb, llm, top_k, search_mode
        self.engine = llm_name if llm is not None else "Extractive (offline)"

    # ------------------------------------------------------------------ API
    def ask(self, question: str, history: list[dict] | None = None,
            sources: list[str] | None = None) -> Answer:
        t0 = time.perf_counter()
        history = history or []
        intent = detect_intent(question)

        if intent.name == "greeting":
            ans = Answer("Hi! Ask me anything about your uploaded documents - for example "
                         "*\"summarise the handbook\"* or *\"what is the late submission penalty?\"*",
                         intent)
        elif self.kb.is_empty():
            ans = Answer("Please upload a document (PDF, DOCX or TXT) first.", intent)
        elif intent.name == "summarise":
            ans = self._summarise(question, sources, intent)
        elif intent.name == "sentiment":
            ans = self._sentiment(question, sources, intent)
        else:
            ans = self._rag(question, history, sources, intent)

        ans.seconds = time.perf_counter() - t0
        ans.engine = ans.engine or self.engine
        return ans

    # ------------------------------------------------------------- helpers
    def _retrieval_query(self, question: str, history: list[dict]) -> str:
        """Short follow-ups ("what about its deadline?") borrow the previous question."""
        prev = [m["content"] for m in history if m["role"] == "user"]
        if prev and len(question.split()) <= 12 and FOLLOW_UP_RE.search(question):
            return f"{prev[-1]} {question}"
        return question

    def _target_documents(self, question: str, sources: list[str] | None) -> list[str]:
        """Which document(s) does a summary/sentiment request refer to?"""
        scope = sources or self.kb.sources
        q = question.lower()
        named = [s for s in scope
                 if Path(s).stem.lower().replace("_", " ").replace("-", " ") in q or s.lower() in q]
        if named:
            return named
        if len(scope) == 1:
            return scope
        # otherwise: the documents that best match the request
        hits = self.kb.search(question, k=3, mode="hybrid", sources=scope)
        best = list(dict.fromkeys(h.source for h in hits))[:1]
        if re.search(r"\b(all|every|each)\b", q):
            return scope
        return best or scope[:1]

    # ------------------------------------------------------------- features
    def _summarise(self, question, sources, intent) -> Answer:
        docs = self._target_documents(question, sources)
        parts = [f"**Summary of {d}**\n\n{summarise(self.kb.text_of(d), d, self.llm)}" for d in docs]
        return Answer("\n\n".join(parts), intent, documents=docs)

    def _sentiment(self, question, sources, intent) -> Answer:
        docs = self._target_documents(question, sources)
        out = []
        for d in docs:
            r = analyse_sentiment(self.kb.text_of(d))
            lines = [f"**Sentiment of {d}: {r.label}** (score {r.score:+.2f}, "
                     f"{r.positive_share:.0%} positive / {r.negative_share:.0%} negative / "
                     f"{r.neutral_share:.0%} neutral, {r.n_sentences} sentences, engine: {r.engine})"]
            if r.most_positive:
                lines.append("\nMost positive:\n" + "\n".join(f"- {s}" for s, _ in r.most_positive))
            if r.most_negative:
                lines.append("\nMost negative:\n" + "\n".join(f"- {s}" for s, _ in r.most_negative))
            out.append("\n".join(lines))
        return Answer("\n\n".join(out), intent, documents=docs, engine="Sentiment analysis")

    def _rag(self, question, history, sources, intent) -> Answer:
        query = self._retrieval_query(question, history)
        hits = self.kb.search(query, k=self.top_k, mode=self.search_mode, sources=sources)
        if not hits:
            return Answer(NOT_FOUND, intent)
        if self.llm is None:
            return Answer(self._extractive_answer(query, hits), intent, hits)

        context = "\n\n".join(f"[{i}] (from {h.label()})\n{self.kb.expanded_text(h)}"
                              for i, h in enumerate(hits, start=1))
        style = STYLE_BY_INTENT.get(intent.name, STYLE_BY_INTENT["question"])
        messages = [SystemMessage(SYSTEM_PROMPT.format(style=style, context=context))]
        for m in history[-2 * config.HISTORY_TURNS:]:
            messages.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
        messages.append(HumanMessage(question))
        return Answer(complete(self.llm, messages), intent, hits)

    def _extractive_answer(self, question: str, hits: list[SearchHit], n: int = 3) -> str:
        """Offline mode: return the sentences that best match the question, with citations."""
        candidates = []  # (sentence, passage number)
        seen = set()
        for i, h in enumerate(hits, start=1):
            for s in split_sentences(self.kb.expanded_text(h), min_words=6):
                if s not in seen:  # overlapping chunks repeat sentences
                    seen.add(s)
                    candidates.append((s, i))
        if not candidates:
            return NOT_FOUND
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        try:
            m = vec.fit_transform([question] + [c[0] for c in candidates])
        except ValueError:  # question made only of stop words
            return NOT_FOUND
        sims = (m[1:] @ m[0].T).toarray().ravel()
        # prefer sentences from higher-ranked passages when similarity ties
        sims = sims + np.array([0.02 * (len(hits) - c[1]) for c in candidates]) * (sims > 0)
        if sims.max() < 0.08:
            return NOT_FOUND
        best = [i for i in np.argsort(-sims)[:n] if sims[i] >= 0.5 * sims.max()]
        lines = [f"- {candidates[i][0]} [{candidates[i][1]}]" for i in best]
        return "Here is what your documents say:\n\n" + "\n".join(lines)
