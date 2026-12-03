"""Step 3-4: the vector store plus semantic, keyword and hybrid search.

* Semantic search: FAISS index over the embeddings (cosine similarity).
* Keyword search: TF-IDF over the same chunks (good for names, codes, numbers).
* Hybrid search: the two rankings merged with Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .loaders import chunk_documents, load_file

SEARCH_MODES = ("hybrid", "semantic", "keyword")


@dataclass
class SearchHit:
    doc: Document
    score: float               # final score used for ranking
    semantic: float | None = None
    keyword: float | None = None

    @property
    def source(self) -> str:
        return self.doc.metadata.get("source", "?")

    @property
    def page(self):
        return self.doc.metadata.get("page")

    def label(self) -> str:
        return f"{self.source}, p. {self.page}" if self.page else self.source


@dataclass
class KnowledgeBase:
    embeddings: Embeddings
    pages: dict[str, list[Document]] = field(default_factory=dict)  # source -> page docs
    chunks: list[Document] = field(default_factory=list)
    _faiss: FAISS | None = None
    _tfidf: TfidfVectorizer | None = None
    _tfidf_matrix = None

    # ------------------------------------------------------------- building
    def add_file(self, name: str, data: bytes) -> int:
        """Extract, clean, chunk and index one file. Returns number of chunks added."""
        if name in self.pages:
            self.remove(name)
        pages = load_file(name, data)
        new_chunks = chunk_documents(pages)
        self.pages[name] = pages
        self.chunks.extend(new_chunks)
        self._index(new_chunks)
        return len(new_chunks)

    def remove(self, name: str) -> None:
        self.pages.pop(name, None)
        self.chunks = [c for c in self.chunks if c.metadata["source"] != name]
        self._rebuild()

    def clear(self) -> None:
        self.pages.clear()
        self.chunks.clear()
        self._faiss = self._tfidf = self._tfidf_matrix = None

    def _index(self, new_chunks: list[Document]) -> None:
        needs_fit = getattr(self.embeddings, "needs_fit", False)
        if needs_fit or self._faiss is None:
            self._rebuild()  # offline embeddings must be refitted on the whole corpus
        else:
            self._faiss.add_documents(new_chunks)
            self._build_keyword_index()

    def _rebuild(self) -> None:
        if not self.chunks:
            self._faiss = self._tfidf = self._tfidf_matrix = None
            return
        if getattr(self.embeddings, "needs_fit", False):
            self.embeddings.fit([c.page_content for c in self.chunks])  # type: ignore[attr-defined]
        self._faiss = FAISS.from_documents(
            self.chunks, self.embeddings, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
        )
        self._build_keyword_index()

    def _build_keyword_index(self) -> None:
        self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._tfidf_matrix = self._tfidf.fit_transform([c.page_content for c in self.chunks])

    # ------------------------------------------------------------- info
    @property
    def sources(self) -> list[str]:
        return list(self.pages)

    def text_of(self, source: str) -> str:
        return "\n\n".join(p.page_content for p in self.pages.get(source, []))

    def is_empty(self) -> bool:
        return not self.chunks

    def expanded_text(self, hit: SearchHit) -> str:
        """The chunk widened to whole sentences, so answers never start or end mid-sentence."""
        chunk = hit.doc.page_content
        page_no = hit.page
        for page in self.pages.get(hit.source, []):
            if page.metadata.get("page") != page_no:
                continue
            text = page.page_content
            start = text.find(chunk[:80])
            if start < 0:
                return chunk
            end = start + len(chunk)
            while start > 0 and text[start - 1] not in ".!?\n":
                start -= 1
            while end < len(text) and text[end - 1] not in ".!?\n":
                end += 1
            return text[start:end].strip()
        return chunk

    # ------------------------------------------------------------- search
    def _semantic(self, query: str, n: int) -> list[tuple[Document, float]]:
        if self._faiss is None:
            return []
        return self._faiss.similarity_search_with_score(query, k=min(n, len(self.chunks)))

    def _keyword(self, query: str, n: int) -> list[tuple[Document, float]]:
        if self._tfidf is None:
            return []
        q = self._tfidf.transform([query])
        scores = (self._tfidf_matrix @ q.T).toarray().ravel()
        order = np.argsort(-scores)[:n]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def search(self, query: str, k: int = config.TOP_K, mode: str = "hybrid",
               sources: list[str] | None = None) -> list[SearchHit]:
        if self.is_empty():
            return []
        pool = max(k * 5, 20)
        allowed = set(sources) if sources else None

        def keep(results):
            return [(d, s) for d, s in results if allowed is None or d.metadata["source"] in allowed]

        sem = keep(self._semantic(query, pool)) if mode in ("semantic", "hybrid") else []
        kw = keep(self._keyword(query, pool)) if mode in ("keyword", "hybrid") else []

        if mode == "semantic":
            return [SearchHit(d, float(s), semantic=float(s)) for d, s in sem[:k]]
        if mode == "keyword":
            return [SearchHit(d, s, keyword=s) for d, s in kw[:k]]

        # Hybrid: Reciprocal Rank Fusion -> score = sum(1 / (RRF_K + rank))
        merged: dict[str, SearchHit] = {}
        for rank, (d, s) in enumerate(sem, start=1):
            hit = merged.setdefault(d.metadata["chunk_id"], SearchHit(d, 0.0))
            hit.semantic = float(s)
            hit.score += 1.0 / (config.RRF_K + rank)
        for rank, (d, s) in enumerate(kw, start=1):
            hit = merged.setdefault(d.metadata["chunk_id"], SearchHit(d, 0.0))
            hit.keyword = s
            hit.score += 1.0 / (config.RRF_K + rank)
        return sorted(merged.values(), key=lambda h: h.score, reverse=True)[:k]
