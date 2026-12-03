"""Step 3: turn text into vectors.

Primary: a Hugging Face sentence-transformer (BERT-based) -> 384-dim vectors.
Fallback: TF-IDF + truncated SVD (Latent Semantic Analysis). It needs no
download, so the app still runs offline or on very small servers.
"""
from __future__ import annotations

import logging

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

log = logging.getLogger(__name__)


class TfidfLsaEmbeddings(Embeddings):
    """Offline embeddings. Must be fitted on the corpus before use."""

    needs_fit = True
    name = "TF-IDF + LSA (offline)"

    def __init__(self, max_dims: int = 256):
        self.max_dims = max_dims
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> "TfidfLsaEmbeddings":
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1
        )
        matrix = self.vectorizer.fit_transform(texts)
        n_comp = min(self.max_dims, matrix.shape[0] - 1, matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42) if n_comp >= 2 else None
        if self.svd is not None:
            self.svd.fit(matrix)
        return self

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if self.vectorizer is None:
            raise RuntimeError("TfidfLsaEmbeddings.fit() must be called first")
        m = self.vectorizer.transform(texts)
        vecs = self.svd.transform(m) if self.svd is not None else m.toarray()
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype("float32").tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


class NamedEmbeddings(Embeddings):
    """Wraps a LangChain embeddings model so the app can show its name.

    (LangChain's HuggingFaceEmbeddings does not allow extra attributes,
    so they live on this small wrapper instead.)
    """

    needs_fit = False

    def __init__(self, inner: Embeddings, name: str):
        self.inner = inner
        self.name = name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)


def _load_huggingface(model_name: str) -> Embeddings:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:  # older installs
        from langchain_community.embeddings import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},  # cosine similarity via inner product
    )
    emb.embed_query("warm-up")  # fail fast here if the model can't download
    return NamedEmbeddings(emb, f"Hugging Face: {model_name.split('/')[-1]}")


def get_embeddings(backend: str = config.EMBEDDING_BACKEND,
                   model_name: str = config.EMBEDDING_MODEL) -> Embeddings:
    if backend in ("auto", "huggingface"):
        try:
            return _load_huggingface(model_name)
        except Exception as exc:  # no internet, no torch, etc.
            if backend == "huggingface":
                raise
            log.warning("Hugging Face embeddings unavailable (%s); using TF-IDF + LSA.", exc)
    return TfidfLsaEmbeddings()