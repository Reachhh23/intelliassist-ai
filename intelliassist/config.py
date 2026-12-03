"""Central settings for IntelliAssist AI.

Every value can be overridden with an environment variable (or a
Streamlit secret of the same name), so nothing needs editing in code.
"""
import os


def _get(name: str, default: str) -> str:
    return os.getenv(name, default)


# --- Chunking ---------------------------------------------------------------
CHUNK_SIZE = int(_get("IA_CHUNK_SIZE", "800"))          # characters per chunk
CHUNK_OVERLAP = int(_get("IA_CHUNK_OVERLAP", "120"))    # overlap between chunks

# --- Embeddings ---------------------------------------------------------------
# A small BERT-family sentence-transformer: fast on CPU, 384-dim vectors.
EMBEDDING_MODEL = _get("IA_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# "auto" = try Hugging Face, fall back to TF-IDF/LSA if it can't load.
# "huggingface" = must use Hugging Face.  "tfidf" = offline only.
EMBEDDING_BACKEND = _get("IA_EMBEDDING_BACKEND", "auto")

# --- Retrieval ----------------------------------------------------------------
TOP_K = int(_get("IA_TOP_K", "4"))
RRF_K = 60  # constant used by Reciprocal Rank Fusion in hybrid search

# --- LLM ------------------------------------------------------------------------
OPENAI_MODEL = _get("IA_OPENAI_MODEL", "gpt-5.4-mini")
GEMINI_MODEL = _get("IA_GEMINI_MODEL", "gemini-3.5-flash-lite")
# Newer reasoning models only accept their default temperature, so it is only
# sent when you set IA_LLM_TEMPERATURE yourself.
_temp = _get("IA_LLM_TEMPERATURE", "")
LLM_TEMPERATURE = float(_temp) if _temp else None
HISTORY_TURNS = 3  # previous Q&A pairs passed to the LLM

# --- Sentiment ------------------------------------------------------------------
SENTIMENT_MODEL = _get(
    "IA_SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english"
)
# "auto" = try the Hugging Face model, fall back to VADER.  "vader" = VADER only.
SENTIMENT_BACKEND = _get("IA_SENTIMENT_BACKEND", "auto")

SUPPORTED_TYPES = ("pdf", "txt", "docx", "md")
