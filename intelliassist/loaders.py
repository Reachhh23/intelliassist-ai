"""Step 1-2 of the pipeline: extract text from uploaded files, clean it, chunk it."""
from __future__ import annotations

import io
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------
def _read_pdf(data: bytes, name: str) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(Document(page_content=text, metadata={"source": name, "page": i}))
    return pages


def _read_docx(data: bytes, name: str) -> list[Document]:
    import docx

    doc = docx.Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    # Tables often hold important content (e.g. fee tables), so keep them too.
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [Document(page_content="\n".join(parts), metadata={"source": name, "page": None})]


def _read_txt(data: bytes, name: str) -> list[Document]:
    text = data.decode("utf-8", errors="replace")
    return [Document(page_content=text, metadata={"source": name, "page": None})]


READERS = {"pdf": _read_pdf, "docx": _read_docx, "txt": _read_txt, "md": _read_txt}


def clean_text(text: str) -> str:
    """Light preprocessing that keeps meaning but removes extraction noise."""
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # re-join hyphenated line breaks
    text = re.sub(r"[ \t ]+", " ", text)            # collapse spaces/tabs
    text = re.sub(r" *\n *", "\n", text)
    # PDFs break lines mid-sentence: join a line break followed by a lowercase word
    text = re.sub(r"(?<![.!?:|\n])\n(?=[a-z0-9(,;])", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)               # max one blank line
    return text.strip()


def load_file(name: str, data: bytes) -> list[Document]:
    """Return one cleaned Document per page (PDF) or per file (DOCX/TXT)."""
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in READERS:
        raise ValueError(f"Unsupported file type '.{ext}'. Use: {', '.join(config.SUPPORTED_TYPES)}")
    docs = READERS[ext](data, name)
    for d in docs:
        d.page_content = clean_text(d.page_content)
    docs = [d for d in docs if d.page_content]
    if not docs:
        raise ValueError(
            f"No text could be extracted from '{name}'. If it is a scanned PDF, run OCR first."
        )
    return docs


def load_path(path: str | Path) -> list[Document]:
    path = Path(path)
    return load_file(path.name, path.read_bytes())


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_documents(
    docs: list[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split pages into overlapping chunks so each fits comfortably in a prompt."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    counters: dict[str, int] = {}
    for c in chunks:
        src = c.metadata["source"]
        counters[src] = counters.get(src, 0) + 1
        c.metadata["chunk_id"] = f"{src}#{counters[src]}"
    return chunks


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(“])|\n+")


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    sents = [s.strip(" -•*\t") for s in SENTENCE_RE.split(text)]
    return [s for s in sents if len(s.split()) >= min_words]
