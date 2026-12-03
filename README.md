# 📚 IntelliAssist AI — Smart Document AI Assistant

IntelliAssist AI is a chatbot that answers questions about **your own documents**. Upload PDFs, Word files or text notes and ask questions in plain English. It finds the most relevant passages using **embeddings and semantic search**, then answers with **Retrieval-Augmented Generation (RAG)**. Every answer shows the **source file and page** it came from.

> **Problem.** Students and businesses struggle to manage and search information across PDFs, notes and documents. General AI tools can be expensive and don't know the content of *your* files.
>
> **Solution.** A RAG chatbot that works **for free and fully offline** (extractive answers). With an OpenAI or Gemini API key, it switches to **generated answers** that still cite their sources.

---

## ✨ Features

| Feature | How it is implemented | Code |
|---|---|---|
| Document upload (PDF / DOCX / TXT / MD) | `pypdf` (page by page), `python-docx` (paragraphs **and tables**), UTF-8 text | `intelliassist/loaders.py` |
| Text preprocessing | Removes null bytes, re-joins hyphenated and broken PDF lines, collapses whitespace | `loaders.clean_text` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (800 chars, 120 overlap) | `loaders.chunk_documents` |
| Embeddings | Hugging Face **BERT-family** sentence-transformer `all-MiniLM-L6-v2` (384-dim). Offline fallback: **TF-IDF + LSA** | `intelliassist/embeddings.py` |
| Vector database | **FAISS** (cosine similarity via normalised inner product) through LangChain | `intelliassist/knowledge_base.py` |
| Semantic search | Semantic (FAISS), keyword (**TF-IDF**) or **hybrid** (Reciprocal Rank Fusion) | `KnowledgeBase.search` |
| AI chatbot with RAG | Retrieves top-k passages → numbered context → LLM prompt with citation rules and conversation history | `intelliassist/assistant.py` |
| Free / offline answers | Extractive QA: ranks sentences in the retrieved passages against the question | `Assistant._extractive_answer` |
| Text summarisation | LLM **map-reduce** summary, or **extractive** centroid-based summary offline | `intelliassist/summarizer.py` |
| Intent analysis | Classifies each message (question, summarise, compare, define, list, sentiment, greeting) and routes it to the right feature | `analysis.detect_intent` |
| Sentiment analysis | Hugging Face **DistilBERT (SST-2)**, falling back to **VADER**. Gives overall label, share of positive/negative sentences and the strongest sentences | `analysis.analyse_sentiment` |
| Source citation display | `[1]`, `[2]` markers in the answer plus an expandable list of file, page, relevance score and snippet | `app.py` |
| Conversation history | Kept per session and used for follow-up questions. Export as Markdown/JSON, restore from JSON | `app.py` (History tab) |
| Document insights | Pages, words, reading time, chunk count, key terms (TF-IDF) and sentiment chart | `app.py` (Insights tab) |
| Web interface | **Streamlit**: Chat · Summaries · Insights · Semantic search · History | `app.py` |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Upload PDF / DOCX / TXT] --> B[Extract text<br/>pypdf · python-docx]
    B --> C[Clean & chunk<br/>LangChain splitter]
    C --> D[Embeddings<br/>MiniLM BERT / TF-IDF+LSA]
    D --> E[(FAISS vector DB)]
    C --> F[(TF-IDF keyword index)]
    Q[User message] --> I{Intent detection}
    I -- question / compare / define / list --> R[Hybrid retrieval<br/>semantic + keyword, RRF]
    E --> R
    F --> R
    R --> G{LLM key?}
    G -- yes --> L[OpenAI / Gemini<br/>answer with citations]
    G -- no --> X[Extractive answer<br/>with citations]
    I -- summarise --> S[Summariser<br/>map-reduce / extractive]
    I -- sentiment --> T[Sentiment<br/>DistilBERT / VADER]
    L --> U[Streamlit UI<br/>answer + sources + history]
    X --> U
    S --> U
    T --> U
```

**RAG flow in short:** the question is embedded → the most similar chunks are retrieved from FAISS (and from the keyword index in hybrid mode) → those chunks are numbered and placed in the prompt → the LLM is told to answer *only* from them and cite `[n]` → the UI shows the answer with its sources.

---

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/intelliassist-ai.git
cd intelliassist-ai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # or requirements-lite.txt (no PyTorch)
streamlit run app.py
```

Open http://localhost:8501. Click **Load sample documents** in the sidebar, then try:

- *What is the late submission penalty?*
- *Summarise the remote work policy*
- *Compare symmetric and asymmetric encryption*
- *What is the sentiment of the customer feedback?*
- *How do I apply for special consideration?* → then follow up: *what is the deadline for it?*

### Using OpenAI or Gemini (optional)
Choose the provider in the sidebar and paste your API key. You can also put it in `.env` (see `.env.example`) or in `.streamlit/secrets.toml`. Defaults are `gpt-5.4-mini` and `gemini-3.5-flash-lite`. You can change them in the sidebar, or with `IA_OPENAI_MODEL` / `IA_GEMINI_MODEL`. Gemini has a free tier, which suits a student project.

> The first run downloads the embedding model (~90 MB) from Hugging Face. If that fails (no internet, or the lite install), the app falls back to TF-IDF + LSA and says so in the sidebar.

---

## 🧪 Testing & evaluation

```bash
pytest -q                                      # 20 unit tests
python evaluation/evaluate.py                  # free / offline mode
python evaluation/evaluate.py --provider Gemini   # needs GOOGLE_API_KEY
```

`evaluation/evaluate.py` runs 16 answerable questions plus 2 out-of-scope questions (`eval_questions.json`) in each search mode. It reports:

- **Hit@1 / Hit@k:** is the passage containing the answer ranked first / in the top k?
- **MRR:** mean reciprocal rank of the correct passage.
- **Answer accuracy:** does the final answer contain the expected fact?
- **Abstention:** does it say "not found" for questions the documents can't answer?
- **Latency:** seconds per question.

Results are saved to `evaluation/results/results.md` and `details.csv`. Baseline (offline mode, TF-IDF + LSA embeddings, 4 sample documents):

| Search mode | Hit@1 | Hit@4 | MRR | Answer accuracy | Abstention | Avg latency |
|---|---|---|---|---|---|---|
| hybrid | 100% | 100% | 1.00 | 88% | 2/2 | 0.003 s |
| semantic | 100% | 100% | 1.00 | 88% | 2/2 | 0.003 s |
| keyword | 100% | 100% | 1.00 | 88% | 2/2 | 0.002 s |

The two misses show the limits of word matching. *"How long do I have to **apply**…"* doesn't match the sentence about **applications** being lodged within 5 working days. The question about the *integrity* part of the CIA triad picks a general sentence instead of the definition. Run the evaluation again with BERT embeddings and an LLM to measure the improvement. Add harder or larger documents to make the retrieval comparison more meaningful.

---

## ☁️ Deployment

**Streamlit Community Cloud:** push the repo to GitHub, then create a new app at share.streamlit.io with `app.py` as the entry point. Add `OPENAI_API_KEY` / `GOOGLE_API_KEY` under *Settings → Secrets*. If the build is too large or runs out of memory, rename `requirements-lite.txt` to `requirements.txt`.

**Render:** `render.yaml` is included. Create a new *Blueprint* from the repo. It uses the lite requirements, so it fits the 512 MB free tier.

---

## 📁 Project structure

```
intelliassist-ai/
├── app.py                      # Streamlit web interface
├── intelliassist/
│   ├── config.py               # settings (env-overridable)
│   ├── loaders.py              # extract, clean, chunk
│   ├── embeddings.py           # Hugging Face / TF-IDF+LSA embeddings
│   ├── knowledge_base.py       # FAISS + TF-IDF indexes, hybrid search
│   ├── assistant.py            # intent routing + RAG chatbot
│   ├── summarizer.py           # map-reduce / extractive summaries
│   ├── analysis.py             # intent, sentiment, keywords, stats
│   └── llm.py                  # OpenAI / Gemini via LangChain
├── evaluation/                 # evaluate.py, question set, results
├── sample_docs/                # demo PDF, DOCX, TXT files
├── scripts/make_sample_docs.py # regenerates the sample PDF/DOCX
├── tests/test_pipeline.py      # pytest suite
├── requirements.txt / requirements-lite.txt
└── render.yaml, .streamlit/, .env.example
```

## ✅ Implementation steps → where they are

1. **Collect sample documents:** `sample_docs/` (student handbook PDF, remote-work policy DOCX, cyber-security lecture notes, customer feedback)
2. **Extract and preprocess text:** `loaders.py`
3. **Generate embeddings and store in a vector DB:** `embeddings.py`, `knowledge_base.py` (FAISS)
4. **Build the RAG pipeline with LangChain:** `assistant.py`, `llm.py`
5. **Chatbot and summarisation:** `assistant.py`, `summarizer.py`, `analysis.py`
6. **Streamlit UI:** `app.py`
7. **Deploy and test:** `tests/`, `evaluation/`, `render.yaml`

## ⚠️ Limitations & future work
- Scanned (image-only) PDFs need OCR first, e.g. Tesseract.
- Documents are stored in memory for each browser session. Add a persistent store (ChromaDB on disk) for multi-user use.
- Offline extractive answers can only quote sentences; they can't combine facts the way an LLM can.
- Intent detection is rule-based (transparent and fast). A fine-tuned classifier or LLM-based routing would handle unusual phrasing better.
- Possible additions: OCR, multilingual embeddings, re-ranking with a cross-encoder, user accounts.

## 🔐 Privacy
In **Free (offline)** mode, documents never leave the server. With OpenAI or Gemini, chat questions send only your question, recent chat turns and the few retrieved passages to the provider. **Summaries send the whole document**, so use Free mode for confidential files. Embeddings and sentiment always run locally. API keys are read from secrets/environment and are never logged.
