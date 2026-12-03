"""IntelliAssist AI - Smart Document AI Assistant (Streamlit web interface).

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

try:  # read API keys / settings from a local .env file if present
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from intelliassist import __version__, config
from intelliassist.analysis import analyse_sentiment, document_stats, top_keywords
from intelliassist.assistant import Assistant
from intelliassist.embeddings import TfidfLsaEmbeddings, get_embeddings
from intelliassist.knowledge_base import SEARCH_MODES, KnowledgeBase
from intelliassist.llm import PROVIDERS, LLMError, get_llm
from intelliassist.summarizer import LENGTHS, summarise

SAMPLE_DIR = Path(__file__).parent / "sample_docs"

st.set_page_config(page_title="IntelliAssist AI", page_icon="📚", layout="wide")


# ---------------------------------------------------------------------------
# Session state & cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def shared_hf_embeddings():
    """The Hugging Face model is stateless, so one copy is shared by all users."""
    emb = get_embeddings(config.EMBEDDING_BACKEND)
    return None if isinstance(emb, TfidfLsaEmbeddings) else emb


def init_state():
    ss = st.session_state
    if "kb" not in ss:
        # TF-IDF fallback is fitted per corpus, so each user gets their own instance
        ss.kb = KnowledgeBase(shared_hf_embeddings() or TfidfLsaEmbeddings())
    ss.setdefault("messages", [])          # chat history: {"role", "content", "meta"}
    ss.setdefault("indexed", set())         # (filename, size) already processed
    ss.setdefault("summaries", {})          # cache: (doc, length, engine) -> text


def secret(name: str) -> str:
    try:
        return st.secrets.get(name, "") or os.getenv(name, "")
    except Exception:
        return os.getenv(name, "")


init_state()
kb: KnowledgeBase = st.session_state.kb


# ---------------------------------------------------------------------------
# Sidebar: AI engine, documents, retrieval settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 IntelliAssist AI")
    st.caption(f"Smart Document AI Assistant · v{__version__}")

    st.subheader("1. Documents")
    uploads = st.file_uploader("Upload PDF, DOCX or TXT", type=list(config.SUPPORTED_TYPES),
                               accept_multiple_files=True)
    for f in uploads or []:
        key = (f.name, f.size)
        if key in st.session_state.indexed:
            continue
        with st.spinner(f"Reading and indexing {f.name}..."):
            try:
                n = kb.add_file(f.name, f.getvalue())
                st.session_state.indexed.add(key)
                st.toast(f"Indexed {f.name} ({n} chunks)", icon="✅")
            except Exception as e:
                st.error(f"{f.name}: {e}")

    if st.button("Load sample documents", use_container_width=True):
        with st.spinner("Indexing sample documents..."):
            for p in sorted(SAMPLE_DIR.glob("*.*")):
                if p.suffix.lstrip(".") in config.SUPPORTED_TYPES:
                    kb.add_file(p.name, p.read_bytes())
        st.rerun()

    if kb.sources:
        scope = st.multiselect("Search in", kb.sources, default=kb.sources,
                               help="Limit answers to the selected documents.")
        c1, c2 = st.columns(2)
        to_remove = c1.selectbox("Remove", ["-"] + kb.sources, label_visibility="collapsed")
        if c2.button("Remove", use_container_width=True, disabled=to_remove == "-"):
            kb.remove(to_remove)
            st.session_state.indexed = {k for k in st.session_state.indexed if k[0] != to_remove}
            st.rerun()
        st.caption(f"{len(kb.sources)} document(s) · {len(kb.chunks)} chunks · "
                   f"embeddings: {getattr(kb.embeddings, 'name', 'custom')}")
    else:
        scope = []
        st.info("No documents yet. Upload files or load the samples.")

    st.subheader("2. AI engine")
    provider = st.radio("Answer generation", PROVIDERS, horizontal=False,
                        help="Free mode quotes the most relevant sentences from your files. "
                             "OpenAI/Gemini write full answers from the retrieved passages.")
    llm, llm_error = None, None
    if provider != "Free (offline)":
        env_name = "OPENAI_API_KEY" if provider == "OpenAI" else "GOOGLE_API_KEY"
        api_key = st.text_input(f"{provider} API key", value=secret(env_name), type="password")
        default_model = config.OPENAI_MODEL if provider == "OpenAI" else config.GEMINI_MODEL
        model = st.text_input("Model", value=default_model)
        try:
            llm = get_llm(provider, api_key, model)
        except LLMError as e:
            llm_error = str(e)
            st.warning(llm_error)

    st.subheader("3. Retrieval")
    search_mode = st.selectbox("Search mode", SEARCH_MODES,
                               help="Hybrid combines semantic (embeddings) and keyword (TF-IDF) search.")
    top_k = st.slider("Passages per answer (top-k)", 1, 10, config.TOP_K)

engine_name = f"{provider} · {llm.model_name if hasattr(llm, 'model_name') else getattr(llm, 'model', '')}" \
    if llm is not None else "Extractive (offline)"
assistant = Assistant(kb, llm, engine_name, top_k=top_k, search_mode=search_mode)


# ---------------------------------------------------------------------------
# Helpers for rendering
# ---------------------------------------------------------------------------
def highlight(text: str, query: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9$%]{3,}", query)]
    for w in sorted(set(words), key=len, reverse=True):
        text = re.sub(rf"(?i)\b({re.escape(w)})\b", r"**\1**", text)
    return text


def render_meta(meta: dict):
    if not meta:
        return
    bits = [f"intent: `{meta['intent']}`", f"engine: {meta['engine']}", f"{meta['seconds']:.2f}s"]
    st.caption(" · ".join(bits))
    if meta.get("sources"):
        with st.expander(f"Sources ({len(meta['sources'])})"):
            for s in meta["sources"]:
                scores = [f"{name} match {s[name]:.2f}" for name in ("semantic", "keyword")
                          if s.get(name) is not None]
                st.markdown(f"**[{s['n']}] {s['label']}** — " + (" · ".join(scores) or f"score {s['score']:.3f}"))
                st.caption(s["snippet"])
    elif meta.get("documents"):
        st.caption("Based on: " + ", ".join(meta["documents"]))


def history_markdown() -> str:
    lines = [f"# IntelliAssist AI conversation - {datetime.now():%Y-%m-%d %H:%M}\n"]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "IntelliAssist"
        lines.append(f"**{who}:** {m['content']}\n")
        for s in (m.get("meta") or {}).get("sources", []):
            lines.append(f"> [{s['n']}] {s['label']}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.header("IntelliAssist AI")
st.caption("Upload documents, then ask questions, get summaries and explore insights. "
           "Every answer shows the passages it came from.")

tab_chat, tab_sum, tab_ins, tab_search, tab_hist = st.tabs(
    ["💬 Chat", "📝 Summaries", "📊 Insights", "🔎 Semantic search", "🕑 History"])

# ---- Chat -------------------------------------------------------------------
with tab_chat:
    if not st.session_state.messages:
        st.markdown("**Try asking:** *What is the late submission penalty?* · "
                    "*Summarise the remote work policy* · "
                    "*Compare symmetric and asymmetric encryption* · "
                    "*What is the sentiment of the customer feedback?*")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_meta(m.get("meta"))

    question = st.chat_input("Ask a question about your documents...")
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with tab_chat:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    ans = assistant.ask(question, history, sources=scope or None)
                    meta = {
                        "intent": ans.intent.name, "engine": ans.engine, "seconds": ans.seconds,
                        "documents": ans.documents,
                        "sources": [{"n": i, "label": h.label(), "score": h.score,
                                     "semantic": h.semantic, "keyword": h.keyword,
                                     "snippet": h.doc.page_content[:400]}
                                    for i, h in enumerate(ans.hits, start=1)],
                    }
                    text = ans.text
                except LLMError as e:
                    text, meta = f"⚠️ {e}", {}
            st.markdown(text)
            render_meta(meta)
    st.session_state.messages.append({"role": "assistant", "content": text, "meta": meta})

# ---- Summaries --------------------------------------------------------------
with tab_sum:
    if not kb.sources:
        st.info("Upload a document to summarise it.")
    else:
        c1, c2 = st.columns([3, 2])
        doc = c1.selectbox("Document", kb.sources, key="sum_doc")
        length = c2.radio("Length", list(LENGTHS), index=1, horizontal=True)
        cache_key = (doc, length, engine_name)
        if st.button("Summarise", type="primary"):
            with st.spinner("Summarising..."):
                try:
                    st.session_state.summaries[cache_key] = summarise(kb.text_of(doc), doc, llm, length)
                except LLMError as e:
                    st.error(str(e))
        if cache_key in st.session_state.summaries:
            st.markdown(st.session_state.summaries[cache_key])
            st.caption(f"Engine: {engine_name}")
            st.download_button("Download summary", st.session_state.summaries[cache_key],
                               file_name=f"{Path(doc).stem}_summary.md")

# ---- Insights ---------------------------------------------------------------
with tab_ins:
    if not kb.sources:
        st.info("Upload a document to see insights.")
    else:
        doc = st.selectbox("Document", kb.sources, key="ins_doc")
        text = kb.text_of(doc)
        stats = document_stats(text, len(kb.pages[doc]))
        n_chunks = sum(1 for c in kb.chunks if c.metadata["source"] == doc)
        m = st.columns(5)
        m[0].metric("Pages", stats["pages"] if doc.lower().endswith(".pdf") else "–")
        m[1].metric("Words", f"{stats['words']:,}")
        m[2].metric("Sentences", stats["sentences"])
        m[3].metric("Reading time", f"{stats['reading_time_min']} min")
        m[4].metric("Chunks indexed", n_chunks)

        st.markdown("**Key terms:** " + " · ".join(f"`{k}`" for k in top_keywords(text, 12)))

        st.subheader("Sentiment")
        with st.spinner("Analysing sentiment..."):
            r = analyse_sentiment(text)
        c1, c2 = st.columns([1, 2])
        c1.metric("Overall", r.label, f"{r.score:+.2f}")
        c1.caption(f"{r.n_sentences} sentences · {r.engine}")
        c2.bar_chart(pd.DataFrame({"share": [r.positive_share, r.neutral_share, r.negative_share]},
                                  index=["Positive", "Neutral", "Negative"]), horizontal=True)
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Most positive sentences**")
            for s, sc in r.most_positive or [("None found", 0)]:
                st.markdown(f"- {s}" + (f" `({sc:+.2f})`" if sc else ""))
        with c4:
            st.markdown("**Most negative sentences**")
            for s, sc in r.most_negative or [("None found", 0)]:
                st.markdown(f"- {s}" + (f" `({sc:+.2f})`" if sc else ""))

# ---- Semantic search ---------------------------------------------------------
with tab_search:
    if not kb.sources:
        st.info("Upload a document to search it.")
    else:
        q = st.text_input("Search query", placeholder="e.g. password storage")
        c1, c2 = st.columns(2)
        mode = c1.selectbox("Mode", SEARCH_MODES, key="search_mode_tab")
        k = c2.slider("Results", 1, 15, 5, key="search_k")
        if q:
            hits = kb.search(q, k=k, mode=mode, sources=scope or None)
            if not hits:
                st.warning("No matches.")
            for i, h in enumerate(hits, start=1):
                parts = [f"score {h.score:.3f}"]
                if h.semantic is not None:
                    parts.append(f"semantic {h.semantic:.3f}")
                if h.keyword is not None:
                    parts.append(f"keyword {h.keyword:.3f}")
                with st.container(border=True):
                    st.markdown(f"**{i}. {h.label()}** · " + " · ".join(parts))
                    st.markdown(highlight(h.doc.page_content, q))

# ---- History -----------------------------------------------------------------
with tab_hist:
    msgs = st.session_state.messages
    st.write(f"{len([m for m in msgs if m['role'] == 'user'])} question(s) in this session.")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download as Markdown", history_markdown(),
                       file_name="intelliassist_chat.md", disabled=not msgs)
    c2.download_button("Download as JSON", json.dumps(msgs, indent=2),
                       file_name="intelliassist_chat.json", disabled=not msgs)
    if c3.button("Clear conversation", disabled=not msgs):
        st.session_state.messages = []
        st.rerun()
    restored = st.file_uploader("Restore a saved conversation (JSON)", type=["json"], key="restore")
    if restored is not None and st.button("Restore"):
        try:
            data = json.loads(restored.getvalue())
            assert isinstance(data, list) and all("role" in m and "content" in m for m in data)
            st.session_state.messages = data
            st.rerun()
        except Exception:
            st.error("That file is not a valid IntelliAssist conversation export.")
    for m in msgs:
        who = "🧑 You" if m["role"] == "user" else "🤖 IntelliAssist"
        st.markdown(f"**{who}:** {m['content']}")
