"""Run with:  pytest -q"""
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelliassist.analysis import analyse_sentiment, detect_intent, top_keywords  # noqa: E402
from intelliassist.assistant import NOT_FOUND, Assistant  # noqa: E402
from intelliassist.embeddings import TfidfLsaEmbeddings  # noqa: E402
from intelliassist.knowledge_base import KnowledgeBase  # noqa: E402
from intelliassist.loaders import clean_text, load_file  # noqa: E402

SAMPLES = ROOT / "sample_docs"


@pytest.fixture(scope="module")
def kb():
    base = KnowledgeBase(TfidfLsaEmbeddings())
    for p in sorted(SAMPLES.glob("*.*")):
        base.add_file(p.name, p.read_bytes())
    return base


def test_loads_all_formats(kb):
    assert set(kb.sources) == {"student_handbook.pdf", "remote_work_policy.docx",
                               "intro_to_cybersecurity_notes.txt", "customer_feedback.txt"}
    assert kb.pages["student_handbook.pdf"][1].metadata["page"] == 2
    assert "$500" in kb.text_of("remote_work_policy.docx")  # DOCX tables are extracted


def test_unsupported_and_empty_files():
    with pytest.raises(ValueError):
        load_file("image.png", b"...")
    with pytest.raises(ValueError):
        load_file("empty.txt", b"   ")


def test_clean_text_joins_broken_lines():
    assert clean_text("a penalty of\nten per cent") == "a penalty of ten per cent"


@pytest.mark.parametrize("mode", ["semantic", "keyword", "hybrid"])
def test_search_finds_right_document(kb, mode):
    hits = kb.search("home office equipment allowance", k=3, mode=mode)
    assert hits and hits[0].source == "remote_work_policy.docx"


def test_search_respects_document_filter(kb):
    hits = kb.search("security", k=5, sources=["intro_to_cybersecurity_notes.txt"])
    assert {h.source for h in hits} == {"intro_to_cybersecurity_notes.txt"}


def test_extractive_answer_with_citation(kb):
    ans = Assistant(kb).ask("What is the late submission penalty?")
    assert "10%" in ans.text and "[1]" in ans.text
    assert ans.hits[0].source == "student_handbook.pdf"


def test_out_of_scope_question(kb):
    assert Assistant(kb).ask("Who won the 2022 World Cup?").text == NOT_FOUND


def test_llm_path_gets_context_and_history(kb):
    fake = FakeListChatModel(responses=["Up to 3 days per week [1]."])
    bot = Assistant(kb, fake, "fake")
    history = [{"role": "user", "content": "Tell me about remote work"},
               {"role": "assistant", "content": "Sure."}]
    ans = bot.ask("How many days can I work remotely?", history)
    assert ans.text == "Up to 3 days per week [1]." and ans.hits


def test_removing_a_document(kb):
    data = (SAMPLES / "customer_feedback.txt").read_bytes()
    kb.remove("customer_feedback.txt")
    assert "customer_feedback.txt" not in kb.sources
    assert all(c.metadata["source"] != "customer_feedback.txt" for c in kb.chunks)
    kb.add_file("customer_feedback.txt", data)


@pytest.mark.parametrize("text,intent", [
    ("hello", "greeting"),
    ("Summarise the student handbook", "summarise"),
    ("Compare AES and RSA", "compare"),
    ("What is the sentiment of the reviews?", "sentiment"),
    ("What is a hash function?", "define"),
    ("List the security requirements", "list"),
    ("When does the library close?", "question"),
])
def test_intent_detection(text, intent):
    assert detect_intent(text).name == intent


def test_summary_and_sentiment_routing(kb):
    bot = Assistant(kb)
    s = bot.ask("summarise the remote work policy")
    assert s.documents == ["remote_work_policy.docx"] and s.text.startswith("**Summary")
    r = bot.ask("what is the sentiment of the customer feedback?")
    assert r.documents == ["customer_feedback.txt"] and "Sentiment" in r.text


def test_sentiment_and_keywords():
    assert analyse_sentiment("I love this. It is excellent and wonderful.").label == "Positive"
    assert analyse_sentiment("This is terrible. I hate it and it is broken.").label == "Negative"
    assert "encryption" in " ".join(top_keywords(
        (SAMPLES / "intro_to_cybersecurity_notes.txt").read_text(encoding="utf-8")))
