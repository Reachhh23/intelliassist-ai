"""Optional large language model (OpenAI or Gemini) through LangChain.

Without an API key the app still works in "Free / offline" mode: answers
and summaries are then extractive (picked from the documents themselves).
"""
from __future__ import annotations

from . import config

PROVIDERS = ("Free (offline)", "OpenAI", "Gemini")


class LLMError(RuntimeError):
    pass


def _temperature() -> dict:
    return {} if config.LLM_TEMPERATURE is None else {"temperature": config.LLM_TEMPERATURE}


def get_llm(provider: str, api_key: str | None, model: str | None = None):
    """Return a LangChain chat model, or None for the free offline mode."""
    if provider == "Free (offline)" or not provider:
        return None
    if not api_key:
        raise LLMError(f"Enter a {provider} API key in the sidebar, or switch to Free (offline).")

    if provider == "OpenAI":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise LLMError("Run: pip install langchain-openai") from e
        return ChatOpenAI(model=model or config.OPENAI_MODEL, api_key=api_key, **_temperature())

    if provider == "Gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:
            raise LLMError("Run: pip install langchain-google-genai") from e
        return ChatGoogleGenerativeAI(model=model or config.GEMINI_MODEL, google_api_key=api_key,
                                      **_temperature())

    raise LLMError(f"Unknown provider: {provider}")


def complete(llm, prompt) -> str:
    """Call the model and return plain text (works for str or message-list prompts)."""
    try:
        out = llm.invoke(prompt)
    except Exception as e:  # network, quota, bad key ...
        raise LLMError(f"The language model call failed: {e}") from e
    content = getattr(out, "content", out)
    if isinstance(content, list):  # some providers return content blocks
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part)
                          for part in content)
    return str(content).strip()
