"""General chat (Phase 5 — general chat + saved sessions).

The router used to force EVERY question that was not about a document
into the web-research report template, so "how many agents do u have"
came back as a restaurant/business report with every section
"Not found". General questions now get a direct, conversational LLM
answer — ChatGPT-style — with no report template.

Web search is used ONLY when the question needs fresh/current
information. The LLM decides (``needs_web_search``); when it says
yes, ``search_web`` runs first and its results are passed to the
answer as context with links. Nothing here writes a research report.
"""
import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional

from app.config import settings
from app.llm import llm_client
from app.tools.web_search import search_web

logger = logging.getLogger(__name__)

GENERAL_CHAT_SYSTEM_PROMPT = (
    "You are DocuMind's main assistant — a friendly, helpful AI chat "
    "assistant. Answer the user's question directly and conversationally, "
    "in the same language the user writes in (English or Roman Urdu). "
    "Keep answers short and useful; use a list only when it helps.\n\n"
    "About DocuMind (answer from this, do not invent more): DocuMind has "
    "ONE main agent that routes each question to a specialist — document "
    "Q&A (answers from uploaded PDFs with citations), document summaries, "
    "web research, and document comparison. "
    "Document answers are fact-checked against the document before they "
    "are shown. You are the general-chat side of that main agent.\n\n"
    "Rules: never claim to know the contents of a document the user has "
    "not uploaded, and never invent facts, numbers, dates or links. If "
    "web search results are given, use them and include their links; "
    "if they do not cover the question, say so plainly."
)

SEARCH_DECISION_SYSTEM_PROMPT = (
    "You decide whether a user's question needs current information "
    "from the live web. Reply with JSON only: "
    "{\"needs_search\": true} or {\"needs_search\": false}. No other text.\n\n"
    "Needs search: news, current events, prices, weather, live scores, "
    "recent releases or updates, 'latest' / 'today' / 'now' questions, "
    "or facts that change often.\n"
    "Does NOT need search: general knowledge, explanations, how-to, "
    "opinions, greetings, small talk, or questions about the assistant "
    "itself."
)

# Chat memory sent to the model: last N messages of the session.
HISTORY_MAX_MESSAGES = 20


def build_messages(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    search_results: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """System prompt + session history + question (+ search evidence)."""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": GENERAL_CHAT_SYSTEM_PROMPT}
    ]
    for item in (history or [])[-HISTORY_MAX_MESSAGES:]:
        role = item.get("role") if isinstance(item, dict) else None
        content = item.get("content") if isinstance(item, dict) else None
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    user_content = question
    if search_results:
        evidence = "\n".join(
            f"- {r.get('title', '')}: {r.get('snippet', '')} ({r.get('link', '')})"
            for r in search_results
            if r.get("link")
        )
        if evidence:
            user_content = (
                f"{question}\n\n[Live web results — use these, with links:]\n{evidence}"
            )
    messages.append({"role": "user", "content": user_content})
    return messages


# Fresh-information signals — decided by keywords, not an LLM call
# (Saad, 15 Dec 2026: normal questions must answer instantly; the
# extra "should I search?" LLM call was pure delay).
_FRESH_PATTERNS = (
    "latest",
    "today",
    "tonight",
    "yesterday",
    "news",
    "weather",
    "price of",
    "current price",
    "score",
    "who won",
    "release date",
    "just released",
    "breaking",
    "stock",
    "exchange rate",
    "dollar rate",
    "gold rate",
    "petrol price",
    "aaj ka",
    "aaj ki",
    "abhi ka",
    "taza",
)


def needs_web_search(question: str) -> bool:
    """Decide by keywords whether this question needs fresh web info.

    No LLM call: normal questions answer instantly from the model;
    only clear fresh-information signals trigger a web search.
    """
    text = (question or "").lower()
    return any(pattern in text for pattern in _FRESH_PATTERNS)


def _needs_web_search_llm(question: str) -> bool:
    """Old LLM decision, kept for reference; not used in the hot path."""
    try:
        raw = llm_client.complete(
            messages=[
                {"role": "system", "content": SEARCH_DECISION_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=64,
            temperature=0.0,
        )
        text = raw.strip()
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start : end + 1]) if start != -1 and end > start else {}
        return bool(data.get("needs_search"))
    except Exception as e:
        logger.warning(f"Search decision failed, answering without search: {e}")
        return False


def answer_general_chat(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    search_results: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Non-streaming general-chat answer (used by the graph node)."""
    messages = build_messages(question, history, search_results)
    return llm_client.complete(messages, max_tokens=1024, temperature=0.7, model=settings.GROQ_FAST_MODEL)


def run_general_chat(
    question: str, history: Optional[List[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """Full general-chat turn: decide search, search if needed, answer.

    Returns {answer, searched, web_results}. Synchronous (the graph
    is sync); the SSE endpoint has its own async version of this flow.
    """
    searched = needs_web_search(question)
    web_results: List[Dict[str, str]] = []
    if searched:
        try:
            web_results = search_web(question, max_results=5)
        except Exception as e:
            logger.warning(f"General-chat web search failed: {e}")
            web_results = []
    answer = answer_general_chat(question, history, web_results or None)
    return {"answer": answer, "searched": searched, "web_results": web_results}


async def stream_general_chat(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> AsyncGenerator[str, None]:
    """Streaming general-chat answer (SSE endpoint).

    Decides search and fetches results off the event loop, then yields
    the LLM's tokens as they arrive.
    """
    searched = await asyncio.to_thread(needs_web_search, question)
    web_results: List[Dict[str, str]] = []
    if searched:
        try:
            web_results = await asyncio.to_thread(search_web, question, 5)
        except Exception as e:
            logger.warning(f"General-chat web search failed: {e}")
            web_results = []
    messages = build_messages(question, history, web_results or None)
    async for token in llm_client.stream_complete(
        messages, max_tokens=1024, temperature=0.7, model=settings.GROQ_FAST_MODEL
    ):
        yield token
