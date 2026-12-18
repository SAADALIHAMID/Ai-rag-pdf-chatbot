"""
Agent orchestration (Phase 4 — Agentic Roadmap). ONE unified main agent.

The user asks anything in plain words; the LangGraph decides what runs:
  START -> router -> one agent node -> fact_checker -> synthesizer -> END

  router:      LLM classification (qa / summary / research /
               compare / general_chat / scrape), with plain heuristics
               as a fallback when the classification call fails or the
               JSON is malformed. Scrape commands are detected
               deterministically BEFORE the LLM — a plain-words
               "scrap tkxel.com" must never be misrouted to qa or
               general chat.
  qa_agent:    the existing RAG pipeline (hybrid_retriever + reranker +
               strict guardrail prompt) — answers from uploaded documents.
  scraper_agent: scrapes a website the user named in chat into a
               searchable document (the existing single-URL flow),
               then the user can ask about it right there. Skips the
               fact-checker like general chat — its draft is a status
               report, not document claims.
  summary_agent: Phase 1 generate_summary for the active document.
  research_agent: Phase 3 researcher (live web research + report).
  compare_agent: Phase 1 summaries of two documents, then an LLM
               comparison (differences + similarities).
  general_chat_agent: direct conversational answer (general knowledge,
               small talk, questions about the assistant itself) — no
               research report template, no fact-checker; web search
               only when the question needs fresh information.
  fact_checker: verifies the draft against the retrieved evidence and
               removes unsupported claims (see agents/factcheck.py).
               Skipped for general chat.
  synthesizer:  final answer + citation list.

``run_agent(question, doc_ids=None)`` is the single entry point the API
calls. It is synchronous (the Groq client and the graph are sync);
callers run it in a thread. No LangChain chains are used — only
langgraph + langchain-core message/state types, per the roadmap.
"""
import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from app.agents.factcheck import fact_check
from app.agents.general_chat import run_general_chat
from app.agents.researcher import report_to_markdown, run_research
from app.agents.state import AgentState
from app.answer_cache import get_cached_answer, store_answer
from app.celery_app import execute_ingestion_pipeline
from app.config import settings
from app.hybrid_retriever import hybrid_retriever
from app.llm import llm_client
from app.parser import calculate_md5
from app.reranker import reranker
from app.scraper_client import (
    ScraperNotConfiguredError,
    ScraperServiceError,
    WebsiteScrapeError,
    find_website_doc,
    scrape_website,
    validate_url,
)
from app.summarizer import DocumentNotFoundError, generate_summary
from app.vectorstore import vector_store

logger = logging.getLogger(__name__)

INTENTS = ("qa", "summary", "research", "compare", "general_chat", "scrape")

ROUTER_SYSTEM_PROMPT = (
    "You route a user's message to exactly one specialist agent. Reply "
    "with JSON only: {\"intent\": \"<one of qa, summary, "
    "research, compare, general_chat, scrape>\"}. No other "
    "text.\n\n"
    "Intents:\n"
    "- qa: a question about an uploaded document (facts, numbers, rules, "
    "explanations from the document).\n"
    "- summary: the user wants a summary of a document "
    "('summarize', 'summary', 'tldr', 'key points').\n"
    "- research: the user wants fresh facts from the live web (a company, "
    "restaurant, product, person, or current information not in a document).\n"
    "- compare: the user wants two documents compared ('compare', "
    "'difference between', 'versus', 'vs').\n"
    "- scrape: the user explicitly asks to SCRAPE a website "
    "('scrape tkxel.com', 'scrap this website', 'is website ko "
    "scrape karo'). Only an explicit scrape command is 'scrape' — "
    "a QUESTION about a site that is already scraped is 'qa'.\n"
    "- general_chat: a general question or chat that is NOT about an "
    "uploaded document, a summary, or fresh web facts "
    "— greetings, small talk, questions about the assistant itself "
    "('how many agents do you have', 'what can you do'), explanations, "
    "opinions, or general knowledge the model already knows.\n\n"
    "A summary request about a "
    "document is 'summary', not 'qa'. A question the model can answer "
    "from its own knowledge is 'general_chat', not 'research' — "
    "research is only for fresh facts from the live web."
)

ABSENCE_REFUSAL = "I couldn't find the answer in the uploaded document."

_GREETING_WORDS = {"hy", "hi", "hello", "hey", "salam", "assalam", "halo"}
_GREETING_PHRASES = {
    "kaise ho",
    "kya haal",
    "good morning",
    "good evening",
    "who are you",
    "what can you do",
    "help",
}


def _is_greeting(question: str) -> bool:
    clean = (question or "").strip().lower()
    words = re.findall(r"[a-z]+", clean)
    return (bool(words) and words[0] in _GREETING_WORDS) or clean in _GREETING_PHRASES


# Questions about the assistant itself — these are general chat, never
# a research report ("how many agents do u have" used to come back as
# a restaurant/business report with every section "Not found").
_META_PATTERNS = (
    "how many agent",
    "what agent",
    "which agent",
    "who are you",
    "what can you do",
    "what are you",
    "your name",
    "how do you work",
    "how does this work",
    "tell me about yourself",
)


# Phrases that mean the user explicitly wants live web facts, even
# when a document is open (Saad's rule, 9 Dec 2026: an outside question
# gets an outside answer; a document question gets a document answer).
_EXPLICIT_WEB_PATTERNS = (
    "research",
    "search the web",
    "find out",
    "look up",
    "what is the latest",
    "latest news",
)

# Appended to the router prompt when a document is attached to the
# message, so the LLM can see the attachment it otherwise cannot.
_DOC_CONTEXT_SUFFIX = (
    "\n\nContext: the user has this document open in the chat: {names}. "
    "A question that could be about that document is 'qa' (or 'summary' / "
    "'compare' when asked). Only choose 'general_chat' or 'research' when "
    "the question is clearly NOT about the attached document — a greeting, "
    "a question about the assistant itself, or an explicit request for "
    "live web facts."
)


def _is_meta_question(question: str) -> bool:
    """Greeting / question about the assistant itself — general chat
    even when a document is open."""
    text = (question or "").lower()
    return any(pattern in text for pattern in _META_PATTERNS)


def _explicit_web_request(question: str) -> bool:
    """The user explicitly asks for live web facts."""
    text = (question or "").lower()
    return any(pattern in text for pattern in _EXPLICIT_WEB_PATTERNS)


def is_general_concept_question(
    question: str, doc_names: Optional[List[str]] = None
) -> bool:
    """'What is LangChain?' with a document open is a general
    question and must get a general answer (Saad's rule: any
    question answered, document or not) — it used to hit the
    document guardrail and refuse. Narrow on purpose: only
    what-is/who-is/explain/define with a short subject that is not
    named in the attached document's filename and does not refer
    to the document itself. 'What is the price...' (what-is-the)
    stays a document question."""
    text = (question or "").strip().lower().rstrip("?.! ")
    match = re.match(
        r"^(?:what is|who is|explain|define)\s+(?!the\b|this\b|that\b)(.+)$",
        text,
    )
    if not match:
        return False
    subject = match.group(1).strip()
    if len(subject.split()) > 4:
        return False
    if any(
        word in subject
        for word in ("document", "file", "pdf", "uploaded", "company")
    ):
        return False
    names = " ".join(doc_names or []).lower()
    subject_words = [w for w in re.findall(r"[a-z0-9]+", subject) if len(w) > 2]
    if subject_words and all(word in names for word in subject_words):
        return False
    return True


# --- Scrape commands (PR #26) -------------------------------------------
# "scrap tkxel.com" used to route to qa (the tkxel doc existed) or
# general chat and spin "Agent is working" forever — the chat had no
# scrape tool at all. A scrape command is now detected
# deterministically, before the LLM ever sees the message, so it
# cannot be misrouted.

# A URL/domain token: scheme optional, host must end in an
# alphabetic TLD (so "version 2.0" is not a URL), optional port
# and path. validate_url does the real vetting (DNS + SSRF guard);
# this only finds the candidate.
_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?"
    r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*"
    r"\.[a-z]{2,}"
    r"(?::\d+)?(?:/[^\s\"'<>]*)?",
    re.IGNORECASE,
)

_SCRAPE_VERB_RE = re.compile(r"\bscrap(?:e|ing)?\b", re.IGNORECASE)

# "scrape this website" / "is website ko scrape karo" — a scrape
# command with no URL yet (the node asks which URL, or uses the
# attached website document).
_SCRAPE_THIS_PATTERNS = (
    "this website",
    "this site",
    "this url",
    "is website",
    "ye website",
    "is site",
    "website ko",
    "site ko",
)

# Imperative / request phrasing — "scrape karo", "please scrape".
_SCRAPE_REQUEST_PATTERNS = (
    "karo",
    "kar do",
    "please",
    "can you",
    "i want",
    "mujhe",
    "karna",
)


def extract_scrape_url(question: str) -> Optional[str]:
    """First URL/domain token in the message, trailing punctuation
    stripped — "tkxel.com", "https://example.com/page",
    "example.com:8080". None when there is no URL-like token.
    An email address is not a URL (a token preceded by '@' is
    skipped)."""
    text = question or ""
    for match in _URL_RE.finditer(text):
        if match.start() > 0 and text[match.start() - 1] == "@":
            continue
        candidate = match.group(0).rstrip(".,?!;:'\"")
        if candidate:
            return candidate
    return None


def _is_scrape_command(question: str) -> bool:
    """An explicit scrape COMMAND — not a question about scraping
    ("what is web scraping?" has the verb but no URL, no 'this
    website', no imperative, so it stays general chat)."""
    text = (question or "").lower()
    if not _SCRAPE_VERB_RE.search(text):
        return False
    if extract_scrape_url(question) is not None:
        return True
    if any(pattern in text for pattern in _SCRAPE_THIS_PATTERNS):
        return True
    return any(pattern in text for pattern in _SCRAPE_REQUEST_PATTERNS)


def _attached_website_url(doc_ids: Optional[List[str]]) -> Optional[str]:
    """The source URL of an attached website document, if any —
    so "scrape this website" with a scraped site open means that
    site (re-scrape it, or rather return the existing doc)."""
    if not doc_ids:
        return None
    try:
        docs = {
            d.get("doc_id"): d for d in vector_store.get_all_documents()
        }
    except Exception:
        return None
    for doc_id in doc_ids:
        doc = docs.get(doc_id) or {}
        if doc.get("source_type") == "website" and doc.get("source_url"):
            return doc["source_url"]
    return None


def _attached_doc_names(doc_ids: Optional[List[str]]) -> List[str]:
    """Filenames of the attached documents (fall back to the raw id
    when the document is not in the index)."""
    if not doc_ids:
        return []
    try:
        known = {
            d.get("doc_id"): d.get("filename")
            for d in vector_store.get_all_documents()
        }
    except Exception:
        known = {}
    return [known.get(doc_id) or doc_id for doc_id in doc_ids]


def _heuristic_intent(question: str, has_docs: bool) -> str:
    """Plain fallback when the LLM classification fails."""
    text = (question or "").lower()
    if _is_scrape_command(question):
        return "scrape"
    if "compar" in text or " vs " in text or "versus" in text or "difference between" in text:
        return "compare"
    if "summar" in text or "tldr" in text or "key points" in text:
        return "summary"
    if any(
        word in text
        for word in (
            "research",
            "search the web",
            "find out",
            "look up",
            "what is the latest",
            "current",
        )
    ):
        return "research"
    if any(pattern in text for pattern in _META_PATTERNS):
        return "general_chat"
    if has_docs:
        return "qa"
    return "research"


def _classify(
    question: str,
    has_docs: bool,
    doc_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """LLM classification with a heuristic fallback.

    ``doc_ids`` are the documents attached to this message (the Chats
    tab sends the active document). The LLM cannot see the attachment,
    so the attached filenames go into the prompt — and a deterministic
    guard forces ``qa`` when a document is attached and the question is
    not clearly about something else. Without an attached document the
    behaviour is unchanged: general questions stay general_chat / web.

    A scrape command is detected deterministically FIRST, before the
    LLM: "scrap tkxel.com" must reach the scraper agent even when a
    document is attached (the old doc-attached override would have
    forced it to qa).
    """
    if _is_scrape_command(question):
        return {"intent": "scrape"}
    doc_names = _attached_doc_names(doc_ids)
    # Fast path (Saad, 15 Dec 2026): a normal question with no document
    # attached goes straight to general chat — no LLM classification
    # call first. The classify call was pure delay: normal questions
    # get an instant Groq answer. Only clear non-general signals
    # (compare / summary / explicit web request) skip the fast path,
    # and a greeting or meta question is general chat even with a
    # document open.
    text = (question or "").lower()
    if _is_greeting(question) or _is_meta_question(question):
        return {"intent": "general_chat"}
    if is_general_concept_question(question, doc_names):
        return {"intent": "general_chat"}
    if not doc_names and not (
        "compar" in text
        or " vs " in text
        or "versus" in text
        or "difference between" in text
        or "summar" in text
        or "tldr" in text
        or "key points" in text
        or _explicit_web_request(question)
    ):
        return {"intent": "general_chat"}
    # Fast path (Saad, 18 Dec 2026): a plain question with a document
    # attached IS a document question — the override below already
    # forced qa after paying for a reasoning-model classification
    # call. Skip that call entirely unless the question clearly asks
    # for a summary, a comparison, or fresh web facts. This was one
    # of three serial LLM calls behind the 6.8s demo answer.
    if doc_names and not (
        "compar" in text
        or " vs " in text
        or "versus" in text
        or "difference between" in text
        or "summar" in text
        or "tldr" in text
        or "key points" in text
        or _explicit_web_request(question)
    ):
        return {"intent": "qa"}
    system_prompt = ROUTER_SYSTEM_PROMPT
    if doc_names:
        system_prompt += _DOC_CONTEXT_SUFFIX.format(names=", ".join(doc_names))
    try:
        raw = llm_client.complete(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            max_tokens=256,
            temperature=0.0,
            model=settings.GROQ_FAST_MODEL,
        )
        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start : end + 1]) if start != -1 and end > start else {}
        intent = str(data.get("intent", "")).strip().lower()
        if intent in INTENTS:
            # A question asked with a document open is a document
            # question. The LLM alone misroutes plain questions to
            # general chat or web research (e.g. "What is the population
            # of Testville?" answered from the web about Test Valley,
            # England). Override unless the question is clearly not
            # about the attached document.
            if (
                doc_names
                and intent in ("general_chat", "research")
                and not _is_greeting(question)
                and not _is_meta_question(question)
                and not _explicit_web_request(question)
            ):
                intent = "qa"
            return {"intent": intent}
    except Exception as e:
        logger.warning(f"Router classification failed, using heuristics: {e}")
    return {"intent": _heuristic_intent(question, has_docs)}


def _step(node: str, message: str) -> Dict[str, str]:
    return {"node": node, "message": message}


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def router_node(state: AgentState) -> Dict[str, Any]:
    question = state.get("question", "")
    doc_ids = state.get("doc_ids") or []
    has_docs = bool(doc_ids) or bool(vector_store.get_all_documents())
    result = _classify(question, has_docs, doc_ids=doc_ids)
    intent = result["intent"]
    label = {
        "qa": "document Q&A",
        "summary": "document summary",
        "research": "web research",
        "compare": "document comparison",
        "general_chat": "general chat",
        "scrape": "website scraping",
    }.get(intent, intent)
    return {
        "intent": intent,
        "steps": [_step("router", f"Router chose {label}.")],
    }


def qa_node(state: AgentState) -> Dict[str, Any]:
    question = state.get("question", "")
    doc_id = (state.get("doc_ids") or [None])[0]
    steps: List[Dict[str, str]] = []
    try:
        candidates = hybrid_retriever.retrieve(query=question, doc_id=doc_id)
        chunks = reranker.rerank(
            query=question, candidates=candidates, top_k=settings.TOP_K_RERANK
        )
    except Exception as e:
        logger.error(f"QA retrieval failed: {e}", exc_info=True)
        chunks = []
    if not chunks:
        draft = ABSENCE_REFUSAL
    else:
        prompt = llm_client.format_prompt(question, chunks)
        if "[CONTEXT START]" in prompt:
            system_prompt, _, user_prompt = prompt.partition("[CONTEXT START]")
            messages = [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": "[CONTEXT START]" + user_prompt},
            ]
        else:
            messages = [{"role": "user", "content": prompt}]
        # Fast model (account-available, falls back to the main
        # model in llm.py): document QA is grounded extraction from
        # retrieved chunks, not open reasoning — the 120b reasoning
        # model was the biggest slice of the 6.8s answer. The strict
        # guardrail prompt + fact-checker still enforce honesty.
        draft = llm_client.complete(
            messages,
            max_tokens=1024,
            temperature=0.1,
            model=settings.GROQ_FAST_MODEL,
        )
    steps.append(
        _step("qa_agent", f"Answered from {len(chunks)} verified document chunk(s).")
    )
    return {
        "draft": draft,
        "chunks": chunks,
        "steps": steps,
    }


def _summary_draft(summary: Dict[str, Any]) -> str:
    lines = [summary.get("tldr", "")]
    for point in summary.get("key_points") or []:
        lines.append(f"- {point}")
    for item in summary.get("numbers_dates") or []:
        lines.append(f"- {item}")
    for item in summary.get("action_items") or []:
        lines.append(f"- Action: {item}")
    return "\n".join(line for line in lines if line.strip())


def _first_doc_id(doc_ids: List[str]) -> Optional[str]:
    if doc_ids:
        return doc_ids[0]
    docs = vector_store.get_all_documents()
    return docs[0].get("doc_id") if docs else None


def summary_node(state: AgentState) -> Dict[str, Any]:
    doc_id = _first_doc_id(state.get("doc_ids") or [])
    if not doc_id:
        return {
            "draft": "No document has been uploaded yet. Upload a document first, then ask for a summary.",
            "steps": [_step("summarizer_agent", "No document available to summarize.")],
        }
    try:
        summary = generate_summary(doc_id, detail="short")
    except DocumentNotFoundError:
        return {
            "draft": "I couldn't find that document. It may have been deleted — please upload it again.",
            "steps": [_step("summarizer_agent", "Document not found.")],
        }
    chunks = vector_store.get_all_chunks_for_doc(doc_id)
    return {
        "draft": _summary_draft(summary),
        "chunks": chunks,
        "steps": [_step("summarizer_agent", f"Summary ready for '{summary.get('filename', doc_id)}'.")],
    }


async def _collect_research(query: str):
    """Run the async researcher generator and return (report, steps)."""
    report: Optional[Dict[str, Any]] = None
    steps: List[Dict[str, str]] = []
    async for event in run_research(query):
        if event.get("type") == "step":
            steps.append(_step("researcher_agent", event.get("step", "")))
        elif event.get("type") == "report":
            report = event.get("report") or {}
    return report, steps


def research_node(state: AgentState) -> Dict[str, Any]:
    question = state.get("question", "")
    report, agent_steps = asyncio.run(_collect_research(question))
    if not report:
        return {
            "draft": "Web research returned no results. Try a different topic.",
            "steps": agent_steps
            or [_step("researcher_agent", "Web research returned no results.")],
        }
    pages = report.get("pages") or []
    web_results = [
        {"title": p.get("title", ""), "link": p.get("link", ""), "text": p.get("text", "")}
        for p in pages
    ]
    return {
        "draft": report_to_markdown(report),
        "report": report,
        "web_results": web_results,
        "steps": agent_steps
        or [_step("researcher_agent", "Web research complete.")],
    }


def general_chat_node(state: AgentState) -> Dict[str, Any]:
    """Direct conversational answer — no research report template.

    Goes straight to the synthesizer (no fact-checker: there are no
    document claims to verify; a web search, when used, is passed as
    sources). A missing GROQ key (RuntimeError) propagates so the API
    can answer 503, like the other agents.
    """
    question = state.get("question", "")
    history = state.get("history") or []
    try:
        result = run_general_chat(question, history)
    except RuntimeError:
        raise
    except Exception as e:
        logger.error(f"General chat failed: {e}", exc_info=True)
        result = {
            "answer": "Sorry, I couldn't answer that just now. Please try again.",
            "searched": False,
            "web_results": [],
        }
    web_results = [
        {"title": r.get("title", ""), "link": r.get("link", ""), "text": r.get("snippet", "")}
        for r in (result.get("web_results") or [])
    ]
    report = (
        {"sources": [{"title": r["title"], "link": r["link"]} for r in web_results]}
        if web_results
        else None
    )
    return {
        "draft": result["answer"],
        "web_results": web_results,
        "report": report,
        "verification": {
            "checked": 0,
            "supported": 0,
            "removed": 0,
            "status": "general chat — no document claims to verify",
            "notes": [],
        },
        "steps": [
            _step(
                "general_chat_agent",
                "Answered directly."
                if not result.get("searched")
                else "Answered directly (with a live web search).",
            )
        ],
    }


def compare_node(state: AgentState) -> Dict[str, Any]:
    doc_ids = list(state.get("doc_ids") or [])
    if len(doc_ids) < 2:
        docs = vector_store.get_all_documents()
        doc_ids = [d.get("doc_id") for d in docs if d.get("doc_id")][:2]
    if len(doc_ids) < 2:
        return {
            "draft": "Comparison needs two documents. Upload a second document first, then ask me to compare them.",
            "steps": [_step("compare_agent", "Only one document available — comparison needs two.")],
        }
    summaries = []
    all_chunks: List[Dict[str, Any]] = []
    for doc_id in doc_ids[:2]:
        try:
            summaries.append(generate_summary(doc_id, detail="short"))
        except DocumentNotFoundError:
            summaries.append({"filename": doc_id, "tldr": "Summary unavailable.", "key_points": []})
        all_chunks.extend(vector_store.get_all_chunks_for_doc(doc_id))
    first, second = summaries[0], summaries[1]
    draft = llm_client.complete(
        messages=[
            {
                "role": "system",
                "content": (
                    "You compare two documents using ONLY their summaries below. "
                    "Write a short comparison: what is the same, what is "
                    "different, and the key numbers for each. Quote numbers "
                    "exactly as written. Do not invent anything."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Document A ({first.get('filename', '')}):\n"
                    f"{first.get('tldr', '')}\n"
                    + "\n".join(f"- {p}" for p in first.get("key_points") or [])
                    + f"\n\nDocument B ({second.get('filename', '')}):\n"
                    f"{second.get('tldr', '')}\n"
                    + "\n".join(f"- {p}" for p in second.get("key_points") or [])
                ),
            },
        ],
        max_tokens=2048,
        temperature=0.1,
    )
    return {
        "draft": draft,
        "chunks": all_chunks,
        "steps": [
            _step(
                "compare_agent",
                f"Compared '{first.get('filename', '')}' with '{second.get('filename', '')}'.",
            )
        ],
    }


def _safe_filename(filename: str) -> str:
    """Same allowlist as main._safe_filename (kept local to avoid
    a main -> router import cycle)."""
    base = Path(filename or "website").name
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return safe or "website"


def scrape_node(state: AgentState) -> Dict[str, Any]:
    """Scrape a website the user named, into a searchable document.

    Reuses the existing single-URL flow (scraper_client +
    execute_ingestion_pipeline) — no new scraper. The scrape runs
    inside this agent run and streams progress steps, so the user
    sees "Scraping tkxel.com…" instead of silence; the final
    answer reports the document name + doc_id, and the site is
    askable in this same chat immediately afterwards. URL dedupe
    (find_website_doc) answers instantly when the site was already
    scraped — no Puppeteer run, no re-embedding. Skips the
    fact-checker (its draft is a status report, not document
    claims) and goes straight to the synthesizer.
    """
    question = state.get("question", "")
    doc_ids = state.get("doc_ids") or []
    url = extract_scrape_url(question) or _attached_website_url(doc_ids)
    if url is None:
        return {
            "draft": (
                "Which website should I scrape? Paste the URL — "
                "or just the domain, e.g. tkxel.com."
            ),
            "steps": [
                _step(
                    "scraper_agent",
                    "No website in the message — asked which URL to scrape.",
                )
            ],
        }
    try:
        url = validate_url(url)
    except WebsiteScrapeError as exc:
        return {
            "draft": str(exc),
            "steps": [_step("scraper_agent", f"That URL is not usable: {exc}")],
        }
    existing = find_website_doc(url)
    if existing is not None:
        chunks = vector_store.get_all_chunks_for_doc(existing["doc_id"])
        return {
            "draft": (
                f"That website is already scraped — "
                f"'{existing.get('filename', url)}' is in your documents. "
                "Ask me anything about it."
            ),
            "chunks": chunks,
            "steps": [
                _step(
                    "scraper_agent",
                    f"Already scraped — found '{existing.get('filename', url)}' "
                    f"({existing['doc_id']}), no re-scrape needed.",
                )
            ],
        }
    try:
        details, doc_text = asyncio.run(scrape_website(url))
    except (ScraperNotConfiguredError, ScraperServiceError) as exc:
        return {
            "draft": str(exc),
            "steps": [_step("scraper_agent", f"Scraping failed: {exc}")],
        }
    text_bytes = doc_text.encode("utf-8")
    file_hash = calculate_md5(text_bytes)
    # Same content already indexed under another URL? Instant hit.
    cache_hit = vector_store.check_hash_exists(file_hash)
    if cache_hit:
        chunks = vector_store.get_all_chunks_for_doc(cache_hit["doc_id"])
        return {
            "draft": (
                f"That website is already scraped — "
                f"'{cache_hit.get('filename', url)}' is in your documents. "
                "Ask me anything about it."
            ),
            "chunks": chunks,
            "steps": [
                _step(
                    "scraper_agent",
                    f"Already indexed ({cache_hit['doc_id']}) — loaded instantly.",
                )
            ],
        }
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    task_id = f"task_{uuid.uuid4().hex[:12]}"
    host = url.split("://", 1)[-1].split("/", 1)[0]
    display = (details.name if details else "") or host
    filename = _safe_filename(f"{display}.txt")
    result = execute_ingestion_pipeline(
        file_bytes=text_bytes,
        filename=filename,
        doc_id=doc_id,
        task_id=task_id,
        file_hash=file_hash,
        extra_meta={"source_type": "website", "source_url": url},
    )
    if not isinstance(result, dict) or result.get("status") != "completed":
        message = (
            (result or {}).get("message")
            or "The website was scraped but could not be indexed."
        )
        return {
            "draft": str(message),
            "steps": [_step("scraper_agent", f"Indexing failed: {message}")],
        }
    chunks = vector_store.get_all_chunks_for_doc(doc_id)
    total_chunks = result.get("total_chunks", len(chunks))
    return {
        "draft": (
            f"Done — scraped {url} and saved it as '{filename}' "
            f"({total_chunks} chunks). Ask me anything about it."
        ),
        "chunks": chunks,
        "steps": [
            _step(
                "scraper_agent",
                f"Scraped {url} — '{filename}' indexed as {doc_id}.",
            )
        ],
    }


def factcheck_node(state: AgentState) -> Dict[str, Any]:
    draft = state.get("draft", "")
    if draft.strip() == ABSENCE_REFUSAL:
        return {
            "answer": draft,
            "verification": {
                "checked": 0,
                "supported": 0,
                "removed": 0,
                "status": "no answer found in documents",
                "notes": ["The document does not contain an answer."],
            },
            "steps": [_step("fact_checker", "No answer to verify — the document has no matching facts.")],
        }
    result = fact_check(
        draft,
        state.get("chunks") or [],
        state.get("web_results") or [],
    )
    return {
        "answer": result["answer"],
        "verification": {
            "checked": result["checked"],
            "supported": result["supported"],
            "removed": result["removed"],
            "status": result["status"],
            "notes": result["notes"],
        },
        "steps": [
            _step(
                "fact_checker",
                f"Fact-check: {result['supported']}/{result['checked']} claims supported"
                + (f", {result['removed']} removed." if result["removed"] else "."),
            )
        ],
    }


def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    sources: List[Dict[str, Any]] = []
    for chunk in state.get("chunks") or []:
        sources.append(
            {
                "chunk_id": chunk.get("chunk_id"),
                "doc_id": chunk.get("doc_id"),
                "filename": chunk.get("filename"),
                "page_number": chunk.get("page_number", 1),
                "text": (chunk.get("text") or "")[:400],
                "score": chunk.get("rerank_score", chunk.get("score", 0.0)),
                "source_type": chunk.get("source", "hybrid"),
            }
        )
    report = state.get("report") or {}
    for src in report.get("sources") or []:
        sources.append(
            {"title": src.get("title", ""), "link": src.get("link", ""), "source_type": "web"}
        )
    answer = state.get("answer") or state.get("draft") or ""
    return {
        "answer": answer,
        "sources": sources,
        "steps": [_step("synthesizer", "Final answer assembled with citations.")],
    }


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def _route_after_router(state: AgentState) -> str:
    return state.get("intent") or "qa"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("qa_agent", qa_node)
    graph.add_node("summary_agent", summary_node)
    graph.add_node("research_agent", research_node)
    graph.add_node("compare_agent", compare_node)
    graph.add_node("scraper_agent", scrape_node)
    graph.add_node("general_chat_agent", general_chat_node)
    graph.add_node("fact_checker", factcheck_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "qa": "qa_agent",
            "summary": "summary_agent",
            "research": "research_agent",
            "compare": "compare_agent",
            "scrape": "scraper_agent",
            "general_chat": "general_chat_agent",
        },
    )
    for agent in (
        "qa_agent",
        "summary_agent",
        "research_agent",
        "compare_agent",
    ):
        graph.add_edge(agent, "fact_checker")
    # General chat and scraping skip the fact-checker (no document
    # claims to verify — a status report is not a claim) and go
    # straight to the synthesizer.
    graph.add_edge("general_chat_agent", "synthesizer")
    graph.add_edge("scraper_agent", "synthesizer")
    graph.add_edge("fact_checker", "synthesizer")
    graph.add_edge("synthesizer", END)
    return graph.compile()


_graph = build_graph()


def run_agent(
    question: str,
    doc_ids: Optional[List[str]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Run the unified agent on ``question``.

    Returns {answer, intent, steps, sources, verification}.
    Greetings are answered directly without the graph.
    ``history`` is the current chat session's messages ({role,
    content}); only the general-chat node uses it.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    if _is_greeting(question):
        return {
            "answer": (
                "Hello! I am DocuMind's main agent. Ask me anything — a "
                "question about your documents, a summary, a web "
                "research topic, or a website to scrape — and I will "
                "route it to the right specialist and verify the "
                "answer before replying."
            ),
            "intent": "greeting",
            "steps": [_step("router", "Greeting — answered directly.")],
            "sources": [],
            "cached": False,
            "verification": {
                "checked": 0,
                "supported": 0,
                "removed": 0,
                "status": "skipped — greeting",
                "notes": [],
            },
        }
    # Repeat question on the same documents? Answer from the cache
    # with zero LLM calls (see app/answer_cache.py).
    cached = get_cached_answer(question, doc_ids)
    if cached is not None:
        return cached
    initial: AgentState = {
        "question": question,
        "doc_ids": list(doc_ids or []),
        "history": list(history or []),
        "chunks": [],
        "web_results": [],
        "steps": [],
        "sources": [],
    }
    final = _graph.invoke(initial)
    result = {
        "answer": final.get("answer") or final.get("draft") or "",
        "intent": final.get("intent", "qa"),
        "steps": final.get("steps") or [],
        "sources": final.get("sources") or [],
        "cached": False,
        "verification": final.get("verification")
        or {
            "checked": 0,
            "supported": 0,
            "removed": 0,
            "status": "unchecked",
            "notes": [],
        },
    }
    store_answer(question, doc_ids, result)
    return result


# Human-readable "next node started" labels, emitted when the router
# picks a specialist (and when a specialist hands over to the
# fact-checker / synthesizer). The graph edges are fixed, so these
# labels describe real progress — never a guess about what is running.
_START_LABELS = {
    "qa": "Reading your documents for the answer…",
    "summary": "Summarizing your document…",
    "research": "Searching the live web for fresh facts…",
    "compare": "Comparing your documents…",
    "scrape": "Scraping the website…",
    "general_chat": "Drafting your answer…",
}


async def run_agent_stream(
    question: str,
    doc_ids: Optional[List[str]] = None,
    history: Optional[List[Dict[str, str]]] = None,
):
    """Streaming twin of :func:`run_agent` — same graph, same nodes,
    same result, but yields progress as it goes.

    Yields ``{"type": "step", "node": ..., "step": ...}`` each time a
    graph node finishes (the node's own step messages, plus a
    "next node started" label derived from the fixed graph edges),
    then a final ``{"type": "result", "result": {...}}`` with the exact
    ``run_agent`` return shape. Sync nodes run in LangGraph's async
    path, so the event loop stays free while a specialist works.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    if _is_greeting(question):
        greeting = {
            "answer": (
                "Hello! I am DocuMind's main agent. Ask me anything — a "
                "question about your documents, a summary, a web "
                "research topic, or a website to scrape — and I will "
                "route it to the right specialist and verify the "
                "answer before replying."
            ),
            "intent": "greeting",
            "steps": [_step("router", "Greeting — answered directly.")],
            "sources": [],
            "cached": False,
            "verification": {
                "checked": 0,
                "supported": 0,
                "removed": 0,
                "status": "skipped — greeting",
                "notes": [],
            },
        }
        yield {"type": "step", "node": "router", "step": "Greeting — answered directly."}
        yield {"type": "result", "result": greeting}
        return
    # Repeat question on the same documents? Replay the cached
    # steps, then the cached result — zero LLM calls.
    cached = get_cached_answer(question, doc_ids)
    if cached is not None:
        for step in cached.get("steps") or []:
            message = step.get("message", "") if isinstance(step, dict) else str(step)
            if message:
                yield {
                    "type": "step",
                    "node": step.get("node", "cache") if isinstance(step, dict) else "cache",
                    "step": message,
                }
        yield {"type": "result", "result": cached}
        return
    initial: AgentState = {
        "question": question,
        "doc_ids": list(doc_ids or []),
        "history": list(history or []),
        "chunks": [],
        "web_results": [],
        "steps": [],
        "sources": [],
    }
    # Accumulate the final state from the per-node updates (the
    # "updates" stream carries only each node's new fields; the list
    # fields below are operator.add in AgentState, so extend them).
    final_state: Dict[str, Any] = dict(initial)
    async for chunk in _graph.astream(initial, stream_mode="updates"):
        for node_name, update in (chunk or {}).items():
            update = update or {}
            for key, value in update.items():
                if key in ("steps", "sources", "chunks", "web_results") and isinstance(
                    value, list
                ):
                    final_state[key] = list(final_state.get(key) or []) + list(value)
                else:
                    final_state[key] = value
            # The node's own step messages — real progress text.
            for step in update.get("steps") or []:
                message = step.get("message", "") if isinstance(step, dict) else str(step)
                if message:
                    yield {"type": "step", "node": node_name, "step": message}
            # What starts next, from the fixed graph edges.
            if node_name == "router":
                label = _START_LABELS.get(final_state.get("intent"))
                if label:
                    yield {"type": "step", "node": "router", "step": label}
            elif node_name in (
                "qa_agent",
                "summary_agent",
                "research_agent",
                "compare_agent",
            ):
                yield {"type": "step", "node": "fact_checker", "step": "Fact-checking the answer…"}
            elif node_name in ("general_chat_agent", "fact_checker", "scraper_agent"):
                yield {"type": "step", "node": "synthesizer", "step": "Writing the final answer…"}
    result = {
        "answer": final_state.get("answer") or final_state.get("draft") or "",
        "intent": final_state.get("intent", "qa"),
        "steps": final_state.get("steps") or [],
        "sources": final_state.get("sources") or [],
        "cached": False,
        "verification": final_state.get("verification")
        or {
            "checked": 0,
            "supported": 0,
            "removed": 0,
            "status": "unchecked",
            "notes": [],
        },
    }
    store_answer(question, doc_ids, result)
    yield {
        "type": "result",
        "result": result,
    }
