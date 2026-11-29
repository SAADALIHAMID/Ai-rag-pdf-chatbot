"""
Researcher agent (Phase 3 — Agentic Roadmap). The first real agent.

The user names any topic — a restaurant, a company, a product, a
person — and the agent researches it on the live web itself:
  1. Groq tool calling decides what to search and which pages to read
     (no LangGraph here — the Groq client drives the loop directly, so
     the dependency footprint stays light).
  2. Tools: ``web_search`` (DuckDuckGo first, Tavily fallback) and
     ``fetch_page`` (trafilatura clean text).
  3. A final synthesis call writes the structured report. Every source
     in the report must be a URL the tools actually returned — the
     agent is told to write "Not found" instead of inventing a fact.

Report sections: Overview, Reviews (good / bad), Menu & Prices,
Competitors, AI Opportunity (for Scrapax), Sources (every claim linked).
For non-restaurant topics the sections adapt (e.g. "Menu & Prices"
becomes pricing / plans); empty sections say "Not found".

``run_research`` is an async generator: it yields ``step`` events for
the live UI (Searching... -> Reading N pages... -> Writing report...)
and a final ``report`` event. All blocking work (Groq calls, search,
page fetches) runs in a thread so the event loop stays free.
"""
import asyncio
import json
import logging
import re
from typing import Any, AsyncGenerator, Dict, List, Optional
from urllib.parse import urlparse

from app.config import settings
from app.llm import llm_client
from app.tools.web_search import fetch_page, search_web

logger = logging.getLogger(__name__)

# The agent gets at most this many tool-calling rounds, and reads at most
# RESEARCH_MAX_PAGES pages in total (config).
MAX_TOOL_ROUNDS = 6
# Cap the evidence handed to the synthesis call so the prompt stays small.
EVIDENCE_MAX_CHARS = 14000

RESEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web for a query. Returns up to 8 results, "
                "each with a title, link and snippet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, e.g. 'Veracruz All Natural Austin reviews'.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Open a web page URL and read its clean article text "
                "(ads and menus stripped). Use it to get details — reviews, "
                "menu, prices, hours — from a search result link."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full page URL from a search result.",
                    }
                },
                "required": ["url"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a careful web researcher. The user names a topic — a "
    "restaurant, a company, a product, or a person — and you gather facts "
    "about it from the live web using the web_search and fetch_page tools.\n\n"
    "Research plan (adapt it to the topic):\n"
    "1. Search for an overview of the topic.\n"
    "2. Search for reviews — both good and bad.\n"
    "3. Search for menu / pricing / plans, and for hours / location.\n"
    "4. Search for competitors or similar alternatives.\n"
    "5. Search whether the topic has an AI agent, chatbot, or online "
    "ordering / booking system.\n"
    "6. Open the 2-4 most useful pages with fetch_page to read the details.\n\n"
    "Rules:\n"
    "- Use the tools. Do not answer from your own knowledge.\n"
    "- Only cite URLs that the tools actually returned. Never invent a link.\n"
    "- If a fact is not found in the tool results, say so in the report — "
    "never guess a price, a rating, or an address.\n"
    "- Quote numbers, prices, dates and ratings exactly as written.\n"
    "- When you have enough evidence, stop calling tools and reply with a "
    "short message saying what you found (the report is written next)."
)

SYNTHESIS_SYSTEM_PROMPT = (
    "You write structured research reports from web evidence. Use ONLY the "
    "evidence below. Quote numbers, prices, dates and ratings exactly as "
    "written. If a section has no evidence, write \"Not found\" for it. "
    "Every source you list must be a URL from the evidence — never invent "
    "a link. Reply with JSON only, no markdown fences, no extra text. The "
    "JSON object must have exactly these keys: "
    '"overview" (string, 3-5 sentences), '
    '"reviews_good" (array of short strings, positive review points), '
    '"reviews_bad" (array of short strings, negative review points), '
    '"menu_prices" (string, menu items / pricing / plans, or "Not found"), '
    '"competitors" (array of short strings, each naming one competitor and '
    "one line about it), "
    '"ai_opportunity" (string, 2-4 sentences: does this topic already have '
    "an AI agent or chatbot, and where would one help), "
    '"sources" (array of objects with "title" and "link" — only URLs from '
    "the evidence)."
)

REPORT_KEYS = (
    "overview",
    "reviews_good",
    "reviews_bad",
    "menu_prices",
    "competitors",
    "ai_opportunity",
    "sources",
)


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc or url
    except Exception:
        return url


def _parse_report_json(raw: str) -> Dict[str, Any]:
    """Parse the synthesis JSON, tolerating fences and extra text."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    parsed: Dict[str, Any] = {}
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}

    def _str_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    def _sources(value: Any) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    link = str(item.get("link") or item.get("url") or "").strip()
                    if link:
                        out.append(
                            {
                                "title": str(item.get("title") or link).strip(),
                                "link": link,
                            }
                        )
        return out

    return {
        "overview": str(parsed.get("overview", "") or "").strip() or text[:1500],
        "reviews_good": _str_list(parsed.get("reviews_good")),
        "reviews_bad": _str_list(parsed.get("reviews_bad")),
        "menu_prices": str(parsed.get("menu_prices", "") or "").strip() or "Not found",
        "competitors": _str_list(parsed.get("competitors")),
        "ai_opportunity": str(parsed.get("ai_opportunity", "") or "").strip() or "Not found",
        "sources": _sources(parsed.get("sources")),
    }


async def _run_tool(name: str, arguments: Dict[str, Any]) -> str:
    """Execute one tool call and return its result as a string for the LLM."""
    if name == "web_search":
        query = str(arguments.get("query", "") or "").strip()
        results = await asyncio.to_thread(search_web, query)
        if not results:
            return f"No web results found for {query!r}."
        lines = [
            f"- {r['title']} | {r['link']} | {r['snippet']}" for r in results
        ]
        return "Search results:\n" + "\n".join(lines)
    if name == "fetch_page":
        url = str(arguments.get("url", "") or "").strip()
        text = await asyncio.to_thread(fetch_page, url)
        if not text:
            return f"Could not read the page at {url}."
        return f"Page {url}:\n{text}"
    return f"Unknown tool: {name}"


async def run_research(
    query: str, context: Optional[str] = None
) -> AsyncGenerator[Dict[str, Any], None]:
    """Research ``query`` and stream step events, then a final report.

    Yields: {"type": "step", "step": str} events while working, then
    {"type": "report", "report": {...}} and {"type": "done"}.
    Raises RuntimeError when Groq is not configured (callers map it to 503).
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("Research query cannot be empty.")

    user_text = f"Research this topic: {query}"
    if context and context.strip():
        user_text += f"\n\nExtra context from the user: {context.strip()}"
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    pages_read = 0
    searches_done = 0
    seen_urls: List[str] = []
    evidence_parts: List[str] = []
    # Fetched pages, kept for the fact-checker (text capped per page).
    # Included in the report under "pages" — internal, not shown as a
    # section by the frontend.
    fetched_pages: List[Dict[str, str]] = []

    for _round in range(MAX_TOOL_ROUNDS):
        reply = await asyncio.to_thread(
            llm_client.complete_with_tools,
            messages=messages,
            tools=RESEARCH_TOOLS,
            max_tokens=2048,
            temperature=0.1,
        )
        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            break

        assistant_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": reply.get("content") or "",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c["arguments"]),
                    },
                }
                for c in tool_calls
            ],
        }
        messages.append(assistant_msg)

        for call in tool_calls:
            name = call["name"]
            arguments = call["arguments"] or {}
            if name == "web_search":
                searches_done += 1
                q = str(arguments.get("query", "") or "").strip()
                yield {"type": "step", "step": f"Searching the web for '{q}'…"}
            elif name == "fetch_page":
                url = str(arguments.get("url", "") or "").strip()
                if pages_read >= settings.RESEARCH_MAX_PAGES:
                    result = (
                        f"Page limit reached ({settings.RESEARCH_MAX_PAGES} "
                        "pages per research job) — skipping this page."
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": result,
                        }
                    )
                    continue
                pages_read += 1
                if url and url not in seen_urls:
                    seen_urls.append(url)
                yield {"type": "step", "step": f"Reading {_domain(url)}…"}
            else:
                yield {"type": "step", "step": f"Running {name}…"}

            result = await _run_tool(name, arguments)
            evidence_parts.append(result)
            if name == "fetch_page" and result.startswith("Page "):
                page_text = result.split("\n", 1)[1] if "\n" in result else ""
                if page_text.strip():
                    fetched_pages.append(
                        {
                            "title": _domain(url),
                            "link": url,
                            "text": page_text.strip()[:4000],
                        }
                    )
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )

    yield {"type": "step", "step": "Writing report…"}
    evidence = "\n\n".join(evidence_parts)
    if len(evidence) > EVIDENCE_MAX_CHARS:
        evidence = evidence[:EVIDENCE_MAX_CHARS] + "\n[evidence truncated]"
    if not evidence.strip():
        report = {
            "query": query,
            "overview": "No web results were found for this topic.",
            "reviews_good": [],
            "reviews_bad": [],
            "menu_prices": "Not found",
            "competitors": [],
            "ai_opportunity": "Not found",
            "sources": [],
            "pages": fetched_pages,
            "pages_read": pages_read,
            "searches": searches_done,
        }
        yield {"type": "report", "report": report}
        yield {"type": "done"}
        return

    raw = await asyncio.to_thread(
        llm_client.complete,
        messages=[
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Write the research report for: {query}\n\n"
                    f"--- WEB EVIDENCE ---\n{evidence}\n--- END ---"
                ),
            },
        ],
        max_tokens=2048,
        temperature=0.1,
    )
    parsed = _parse_report_json(raw)
    # Only keep sources the tools actually returned — a model-invented
    # link is dropped, never shown to the user.
    allowed = set(seen_urls)
    kept_sources = [s for s in parsed["sources"] if s["link"] in allowed]
    if not kept_sources:
        # Fall back to the pages actually read, so the report still has
        # real links even when the model listed none.
        kept_sources = [
            {"title": _domain(u), "link": u} for u in seen_urls
        ]
    report = {
        "query": query,
        "overview": parsed["overview"],
        "reviews_good": parsed["reviews_good"],
        "reviews_bad": parsed["reviews_bad"],
        "menu_prices": parsed["menu_prices"],
        "competitors": parsed["competitors"],
        "ai_opportunity": parsed["ai_opportunity"],
        "sources": kept_sources,
        "pages": fetched_pages,
        "pages_read": pages_read,
        "searches": searches_done,
    }
    yield {"type": "report", "report": report}
    yield {"type": "done"}


def report_to_markdown(report: Dict[str, Any]) -> str:
    """Render a research report as Markdown for the chat agent."""
    lines = [f"## Research: {report.get('query', '')}", ""]
    lines.append(f"{report.get('overview', '')}")
    lines.append("")
    good = report.get("reviews_good") or []
    bad = report.get("reviews_bad") or []
    if good or bad:
        lines.append("### Reviews")
        for item in good:
            lines.append(f"- 👍 {item}")
        for item in bad:
            lines.append(f"- 👎 {item}")
        lines.append("")
    lines.append("### Menu & Prices")
    lines.append(f"{report.get('menu_prices', 'Not found')}")
    lines.append("")
    competitors = report.get("competitors") or []
    if competitors:
        lines.append("### Competitors")
        for item in competitors:
            lines.append(f"- {item}")
        lines.append("")
    lines.append("### AI Opportunity")
    lines.append(f"{report.get('ai_opportunity', 'Not found')}")
    lines.append("")
    sources = report.get("sources") or []
    if sources:
        lines.append("### Sources")
        for src in sources:
            lines.append(f"- [{src.get('title') or src.get('link')}]({src.get('link')})")
    return "\n".join(lines).strip()
