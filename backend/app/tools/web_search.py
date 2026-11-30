"""
Web search + page reading tools (Phase 3 — Agentic Roadmap).

Search chain, in order:
  1. Tavily (``tavily-python``) — first, when TAVILY_API_KEY is set
     (Saad's choice 30 Nov 2026: Tavily's results are more on-topic
     than DuckDuckGo's).
  2. DuckDuckGo (``duckduckgo-search``, free, no key) — fallback when
     Tavily fails, is rate-limited, or returns nothing; and the only
     provider when no Tavily key is set.

Page reading: ``httpx`` fetches the page (15 s timeout, 2 MB cap) and
``trafilatura`` extracts the clean article text (ads / menus stripped).
All functions are synchronous — callers run them in a thread so the
FastAPI event loop stays free. No function here raises for a bad page:
a failed fetch returns an empty string and the caller moves on.
"""
import logging
from typing import Any, Dict, List, Optional

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# One search returns at most this many results (roadmap: top 5-10).
DEFAULT_MAX_RESULTS = 8
# Page fetch: give up after this long, and never download more than this.
FETCH_TIMEOUT_SECONDS = 15.0
FETCH_MAX_BYTES = 2 * 1024 * 1024
# Keep at most this much extracted text per page (the researcher caps the
# total evidence separately).
PAGE_TEXT_MAX_CHARS = 20000


def _normalize_results(raw: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Normalize DuckDuckGo / Tavily rows to {title, link, snippet}."""
    results: List[Dict[str, str]] = []
    seen = set()
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        # DuckDuckGo uses "href", Tavily uses "url" / "link".
        link = str(
            item.get("link") or item.get("url") or item.get("href") or ""
        ).strip()
        if not link or link in seen:
            continue
        seen.add(link)
        title = str(item.get("title") or "").strip()
        snippet = str(
            item.get("snippet") or item.get("content") or item.get("body") or ""
        ).strip()
        results.append({"title": title, "link": link, "snippet": snippet})
    return results


def _search_duckduckgo(query: str, max_results: int) -> List[Dict[str, str]]:
    """DuckDuckGo text search. Tries backends in order — "auto" first
    (best results), then "lite" (a lighter endpoint that works from
    networks where the default backend is blocked). Raises on failure
    so the caller can fall back to Tavily; returns [] only when the
    search genuinely found nothing on every backend."""
    from duckduckgo_search import DDGS

    last_error: Optional[Exception] = None
    for backend in ("auto", "lite"):
        try:
            with DDGS() as ddgs:
                raw = ddgs.text(keywords=query, max_results=max_results, backend=backend)
            results = _normalize_results(list(raw or []))
            if results:
                return results
        except Exception as e:
            last_error = e
            logger.info(f"DuckDuckGo backend {backend!r} failed for {query!r}: {e}")
    if last_error is not None:
        raise last_error
    return []


def _search_tavily(query: str, max_results: int) -> List[Dict[str, str]]:
    """Tavily hosted search. Raises when no key is set or the call fails."""
    if not settings.TAVILY_API_KEY:
        raise RuntimeError("Tavily is not configured (no TAVILY_API_KEY).")
    from tavily import TavilyClient

    client = TavilyClient(api_key=settings.TAVILY_API_KEY)
    response = client.search(
        query=query, max_results=max_results, search_depth="basic"
    )
    return _normalize_results(response.get("results", []))


def search_web(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> List[Dict[str, str]]:
    """Search the web for ``query``. Returns up to ``max_results`` rows of
    {title, link, snippet}. Tavily first when a key is set; DuckDuckGo
    as the fallback (and the only provider when no key is set).
    Returns [] (never raises) when every provider fails."""
    query = (query or "").strip()
    if not query:
        return []
    if settings.TAVILY_API_KEY:
        try:
            results = _search_tavily(query, max_results)
            if results:
                return results[:max_results]
            logger.info(f"Tavily returned nothing for {query!r}; trying DuckDuckGo.")
        except Exception as e:
            logger.warning(f"Tavily search failed for {query!r}: {e}")
    try:
        results = _search_duckduckgo(query, max_results)
        if results:
            return results[:max_results]
        logger.info(f"DuckDuckGo returned nothing for {query!r}.")
    except Exception as e:
        logger.warning(f"DuckDuckGo search failed for {query!r}: {e}")
    return []


def fetch_page(url: str) -> str:
    """Fetch ``url`` and return its clean article text (trafilatura).

    Returns "" when the page cannot be fetched or has no extractable
    text. Never raises.
    """
    url = (url or "").strip()
    if not url:
        return ""
    try:
        with httpx.Client(
            timeout=FETCH_TIMEOUT_SECONDS,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
                )
            },
        ) as client:
            with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    logger.info(f"fetch_page {url}: HTTP {resp.status_code}")
                    return ""
                chunks = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > FETCH_MAX_BYTES:
                        break
                    chunks.append(chunk)
                raw_html = b"".join(chunks)
    except Exception as e:
        logger.info(f"fetch_page failed for {url}: {e}")
        return ""
    try:
        import trafilatura

        text = trafilatura.extract(
            raw_html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        )
    except Exception as e:
        logger.info(f"trafilatura failed for {url}: {e}")
        return ""
    if not text:
        return ""
    return text.strip()[:PAGE_TEXT_MAX_CHARS]
