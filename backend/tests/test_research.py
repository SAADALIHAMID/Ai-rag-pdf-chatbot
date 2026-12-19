"""Tests for the Phase 3 Web Search Agent.

No real network for search/page/LLM: DuckDuckGo, httpx/trafilatura and
the Groq client are all mocked. The one live check (real DuckDuckGo +
real Groq on "Veracruz All Natural") runs separately as a script, not
in this suite.
Run:  .venv/bin/python -m pytest tests/ -v
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app import tools as _tools_pkg  # noqa: F401  (package import sanity)
from app.agents import researcher
from app.llm import llm_client
from app.main import app
from app.tools import web_search as ws

client = TestClient(app)

FAKE_RESULTS = [
    {
        "title": "Veracruz All Natural - Austin TX",
        "link": "https://veracruzallnatural.com/",
        "snippet": "Authentic tacos in Austin, Texas. Open daily.",
    },
    {
        "title": "Veracruz All Natural reviews - Yelp",
        "link": "https://www.yelp.com/biz/veracruz-all-natural-austin",
        "snippet": "Rated 4.5 stars. Migas poblanas tacos are a must.",
    },
]

FAKE_REPORT_JSON = json.dumps(
    {
        "overview": "Veracruz All Natural is a taco truck in Austin, Texas.",
        "reviews_good": ["Migas poblanas tacos are excellent."],
        "reviews_bad": ["Long lines at lunchtime."],
        "menu_prices": "Tacos $4-6, migas poblanas $5.50.",
        "competitors": ["Torchy's Tacos — bigger chain, similar tacos."],
        "ai_opportunity": "No AI chatbot found on the site; an ordering assistant would help.",
        "sources": [
            {"title": "Veracruz All Natural - Austin TX", "link": "https://veracruzallnatural.com/"},
            {"title": "Invented Source", "link": "https://invented.example.com/"},
        ],
    }
)


def test_search_web_duckduckgo_first(monkeypatch):
    """With no Tavily key, DuckDuckGo results are returned normalized;
    Tavily not touched."""
    import duckduckgo_search

    calls = {}

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def text(self, keywords, max_results, backend="auto"):
            calls["q"] = keywords
            return [
                {"title": "A", "href": "https://a.example/", "body": "snip A"},
                {"title": "B", "href": "https://b.example/", "body": "snip B"},
            ]

    monkeypatch.setattr(duckduckgo_search, "DDGS", FakeDDGS)
    monkeypatch.setattr("app.tools.web_search.settings.TAVILY_API_KEY", "")
    results = ws.search_web("veracruz austin")
    assert calls["q"] == "veracruz austin"
    assert len(results) == 2
    assert results[0] == {"title": "A", "link": "https://a.example/", "snippet": "snip A"}


def test_search_web_tavily_first_when_key_set(monkeypatch):
    """With a Tavily key set, Tavily is tried first and DuckDuckGo is
    never called when Tavily returns results."""
    import duckduckgo_search

    class MustNotBeCalledDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def text(self, *a, **k):
            raise AssertionError("DuckDuckGo must not be called when Tavily succeeds")

    class FakeTavily:
        def __init__(self, api_key):
            self.api_key = api_key

        def search(self, query, max_results, search_depth):
            return {"results": [{"title": "T", "url": "https://t.example/", "content": "t snip"}]}

    monkeypatch.setattr(duckduckgo_search, "DDGS", MustNotBeCalledDDGS)
    monkeypatch.setattr("app.tools.web_search.settings.TAVILY_API_KEY", "test-key")
    import tavily

    monkeypatch.setattr(tavily, "TavilyClient", FakeTavily)
    results = ws.search_web("something")
    assert results == [{"title": "T", "link": "https://t.example/", "snippet": "t snip"}]


def test_search_web_falls_back_to_duckduckgo(monkeypatch):
    """When Tavily raises and a key is set, DuckDuckGo is used."""
    import duckduckgo_search

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def text(self, keywords, max_results, backend="auto"):
            return [
                {"title": "A", "href": "https://a.example/", "body": "snip A"},
            ]

    class FailingTavily:
        def __init__(self, api_key):
            self.api_key = api_key

        def search(self, *a, **k):
            raise RuntimeError("tavily down")

    monkeypatch.setattr(duckduckgo_search, "DDGS", FakeDDGS)
    monkeypatch.setattr("app.tools.web_search.settings.TAVILY_API_KEY", "test-key")
    import tavily

    monkeypatch.setattr(tavily, "TavilyClient", FailingTavily)
    results = ws.search_web("something")
    assert results == [{"title": "A", "link": "https://a.example/", "snippet": "snip A"}]


def test_search_web_empty_when_all_fail(monkeypatch):
    """Both providers failing -> [] (never raises)."""
    import duckduckgo_search

    class FailingDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def text(self, *a, **k):
            raise RuntimeError("boom")

    class FailingTavily:
        def __init__(self, api_key):
            self.api_key = api_key

        def search(self, *a, **k):
            raise RuntimeError("tavily boom")

    monkeypatch.setattr(duckduckgo_search, "DDGS", FailingDDGS)
    monkeypatch.setattr("app.tools.web_search.settings.TAVILY_API_KEY", "test-key")
    import tavily

    monkeypatch.setattr(tavily, "TavilyClient", FailingTavily)
    assert ws.search_web("something") == []


def test_fetch_page_extracts_text(monkeypatch):
    """httpx + trafilatura produce clean text; bad status -> ''."""
    import httpx as _httpx

    class FakeStream:
        def __init__(self, status=200):
            self.status_code = status

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_bytes(self, chunk_size=65536):
            yield b"<html><body><p>Tasty tacos for $5.</p></body></html>"

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url):
            return FakeStream()

    monkeypatch.setattr(_httpx, "Client", FakeClient)
    text = ws.fetch_page("https://example.com/menu")
    assert "Tasty tacos" in text
    assert "<html>" not in text


def test_fetch_page_bad_status(monkeypatch):
    import httpx as _httpx

    class FakeStream:
        status_code = 404

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_bytes(self, chunk_size=65536):
            yield b""

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url):
            return FakeStream()

    monkeypatch.setattr(_httpx, "Client", FakeClient)
    assert ws.fetch_page("https://example.com/nope") == ""


def _fake_tool_loop(monkeypatch):
    """Drive the researcher: search -> fetch -> stop; synthesis = canned JSON."""
    calls = {"rounds": 0}

    def fake_complete_with_tools(messages, tools, max_tokens=2048, temperature=0.1):
        calls["rounds"] += 1
        if calls["rounds"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "web_search",
                        "arguments": {"query": "Veracruz All Natural Austin reviews"},
                    }
                ],
            }
        if calls["rounds"] == 2:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "fetch_page",
                        "arguments": {"url": "https://veracruzallnatural.com/"},
                    }
                ],
            }
        return {"content": "I have enough evidence.", "tool_calls": []}

    monkeypatch.setattr(
        researcher, "search_web", lambda q: FAKE_RESULTS
    )
    monkeypatch.setattr(
        researcher, "fetch_page", lambda url: "Veracruz All Natural serves tacos in Austin. Migas poblanas $5.50. Open 8am-9pm."
    )
    monkeypatch.setattr(
        llm_client, "complete_with_tools", fake_complete_with_tools
    )
    monkeypatch.setattr(
        llm_client, "complete", lambda messages, max_tokens=2048, temperature=0.1, **kw: FAKE_REPORT_JSON
    )
    return calls


def test_researcher_full_run(monkeypatch):
    _fake_tool_loop(monkeypatch)
    events = list(asyncio.run(_collect(monkeypatch)))

    kinds = [e["type"] for e in events]
    assert kinds[0] == "step"
    assert "report" in kinds
    report = next(e["report"] for e in events if e["type"] == "report")
    assert report["query"] == "Veracruz All Natural"
    assert "Austin" in report["overview"]
    assert report["reviews_good"] == ["Migas poblanas tacos are excellent."]
    assert report["pages_read"] == 1
    # 2 searches: the deterministic first search + the LLM's web_search.
    assert report["searches"] == 2
    # The invented source link must be dropped — only tool-returned URLs survive.
    assert all(
        s["link"] in ("https://veracruzallnatural.com/", "https://www.yelp.com/biz/veracruz-all-natural-austin")
        for s in report["sources"]
    )
    assert not any("invented.example.com" in s["link"] for s in report["sources"])


async def _collect(monkeypatch):
    out = []
    async for event in researcher.run_research("Veracruz All Natural"):
        out.append(event)
    return out


def test_researcher_respects_page_cap(monkeypatch):
    """More fetch_page calls than RESEARCH_MAX_PAGES -> extra pages skipped."""
    monkeypatch.setattr(
        researcher, "search_web", lambda q: FAKE_RESULTS
    )
    monkeypatch.setattr(
        researcher, "fetch_page", lambda url: "Some page text about tacos."
    )
    monkeypatch.setattr(
        "app.agents.researcher.settings.RESEARCH_MAX_PAGES", 1
    )

    def fake_tools(messages, tools, max_tokens=2048, temperature=0.1):
        if not hasattr(fake_tools, "n"):
            fake_tools.n = 0
        fake_tools.n += 1
        if fake_tools.n <= 3:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{fake_tools.n}",
                        "name": "fetch_page",
                        "arguments": {"url": f"https://page{fake_tools.n}.example/"},
                    }
                ],
            }
        return {"content": "done", "tool_calls": []}

    monkeypatch.setattr(llm_client, "complete_with_tools", fake_tools)
    monkeypatch.setattr(
        llm_client, "complete", lambda messages, max_tokens=2048, temperature=0.1, **kw: FAKE_REPORT_JSON
    )
    events = list(asyncio.run(_collect(monkeypatch)))
    report = next(e["report"] for e in events if e["type"] == "report")
    assert report["pages_read"] == 1
    monkeypatch.setattr(
        "app.agents.researcher.settings.RESEARCH_MAX_PAGES", 5
    )


def test_research_endpoint_sse(monkeypatch):
    """POST /api/research streams step + report events (researcher mocked)."""
    _fake_tool_loop(monkeypatch)
    resp = client.post("/api/research", json={"query": "Veracruz All Natural"})
    assert resp.status_code == 200
    body = resp.text
    assert "event: step" in body
    assert "event: report" in body
    assert "Veracruz All Natural" in body


def test_research_endpoint_validation():
    assert client.post("/api/research", json={"query": "  "}).status_code == 400
    assert client.post("/api/research", json={"query": "x" * 501}).status_code == 400
