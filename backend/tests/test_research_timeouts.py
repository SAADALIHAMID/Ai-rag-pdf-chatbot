"""Tests for the research bounds added after the 9 Dec 2026 audit
(Blocker 2): a run that searched 15+ minutes and never finished, and
a client disconnect that left the run stuck in "processing" forever.

Covered here:
  (a) the follow-up search cap — a run cannot exceed
      RESEARCH_MAX_SEARCHES searches;
  (b) the overall timeout — a hung background job ends in error with
      a clear message;
  (c) the same timeout on the streamed endpoint;
  (d) a disconnected SSE stream marks the run error, not processing.

No real network: search/page/LLM are mocked, as in test_research.py.
Run:  .venv/bin/python -m pytest tests/test_research_timeouts.py -v
"""
import asyncio
import json
import time

from fastapi.testclient import TestClient

from app import store
from app.agents import researcher
from app.jobs import run_research_job
from app.llm import llm_client
from app.main import app

client = TestClient(app)

FAKE_RESULTS = [
    {
        "title": "Testville Guide",
        "link": "https://testville.example/guide",
        "snippet": "Testville has a population of 42,000 people.",
    },
    {
        "title": "Testville Reviews",
        "link": "https://testville.example/reviews",
        "snippet": "Visitors love Testville.",
    },
]

FAKE_REPORT_JSON = json.dumps(
    {
        "overview": "Testville is a town with 42,000 people.",
        "reviews_good": ["Friendly locals."],
        "reviews_bad": [],
        "menu_prices": "Not found",
        "competitors": [],
        "ai_opportunity": "No AI chatbot found.",
        "sources": [
            {"title": "Testville Guide", "link": "https://testville.example/guide"},
        ],
    }
)


async def _collect(query):
    out = []
    async for event in researcher.run_research(query):
        out.append(event)
    return out


def test_researcher_stops_at_search_cap(monkeypatch):
    """The model keeps asking for one more search, forever — the run
    still ends after RESEARCH_MAX_SEARCHES searches, with a report
    from the evidence gathered so far."""
    calls = {"searches": 0}

    def fake_search(q):
        calls["searches"] += 1
        return FAKE_RESULTS

    def fake_tools(messages, tools, max_tokens=2048, temperature=0.1):
        # The model keeps asking for more searches — two per round,
        # so the round cap (6) alone would allow 12+ searches and
        # only the search cap stops it.
        n = calls["searches"]
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{n}a",
                    "name": "web_search",
                    "arguments": {"query": "Testville more details"},
                },
                {
                    "id": f"c{n}b",
                    "name": "web_search",
                    "arguments": {"query": "Testville reviews"},
                },
            ],
        }

    monkeypatch.setattr(researcher, "search_web", fake_search)
    monkeypatch.setattr(researcher, "fetch_page", lambda url: "Some page text.")
    monkeypatch.setattr(llm_client, "complete_with_tools", fake_tools)
    monkeypatch.setattr(
        llm_client,
        "complete",
        lambda messages, max_tokens=2048, temperature=0.1: FAKE_REPORT_JSON,
    )

    events = list(asyncio.run(_collect("Testville")))
    report = next(e["report"] for e in events if e["type"] == "report")
    # 1 deterministic first search + 7 follow-ups, then the loop stops.
    assert report["searches"] == researcher.RESEARCH_MAX_SEARCHES
    assert calls["searches"] == researcher.RESEARCH_MAX_SEARCHES
    assert "Testville" in report["overview"]


def test_background_job_times_out(monkeypatch):
    """A research stream that never finishes is marked error after
    the timeout, with a clear message — never left processing."""

    async def _slow_research(query, context=None):
        yield {"type": "step", "step": "Searching…"}
        await asyncio.sleep(30)

    monkeypatch.setattr("app.agents.researcher.run_research", _slow_research)
    run = store.create_run("research", "Testville")
    asyncio.run(run_research_job(run["id"], "Testville", timeout_seconds=0.2))
    final = store.get_run(run["id"])
    assert final["status"] == "error"
    assert "took too long" in (final.get("error") or "")


def test_research_endpoint_times_out(monkeypatch):
    """The streamed endpoint ends a hung run with an error event and
    a terminal run status, not an endless stream."""

    async def _slow_research(query, context=None):
        yield {"type": "step", "step": "Searching…"}
        await asyncio.sleep(30)

    monkeypatch.setattr("app.agents.researcher.run_research", _slow_research)
    monkeypatch.setattr("app.main.RESEARCH_RUN_TIMEOUT_SECONDS", 0.3)
    resp = client.post("/api/research", json={"query": "Testville"})
    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "took too long" in resp.text


def test_research_sse_disconnect_marks_run_error(monkeypatch):
    """Closing the SSE stream mid-run marks the run error instead of
    leaving it in "processing" forever (the ResearchPanel would poll
    it forever)."""

    async def _slow_research(query, context=None):
        yield {"type": "step", "step": "Searching…"}
        await asyncio.sleep(60)

    monkeypatch.setattr("app.agents.researcher.run_research", _slow_research)
    before = {r["id"] for r in store.list_runs(agent="research", limit=100)}
    with client.stream("POST", "/api/research", json={"query": "Testville"}) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if "event: step" in line:
                break
    # The client is gone mid-run: poll until the run reaches a terminal
    # state (the server marks it on disconnect).
    deadline = time.monotonic() + 10
    final = None
    while time.monotonic() < deadline:
        new = [
            r
            for r in store.list_runs(agent="research", limit=100)
            if r["id"] not in before
        ]
        if new and new[0]["status"] != "processing":
            final = new[0]
            break
        time.sleep(0.1)
    assert final is not None, "run never reached a terminal state after disconnect"
    assert final["status"] == "error"
    assert "cancelled" in (final.get("error") or "").lower()
