"""Tests for multi-agent parallel sessions + background jobs.

What is under test: every agent run is saved (research,
CV analysis/match, agent chat); runs list/reopen/delete round-trip;
research runs in the background (202 + poll-to-done) and two jobs
overlap in time; everything falls back to memory when DATABASE_URL
is unset. The LLM and the web search are mocked — no real network
and no real Groq calls. SQLite stands in for Postgres in DB-mode tests.
Run:  .venv/bin/python -m pytest tests/test_multi_agent.py -v
"""
import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app import main as main_mod
from app import store
from app.agents import researcher as researcher_mod
from app.config import settings
from app.main import app

client = TestClient(app)

FAKE_REPORT = {
    "query": "restaurants",
    "overview": "Restaurant websites matter for first impressions.",
    "reviews_good": ["Bestia site shows the culture."],
    "reviews_bad": ["Some sites have stale hours."],
    "menu_prices": "Not found",
    "competitors": ["Yelp", "OpenTable"],
    "ai_opportunity": "A chatbot could answer menu questions.",
    "sources": [{"title": "BentoBox", "link": "https://getbento.com/"}],
    "pages_read": 1,
    "searches": 2,
}


async def _fake_research_ok(query, context=None):
    yield {"type": "step", "step": f"Searching the web for '{query}'…"}
    yield {"type": "report", "report": dict(FAKE_REPORT, query=query)}
    yield {"type": "done"}


# ---------------------------------------------------------------------------
# Store: runs CRUD (memory fallback + SQLite stand-in)
# ---------------------------------------------------------------------------


def test_runs_memory_fallback():
    assert store.is_persistent() is False
    run = store.create_run(
        "research", "restaurants", input_summary="restaurants", status="processing"
    )
    assert run["id"].startswith("run_")
    assert run["status"] == "processing"
    store.update_run(run["id"], step="Searching…", progress=20)
    store.update_run(
        run["id"],
        status="done",
        stage="Report ready",
        progress=100,
        result=dict(FAKE_REPORT),
        result_summary="1 sources — Restaurant websites matter",
    )
    got = store.get_run(run["id"])
    assert got["status"] == "done"
    assert got["result"]["query"] == "restaurants"
    assert got["steps"] == ["Searching…"]
    assert got["progress"] == 100
    assert any(r["id"] == run["id"] for r in store.list_runs())
    assert any(r["id"] == run["id"] for r in store.list_runs(agent="research"))
    assert not any(r["id"] == run["id"] for r in store.list_runs(agent="cv"))
    assert store.delete_run(run["id"]) is True
    assert store.get_run(run["id"]) is None
    assert store.delete_run(run["id"]) is False
    assert store.update_run("no-such-run", status="done") is None


def test_runs_sqlite_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/runs.db")
    assert store.is_persistent() is True
    run = store.create_run("cv", "CV analysis — cv.pdf", input_summary="cv.pdf")
    store.update_run(
        run["id"],
        status="done",
        result={"overall_score": 82},
        result_summary="Score 82/100",
    )
    got = store.get_run(run["id"])
    assert got["result"]["overall_score"] == 82
    listed = store.list_runs(agent="cv")
    assert [r["id"] for r in listed] == [run["id"]]
    assert "result" not in listed[0]  # list view omits the full result
    assert store.delete_run(run["id"]) is True


# ---------------------------------------------------------------------------
# Runs API: list / reopen / delete
# ---------------------------------------------------------------------------


def test_runs_api_crud(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/api.db")
    run = store.create_run(
        "research", "restaurants", status="done",
        result=dict(FAKE_REPORT), result_summary="1 sources — …",
    )
    listed = client.get("/api/runs")
    assert listed.status_code == 200
    assert any(r["id"] == run["id"] for r in listed.json())
    filtered = client.get("/api/runs", params={"agent": "cv"})
    assert filtered.status_code == 200
    assert not any(r["id"] == run["id"] for r in filtered.json())
    got = client.get(f"/api/runs/{run['id']}")
    assert got.status_code == 200
    assert got.json()["result"]["query"] == "restaurants"
    assert client.get("/api/runs/nope").status_code == 404
    assert client.delete("/api/runs/nope").status_code == 404
    assert client.get("/api/jobs/nope").status_code == 404
    deleted = client.delete(f"/api/runs/{run['id']}")
    assert deleted.status_code == 200
    assert client.get(f"/api/runs/{run['id']}").status_code == 404


# ---------------------------------------------------------------------------
# Research: SSE run is saved + background job 202 + poll-to-done
# ---------------------------------------------------------------------------


def test_sse_research_creates_saved_run(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/sse.db")
    # The SSE endpoint drives run_research through the shared driver in
    # app.jobs (which lazily imports it from app.agents.researcher),
    # so the fake goes on the researcher module, not app.main.
    monkeypatch.setattr(researcher_mod, "run_research", _fake_research_ok)
    with client.stream(
        "POST", "/api/research", json={"query": "restaurants"}
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "BentoBox" in text
    runs = client.get("/api/runs", params={"agent": "research"}).json()
    assert len(runs) == 1
    assert runs[0]["status"] == "done"
    assert runs[0]["result_summary"].startswith("1 sources")
    detail = client.get(f"/api/runs/{runs[0]['id']}").json()
    assert detail["result"]["overview"].startswith("Restaurant websites")


def test_background_research_job_202_and_poll(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/bg.db")
    monkeypatch.setattr(researcher_mod, "run_research", _fake_research_ok)
    resp = client.post(
        "/api/research", json={"query": "restaurants", "background": True}
    )
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]
    assert resp.json()["agent"] == "research"
    job = None
    for _ in range(40):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.25)
    assert job["status"] == "done", job
    assert job["result"]["query"] == "restaurants"
    assert job["progress"] == 100
    # The same id reopens the saved run.
    run = client.get(f"/api/runs/{job_id}").json()
    assert run["result"]["sources"][0]["link"] == "https://getbento.com/"


def test_background_research_job_failure_is_recorded(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/bgfail.db")

    async def _failing_research(query, context=None):
        yield {"type": "step", "step": "Searching…"}
        raise RuntimeError("GROQ_API_KEY is not set")

    monkeypatch.setattr(researcher_mod, "run_research", _failing_research)
    resp = client.post(
        "/api/research", json={"query": "restaurants", "background": True}
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    job = None
    for _ in range(40):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.25)
    assert job["status"] == "error", job
    assert "GROQ_API_KEY" in (job["error"] or "")


def test_two_background_research_jobs_overlap(monkeypatch, tmp_path):
    """Two research jobs started back-to-back run at the same time:
    their work windows overlap. (The lock that used to serialize
    agents is gone — a second job no longer waits for the first.)

    Proven at the coroutine level with asyncio.gather: the TestClient
    portal only runs its loop during request windows, so an
    asyncio.sleep inside a background task never fires between
    requests — a portal artifact, not an app bug. In production
    (uvicorn, loop always running) the same jobs complete the same
    way; the HTTP-level 202 acceptance is covered by the test above.
    """
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/overlap.db")
    timings = {}

    async def _slow_research(query, context=None):
        timings[query] = {"start": time.monotonic()}
        yield {"type": "step", "step": f"Searching the web for '{query}'…"}
        await asyncio.sleep(0.6)
        # NOTE: record "end" here — the consumer returns after the
        # report event, so anything after the report yield never runs.
        timings[query]["end"] = time.monotonic()
        yield {"type": "report", "report": dict(FAKE_REPORT, query=query)}
        yield {"type": "done"}

    monkeypatch.setattr(researcher_mod, "run_research", _slow_research)
    from app.jobs import run_research_job

    run_a = store.create_run("research", "restaurants", status="queued")
    run_b = store.create_run("research", "cafes", status="queued")

    async def _run_both():
        await asyncio.gather(
            run_research_job(run_a["id"], "restaurants", None),
            run_research_job(run_b["id"], "cafes", None),
        )

    started = time.monotonic()
    asyncio.run(_run_both())
    elapsed = time.monotonic() - started
    # B started before A finished: the two jobs overlapped.
    assert timings["cafes"]["start"] < timings["restaurants"]["end"]
    assert timings["restaurants"]["start"] < timings["cafes"]["end"]
    # And the pair finished in ~0.6s, not ~1.2s.
    assert elapsed < 1.1, f"jobs ran sequentially: {elapsed:.1f}s"
    assert store.get_run(run_a["id"])["status"] == "done"
    assert store.get_run(run_b["id"])["status"] == "done"
    assert store.get_run(run_a["id"])["result"]["query"] == "restaurants"


# ---------------------------------------------------------------------------
# CV: analysis + JD match create saved runs
# ---------------------------------------------------------------------------


def _fake_pages():
    return [
        {"text": "Saad Ali Hamid\nAI Automation Developer at Tkxel\nPython, FastAPI, LangChain, LangGraph, Docker."}
    ]


def test_cv_analysis_creates_saved_run(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/cv.db")
    monkeypatch.setattr(
        main_mod, "parse_document",
        lambda contents, filename: (_fake_pages(), 1, "abc123"),
    )
    monkeypatch.setattr(
        main_mod, "analyze_cv_text",
        lambda *a, **k: {"overall_score": 82, "doc_id": "cv_test1"},
    )
    resp = client.post(
        "/api/cv/analyze",
        files={"file": ("cv.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    runs = client.get("/api/runs", params={"agent": "cv"}).json()
    assert len(runs) == 1
    assert runs[0]["status"] == "done"
    assert runs[0]["result_summary"] == "Score 82/100"
    detail = client.get(f"/api/runs/{runs[0]['id']}").json()
    assert detail["result"]["overall_score"] == 82


def test_cv_match_creates_saved_run(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/cvm.db")
    monkeypatch.setattr(main_mod, "get_cv_text", lambda doc_id: "Saad, Python, FastAPI.")
    monkeypatch.setattr(
        main_mod, "match_jd_against_cv",
        lambda *a, **k: {"match_score": 71, "role_title": "AI Engineer"},
    )
    resp = client.post(
        "/api/cv/analyze/cv_test1/match",
        json={"job_description": "AI Engineer needed. Python, FastAPI, LangChain required."},
    )
    assert resp.status_code == 200, resp.text
    runs = client.get("/api/runs", params={"agent": "cv"}).json()
    assert len(runs) == 1
    assert runs[0]["result_summary"] == "Match 71/100"
    assert client.get(f"/api/runs/{runs[0]['id']}").json()["result"]["match_score"] == 71


# ---------------------------------------------------------------------------
# Agent chat: answers are saved as runs
# ---------------------------------------------------------------------------


def test_agent_chat_creates_saved_run(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/agent.db")
    monkeypatch.setattr(
        main_mod, "run_agent",
        lambda *a, **k: {
            "answer": "DocuMind has one main agent.",
            "intent": "general_chat",
            "steps": [{"node": "general_chat_agent", "message": "answered"}],
            "sources": [],
            "verification": {"status": "general chat — nothing to verify"},
        },
    )
    resp = client.post("/api/agent/chat", json={"message": "how many agents do u have"})
    assert resp.status_code == 200, resp.text
    runs = client.get("/api/runs", params={"agent": "general_chat"}).json()
    assert len(runs) == 1
    assert runs[0]["status"] == "done"
    detail = client.get(f"/api/runs/{runs[0]['id']}").json()
    assert "one main agent" in detail["result"]["answer"]
