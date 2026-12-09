"""Tests for general chat + saved sessions (Phase 5).

The LLM, the web search and the Groq stream are all mocked — no real
network and no real Groq calls. What is under test: the router sends
general questions to general_chat (not the research report), the
general-chat node answers directly (web search only when the LLM says
fresh info is needed), the SSE endpoint streams tokens and saves both
messages, session CRUD round-trips, and the store falls back to
memory when DATABASE_URL is unset. SQLite stands in for Postgres in
DB-mode tests (same SQLAlchemy code path).
Run:  .venv/bin/python -m pytest tests/test_general_chat.py -v
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app import store
from app.agents import general_chat as general_chat_mod
from app.agents import router as router_mod
from app.config import settings
from app.cv_analyzer import (
    _cv_text_path,
    _write_cache,
    delete_cv_artifacts,
    get_cached_cv_analysis,
    get_cv_text,
    store_cv_text,
)
from app.cv_rebuild import get_rebuilt_pdf
from app.llm import llm_client
from app import main as main_mod
from app.main import app

client = TestClient(app)


def _fake_complete_factory(calls=None):
    """Fake Groq replies: router, search decision, general answer."""

    def fake_complete(messages, max_tokens=1024, temperature=0.1):
        system = "".join(m.get("content", "") for m in messages if m.get("role") == "system")
        user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        if calls is not None:
            calls.append({"system": system, "user": user})
        if "route a user's message" in system:
            text = user.lower()
            if "how many agents" in text or "what can you do" in text:
                return json.dumps({"intent": "general_chat"})
            if "research" in text:
                return json.dumps({"intent": "research"})
            return json.dumps({"intent": "qa"})
        if "needs current information" in system:
            text = user.lower()
            needs = any(w in text for w in ("latest", "weather", "news", "today", "price"))
            return json.dumps({"needs_search": needs})
        return (
            "DocuMind has one main agent with specialist agents for "
            "documents, summaries, research and comparison."
        )

    return fake_complete


@pytest.fixture(autouse=True)
def _fake_llm(monkeypatch):
    monkeypatch.setattr(llm_client, "complete", _fake_complete_factory())


@pytest.fixture(autouse=True)
def _no_docs(monkeypatch):
    monkeypatch.setattr(router_mod.vector_store, "get_all_documents", lambda: [])


# ---------------------------------------------------------------------------
# Router: general questions go to general_chat, not research
# ---------------------------------------------------------------------------


def test_classify_general_chat():
    assert router_mod._classify("how many agents do u have", False)["intent"] == "general_chat"
    assert router_mod._classify("what can you do?", False)["intent"] == "general_chat"


def test_heuristic_general_chat_fallback(monkeypatch):
    """When the LLM call fails, meta questions still route to chat —
    and the old no-docs default (research) is unchanged otherwise."""
    monkeypatch.setattr(
        llm_client, "complete", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no key"))
    )
    assert router_mod._classify("how many agents do you have?", False)["intent"] == "general_chat"
    assert router_mod._classify("What is in the contract?", False)["intent"] == "research"


def test_general_chat_path_end_to_end():
    result = router_mod.run_agent("how many agents do u have")
    assert result["intent"] == "general_chat"
    assert "main agent" in result["answer"]
    assert result["sources"] == []
    # No fact-checker for general chat (nothing to verify).
    assert not any(s["node"] == "fact_checker" for s in result["steps"])
    assert any(s["node"] == "general_chat_agent" for s in result["steps"])
    assert result["verification"]["status"].startswith("general chat")


def test_general_chat_with_history():
    history = [
        {"role": "user", "content": "My name is Saad."},
        {"role": "assistant", "content": "Nice to meet you, Saad."},
    ]
    result = router_mod.run_agent("how many agents do u have", history=history)
    assert result["intent"] == "general_chat"
    assert "main agent" in result["answer"]


# ---------------------------------------------------------------------------
# General chat: web search only when the LLM says fresh info is needed
# ---------------------------------------------------------------------------


def test_general_chat_no_search_for_general_question(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", _fake_complete_factory(calls))
    searched = []

    def _no_search(query, max_results=8):
        searched.append(query)
        return []

    monkeypatch.setattr(general_chat_mod, "search_web", _no_search)
    result = general_chat_mod.run_general_chat("how many agents do u have")
    assert result["searched"] is False
    assert searched == []
    assert "main agent" in result["answer"]


def test_general_chat_searches_when_fresh_info_needed(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", _fake_complete_factory(calls))

    def _fake_search(query, max_results=8):
        return [
            {
                "title": "AI News",
                "link": "https://example.com/ai",
                "snippet": "A new model was released today.",
            }
        ]

    monkeypatch.setattr(general_chat_mod, "search_web", _fake_search)
    result = general_chat_mod.run_general_chat("what is the latest news about AI?")
    assert result["searched"] is True
    assert result["web_results"][0]["link"] == "https://example.com/ai"
    # The search evidence reached the answer call.
    answer_call = [c for c in calls if "main assistant" in c["system"]][0]
    assert "example.com/ai" in answer_call["user"]


# ---------------------------------------------------------------------------
# Streaming: llm_client.stream_complete yields tokens
# ---------------------------------------------------------------------------


class _FakeDelta:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.delta = _FakeDelta(content)


class _FakeChunk:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def create(self, **kwargs):
        assert kwargs.get("stream") is True
        return [_FakeChunk("Hello "), _FakeChunk("world")]


class _FakeChat:
    completions = _FakeCompletions()


class _FakeGroqClient:
    chat = _FakeChat()


def test_stream_complete_yields_tokens(monkeypatch):
    monkeypatch.setattr(llm_client, "get_client", lambda: _FakeGroqClient())

    async def _collect():
        return [t async for t in llm_client.stream_complete([{"role": "user", "content": "hi"}])]

    assert "".join(asyncio.run(_collect())) == "Hello world"


def test_stream_complete_no_key_raises(monkeypatch):
    monkeypatch.setattr(llm_client, "get_client", lambda: None)

    async def _collect():
        return [t async for t in llm_client.stream_complete([{"role": "user", "content": "hi"}])]

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        asyncio.run(_collect())


# ---------------------------------------------------------------------------
# Sessions: CRUD + fallback without DATABASE_URL (memory mode)
# ---------------------------------------------------------------------------


def test_store_memory_fallback():
    assert store.is_persistent() is False
    session = store.create_session()
    assert session["title"] == "New chat"
    store.add_message(session["id"], "user", "what is python?")
    store.add_message(session["id"], "assistant", "Python is a programming language.")
    data = store.get_session(session["id"])
    assert data["title"] == "what is python?"
    assert [m["role"] for m in data["messages"]] == ["user", "assistant"]
    assert any(s["id"] == session["id"] for s in store.list_sessions())
    assert store.delete_session(session["id"]) is True
    assert store.get_session(session["id"]) is None
    assert store.delete_session(session["id"]) is False


def test_add_message_unknown_session_raises():
    with pytest.raises(KeyError):
        store.add_message("no-such-session", "user", "hello")


# ---------------------------------------------------------------------------
# Sessions: SQLite stand-in for Postgres (same SQLAlchemy code path)
# ---------------------------------------------------------------------------


def test_store_sqlite_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/chat.db")
    assert store.is_persistent() is True
    session = store.create_session()
    store.add_message(session["id"], "user", "hello there, how are you?")
    store.add_message(session["id"], "assistant", "I am fine, thanks.")
    data = store.get_session(session["id"])
    assert data["title"] == "hello there, how are you?"
    assert len(data["messages"]) == 2
    assert len(store.list_sessions()) == 1
    assert store.delete_session(session["id"]) is True
    assert store.get_session(session["id"]) is None


# ---------------------------------------------------------------------------
# Sessions: HTTP endpoints (SSE message streams + saves history)
# ---------------------------------------------------------------------------


def test_session_endpoints_crud(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/api.db")
    resp = client.post("/api/chat/sessions", json={})
    assert resp.status_code == 201
    session_id = resp.json()["id"]
    assert resp.json()["title"] == "New chat"

    listed = client.get("/api/chat/sessions")
    assert listed.status_code == 200
    assert any(s["id"] == session_id for s in listed.json())

    got = client.get(f"/api/chat/sessions/{session_id}")
    assert got.status_code == 200
    assert got.json()["messages"] == []

    assert client.get("/api/chat/sessions/nope").status_code == 404
    assert client.delete("/api/chat/sessions/nope").status_code == 404

    deleted = client.delete(f"/api/chat/sessions/{session_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/chat/sessions/{session_id}").status_code == 404


def test_session_message_streams_and_saves(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/sse.db")
    monkeypatch.setattr(
        main_mod, "_classify", lambda q, has_docs, doc_ids=None: {"intent": "general_chat"}
    )

    async def fake_stream(question, history=None):
        yield "Hello "
        yield "there."

    monkeypatch.setattr(main_mod, "stream_general_chat", fake_stream)

    session_id = client.post("/api/chat/sessions", json={}).json()["id"]
    with client.stream(
        "POST",
        f"/api/chat/sessions/{session_id}/message",
        json={"message": "how many agents do u have?"},
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "general_chat" in text  # intent event
    assert "Hello " in text and "there." in text  # token events
    assert '"event": "done"' in text or "done" in text

    # Reopening the session restores both messages.
    data = client.get(f"/api/chat/sessions/{session_id}").json()
    assert len(data["messages"]) == 2
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][0]["content"] == "how many agents do u have?"
    assert data["messages"][1]["role"] == "assistant"
    assert data["messages"][1]["content"] == "Hello there."
    assert data["title"] == "how many agents do u have?"


def test_session_message_validation():
    session_id = client.post("/api/chat/sessions", json={}).json()["id"]
    try:
        assert (
            client.post(
                f"/api/chat/sessions/{session_id}/message", json={"message": "  "}
            ).status_code
            == 400
        )
        assert (
            client.post(
                f"/api/chat/sessions/{session_id}/message",
                json={"message": "x" * 2001},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/chat/sessions/nope/message", json={"message": "hi"}
            ).status_code
            == 404
        )
    finally:
        client.delete(f"/api/chat/sessions/{session_id}")


def test_health_reports_chat_persistence(monkeypatch, tmp_path):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["chat_persistent"] is False
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/h.db")
    assert client.get("/api/health").json()["chat_persistent"] is True


# ---------------------------------------------------------------------------
# CV artifacts: Postgres (SQLite stand-in) round-trip + file fallback
# ---------------------------------------------------------------------------


def test_cv_artifacts_db_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/cv.db")
    store_cv_text("cv_db1", "Saad worked at Tkxel from Jan 2025 to Nov 2026.")
    assert get_cv_text("cv_db1").startswith("Saad worked")
    _write_cache("cv_db1", {"overall_score": 80, "doc_id": "cv_db1"})
    cached = get_cached_cv_analysis("cv_db1")
    assert cached["overall_score"] == 80 and cached["cached"] is True
    store.upsert_cv_artifact(
        "cv_db1", rebuilt_pdf=b"%PDF-1.4 fake", rebuilt_filename="CV-Rebuilt-Saad.pdf"
    )
    pdf, name = get_rebuilt_pdf("cv_db1")
    assert pdf == b"%PDF-1.4 fake" and name == "CV-Rebuilt-Saad.pdf"
    delete_cv_artifacts("cv_db1")
    with pytest.raises(FileNotFoundError):
        get_cv_text("cv_db1")


def test_cv_text_file_fallback_when_db_has_no_row(monkeypatch, tmp_path):
    """A CV analyzed before the database existed still loads: the DB
    is checked first, then the file cache."""
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/cv2.db")
    path = _cv_text_path("cv_old")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("Old file text", encoding="utf-8")
    assert get_cv_text("cv_old") == "Old file text"


# ---------------------------------------------------------------------------
# Agent path in the session endpoint: live step events + 120s timeout
# ---------------------------------------------------------------------------


def test_session_message_agent_path_streams_steps(monkeypatch, tmp_path):
    """An agent intent streams step events (not silence) and saves the
    finished answer — the parallel-chat fix, server side."""
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/agent.db")
    monkeypatch.setattr(
        main_mod, "_classify", lambda q, has_docs, doc_ids=None: {"intent": "research"}
    )

    async def fake_agent_stream(question, doc_ids=None, history=None):
        yield {"type": "step", "node": "router", "step": "Router chose research."}
        yield {"type": "step", "node": "research_agent", "step": "Searching the web…"}
        yield {
            "type": "result",
            "result": {
                "answer": "Veracruz is a taco place.",
                "intent": "research",
                "steps": [],
                "sources": [],
                "verification": {},
            },
        }

    monkeypatch.setattr(main_mod, "run_agent_stream", fake_agent_stream)

    session_id = client.post("/api/chat/sessions", json={}).json()["id"]
    with client.stream(
        "POST",
        f"/api/chat/sessions/{session_id}/message",
        json={"message": "Research Veracruz All Natural"},
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "Router chose research." in text
    assert "Searching the web" in text
    assert "Veracruz is a taco place." in text

    data = client.get(f"/api/chat/sessions/{session_id}").json()
    assert len(data["messages"]) == 2
    assert data["messages"][1]["content"] == "Veracruz is a taco place."


def test_session_message_agent_timeout(monkeypatch, tmp_path):
    """A hung agent run ends with a clear error instead of spinning
    forever — and saves no assistant message."""
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{tmp_path}/agent_timeout.db")
    monkeypatch.setattr(
        main_mod, "_classify", lambda q, has_docs, doc_ids=None: {"intent": "research"}
    )
    monkeypatch.setattr(main_mod, "AGENT_RUN_TIMEOUT_SECONDS", 0.05)

    async def hung_stream(question, doc_ids=None, history=None):
        await asyncio.sleep(10)
        yield {"type": "result", "result": {}}

    monkeypatch.setattr(main_mod, "run_agent_stream", hung_stream)

    session_id = client.post("/api/chat/sessions", json={}).json()["id"]
    with client.stream(
        "POST",
        f"/api/chat/sessions/{session_id}/message",
        json={"message": "Research something obscure"},
    ) as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "took too long" in text

    data = client.get(f"/api/chat/sessions/{session_id}").json()
    assert len(data["messages"]) == 1  # only the user message
