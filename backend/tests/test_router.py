"""Tests for the Phase 4 LangGraph router + unified main agent.

The LLM, the retriever, the summarizer and the research
backend are all mocked — no real network and no real Groq calls.
The router classification, the fact-checker and the graph wiring are
what is under test here.
Run:  .venv/bin/python -m pytest tests/ -v
"""
import asyncio
import json
import re

import pytest
from fastapi.testclient import TestClient

from app.agents import router as router_mod
from app.agents.factcheck import fact_check, split_claims
from app.llm import llm_client
from app.main import app

client = TestClient(app)

CHUNK = {
    "chunk_id": "c1",
    "doc_id": "d1",
    "filename": "cv.pdf",
    "page_number": 1,
    "text": "Saad worked at Tkxel from January 2025 to November 2026.",
    "score": 0.9,
    "rerank_score": 0.9,
}


def _fake_complete_factory():
    """Dispatch fake Groq replies by the system prompt."""

    def fake_complete(messages, max_tokens=1024, temperature=0.1):
        system = ""
        user = ""
        for m in messages:
            if m.get("role") == "system":
                system += m.get("content", "")
            if m.get("role") == "user":
                user = m.get("content", "")
        if "route a user's message" in system:
            text = user.lower()
            if "summar" in text:
                intent = "summary"
            elif "compar" in text:
                intent = "compare"
            elif "research" in text or "veracruz" in text:
                intent = "research"
            else:
                intent = "qa"
            return json.dumps({"intent": intent})
        if "verify factual claims" in system:
            claims_block = user.split("--- CLAIMS ---")[-1]
            claims = [
                line.strip()[3:].strip()
                for line in claims_block.strip().split("\n")
                if re.match(r"^\d+\.\s", line.strip())
            ]
            verdicts = [
                {
                    "claim": c,
                    "verdict": "unsupported" if "UNTRUE" in c else "supported",
                    "evidence": "Saad worked at Tkxel from January 2025 to November 2026.",
                }
                for c in claims
            ]
            return json.dumps(verdicts)
        if "compare two documents" in system:
            return "Document A covers Python, and Document B covers Java."
        return "Saad worked at Tkxel from January 2025 to November 2026."

    return fake_complete


@pytest.fixture(autouse=True)
def _fake_llm(monkeypatch):
    monkeypatch.setattr(llm_client, "complete", _fake_complete_factory())


def _mock_retrieval(monkeypatch, chunks=None):
    monkeypatch.setattr(
        router_mod.hybrid_retriever, "retrieve", lambda query, doc_id=None: list(chunks) if chunks is not None else [CHUNK]
    )
    monkeypatch.setattr(
        router_mod.reranker, "rerank", lambda query, candidates, top_k=3: candidates[:top_k]
    )
    monkeypatch.setattr(
        router_mod.vector_store, "get_all_chunks_for_doc", lambda doc_id: [CHUNK]
    )


def test_classify_each_intent():
    assert router_mod._classify("What did Saad do at Tkxel?", True)["intent"] == "qa"
    assert router_mod._classify("Summarize my CV", True)["intent"] == "summary"
    assert router_mod._classify("Compare the two contracts", True)["intent"] == "compare"
    assert router_mod._classify("Research Veracruz All Natural", False)["intent"] == "research"


def test_classify_heuristic_fallback(monkeypatch):
    """When the LLM call fails, plain heuristics decide."""
    monkeypatch.setattr(
        llm_client, "complete", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no key"))
    )
    assert router_mod._classify("Please summarize this document", True)["intent"] == "summary"
    assert router_mod._classify("What is in the contract?", True)["intent"] == "qa"
    assert router_mod._classify("What is in the contract?", False)["intent"] == "research"


def test_greeting_answered_directly():
    result = router_mod.run_agent("hello")
    assert result["intent"] == "greeting"
    assert "main agent" in result["answer"]


def test_qa_path_end_to_end(monkeypatch):
    _mock_retrieval(monkeypatch)
    result = router_mod.run_agent("What did Saad do at Tkxel?", doc_ids=["d1"])
    assert result["intent"] == "qa"
    assert "Tkxel" in result["answer"]
    assert result["verification"]["supported"] == result["verification"]["checked"] >= 1
    assert result["verification"]["removed"] == 0
    assert any(s["node"] == "router" for s in result["steps"])
    assert any(s["node"] == "fact_checker" for s in result["steps"])
    assert result["sources"] and result["sources"][0]["filename"] == "cv.pdf"


def test_qa_no_chunks_is_absence_refusal(monkeypatch):
    _mock_retrieval(monkeypatch, chunks=[])
    result = router_mod.run_agent("What is the secret recipe?", doc_ids=["d1"])
    assert result["answer"] == router_mod.ABSENCE_REFUSAL
    assert result["verification"]["status"] == "no answer found in documents"


def test_summary_path(monkeypatch):
    _mock_retrieval(monkeypatch)
    monkeypatch.setattr(
        router_mod,
        "generate_summary",
        lambda doc_id, detail="short", force=False: {
            "doc_id": doc_id,
            "filename": "cv.pdf",
            "detail": detail,
            "tldr": "Saad worked at Tkxel from January 2025 to November 2026.",
            "key_points": ["AI Automation Developer at Tkxel"],
            "numbers_dates": [],
            "action_items": [],
        },
    )
    result = router_mod.run_agent("Summarize my CV", doc_ids=["d1"])
    assert result["intent"] == "summary"
    assert "Tkxel" in result["answer"]


def test_research_path(monkeypatch):
    async def fake_collect(query):
        report = {
            "query": query,
            "overview": "Veracruz All Natural is a taco truck in Austin.",
            "reviews_good": ["Great tacos."],
            "reviews_bad": [],
            "menu_prices": "Tacos $4-6.",
            "competitors": ["Torchy's Tacos."],
            "ai_opportunity": "No chatbot found.",
            "sources": [
                {"title": "Veracruz", "link": "https://veracruzallnatural.com/"}
            ],
            "pages": [
                {
                    "title": "veracruzallnatural.com",
                    "link": "https://veracruzallnatural.com/",
                    "text": "Veracruz All Natural is a taco truck in Austin.",
                }
            ],
            "pages_read": 1,
            "searches": 2,
        }
        return report, [{"node": "researcher_agent", "message": "Searching…"}]

    monkeypatch.setattr(router_mod, "_collect_research", fake_collect)
    result = router_mod.run_agent("Research Veracruz All Natural")
    assert result["intent"] == "research"
    assert "Veracruz" in result["answer"]
    assert any(s["link"] == "https://veracruzallnatural.com/" for s in result["sources"])


def test_compare_needs_two_docs(monkeypatch):
    monkeypatch.setattr(router_mod.vector_store, "get_all_documents", lambda: [{"doc_id": "d1"}])
    result = router_mod.run_agent("Compare the two contracts", doc_ids=["d1"])
    assert result["intent"] == "compare"
    assert "two documents" in result["answer"]


def test_compare_path(monkeypatch):
    _mock_retrieval(monkeypatch)
    monkeypatch.setattr(router_mod.vector_store, "get_all_documents", lambda: [{"doc_id": "d1"}, {"doc_id": "d2"}])

    def fake_summary(doc_id, detail="short", force=False):
        return {
            "doc_id": doc_id,
            "filename": f"{doc_id}.pdf",
            "detail": detail,
            "tldr": "Document A covers Python." if doc_id == "d1" else "Document B covers Java.",
            "key_points": [],
            "numbers_dates": [],
            "action_items": [],
        }

    monkeypatch.setattr(router_mod, "generate_summary", fake_summary)
    result = router_mod.run_agent("Compare the two documents", doc_ids=["d1", "d2"])
    assert result["intent"] == "compare"
    assert "Python" in result["answer"] and "Java" in result["answer"]


def test_fact_checker_removes_unsupported():
    draft = (
        "Saad worked at Tkxel from January 2025 to November 2026. "
        "UNTRUE claim about a Mars office in 1999."
    )
    result = fact_check(draft, [CHUNK], [])
    assert result["removed"] == 1
    assert "UNTRUE" not in result["answer"]
    assert "Tkxel" in result["answer"]
    assert result["status"] == "corrected"


def test_fact_checker_skips_without_evidence():
    result = fact_check("Some claim about things.", [], [])
    assert result["status"] == "skipped — no evidence to check against"
    assert result["answer"] == "Some claim about things."


def test_fact_checker_unverified_when_nothing_supported(monkeypatch):
    """Live bug 29 Nov 2026: Agent mode showed 'passed with notes —
    0/9 claims supported'. Zero confirmed claims must never read as
    passed, even when nothing was removed."""
    import re as _re

    def _all_unclear(messages, max_tokens=1024, temperature=0.0):
        user = next(m.get("content", "") for m in messages if m.get("role") == "user")
        claims_block = user.split("--- CLAIMS ---")[-1]
        claims = [
            line.strip()[3:].strip()
            for line in claims_block.strip().split("\n")
            if _re.match(r"^\d+\.\s", line.strip())
        ]
        return json.dumps(
            [{"claim": c, "verdict": "unclear", "evidence": ""} for c in claims]
        )

    monkeypatch.setattr(llm_client, "complete", _all_unclear)
    draft = (
        "Veracruz All Natural is a family-run taco restaurant in Austin, Texas. "
        "It began as a small food trailer offering snow cones in 2008."
    )
    result = fact_check(draft, [CHUNK], [])
    assert result["checked"] == 2
    assert result["supported"] == 0
    assert result["removed"] == 0
    assert result["status"].startswith("unverified")
    assert "passed" not in result["status"]
    assert result["answer"] == draft


def test_split_claims_skips_headers():
    claims = split_claims("## Research: X\n\nA proper claim sentence here.\n- short")
    assert claims == ["A proper claim sentence here."]


def test_agent_chat_endpoint(monkeypatch):
    _mock_retrieval(monkeypatch)
    resp = client.post(
        "/api/agent/chat", json={"message": "What did Saad do at Tkxel?", "doc_id": "d1"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "qa"
    assert "Tkxel" in data["answer"]
    assert data["verification"]["checked"] >= 1
    assert len(data["steps"]) >= 3
    assert data["total_time"] >= 0


def test_agent_chat_validation():
    assert client.post("/api/agent/chat", json={"message": "  "}).status_code == 400
    assert client.post("/api/agent/chat", json={"message": "x" * 2001}).status_code == 400


# ---------------------------------------------------------------------------
# run_agent_stream: same graph, live step events (parallel-chat fix)
# ---------------------------------------------------------------------------


async def _collect_stream(question, **kwargs):
    events = []
    async for event in router_mod.run_agent_stream(question, **kwargs):
        events.append(event)
    return events


def test_run_agent_stream_qa_path(monkeypatch):
    _mock_retrieval(monkeypatch)
    events = asyncio.run(_collect_stream("What did Saad do at Tkxel?", doc_ids=["d1"]))
    steps = [e for e in events if e["type"] == "step"]
    results = [e for e in events if e["type"] == "result"]
    assert len(results) == 1
    result = results[0]["result"]
    assert result["intent"] == "qa"
    assert result["answer"]
    # Progress actually streams: router, specialist, fact-check, synthesizer.
    nodes = [e["node"] for e in steps]
    assert "router" in nodes
    assert "fact_checker" in nodes
    assert "synthesizer" in nodes
    # Same result shape as the sync run_agent.
    sync = router_mod.run_agent("What did Saad do at Tkxel?", doc_ids=["d1"])
    assert result["answer"] == sync["answer"]
    assert result["intent"] == sync["intent"]


def test_run_agent_stream_greeting():
    events = asyncio.run(_collect_stream("hello"))
    results = [e for e in events if e["type"] == "result"]
    assert len(results) == 1
    assert results[0]["result"]["intent"] == "greeting"
    assert any(e["type"] == "step" for e in events)


def test_run_agent_stream_research_path(monkeypatch):
    async def fake_collect(query):
        report = {
            "query": query,
            "overview": "Veracruz All Natural is a taco truck in Austin.",
            "reviews_good": ["Great tacos."],
            "reviews_bad": [],
            "menu_prices": "Tacos $4-6.",
            "competitors": ["Torchy's Tacos."],
            "ai_opportunity": "No chatbot found.",
            "sources": [
                {"title": "Veracruz", "link": "https://veracruzallnatural.com/"}
            ],
            "pages": [
                {
                    "title": "veracruzallnatural.com",
                    "link": "https://veracruzallnatural.com/",
                    "text": "Veracruz All Natural is a taco truck in Austin.",
                }
            ],
            "pages_read": 1,
            "searches": 2,
        }
        return report, [{"node": "researcher_agent", "message": "Searching…"}]

    monkeypatch.setattr(router_mod, "_collect_research", fake_collect)
    events = asyncio.run(_collect_stream("Research Veracruz All Natural"))
    steps = [e for e in events if e["type"] == "step"]
    results = [e for e in events if e["type"] == "result"]
    assert len(results) == 1
    result = results[0]["result"]
    assert result["intent"] == "research"
    assert "Veracruz" in result["answer"]
    # The research node's own step text streams through.
    assert any("Searching" in e["step"] for e in steps)
