"""Tests for the Phase 1 document summarizer (map-reduce + cache + API).

The LLM is monkeypatched everywhere (no Groq network call). One end-to-end
test uploads a real PDF through /api/upload with the real ingestion
pipeline (PyMuPDF + ChromaDB ONNX embeddings) and then summarizes it.
Run:  .venv/bin/python -m pytest tests/ -v
"""
import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import summarizer
from app.llm import llm_client
from app.vectorstore import vector_store
from app.main import app

client = TestClient(app)

FAKE_CHUNKS = [
    {
        "chunk_id": f"doc_test_p{p}_c{i}",
        "doc_id": "doc_test",
        "filename": "Saad_Ali_Hamid_CV.pdf",
        "page_number": p,
        "text": (
            f"Saad Ali Hamid worked as an AI Automation Developer at Tkxel from "
            f"Jan 2025 to Nov 2026, about 2 years. He built RAG applications with "
            f"LangChain and FastAPI. His expected salary is PKR 90,000 per month "
            f"and his current salary is PKR 65,000. (section {i}, page {p})"
        ),
    }
    for p in (1, 2, 3)
    for i in range(4)
]


def make_fake_complete(calls):
    """Canned Groq replies: map calls -> one-liners, reduce call -> JSON."""

    def fake_complete(messages, max_tokens=1024, temperature=0.1):
        calls.append(messages)
        user_text = messages[-1]["content"]
        if "Combine these section summaries" in user_text:
            return json.dumps(
                {
                    "tldr": "Saad Ali Hamid is an AI Automation Developer with 2 years at Tkxel (Jan 2025 - Nov 2026), building RAG apps with LangChain and FastAPI.",
                    "key_points": [
                        "AI Automation Developer at Tkxel",
                        "Built RAG applications with LangChain",
                        "FastAPI services for LLM apps",
                        "2 years of experience",
                        "Expected salary PKR 90,000 per month",
                    ],
                    "numbers_dates": ["Jan 2025 - Nov 2026", "2 years", "PKR 65,000", "PKR 90,000"],
                    "action_items": ["Confirm expected salary before the interview"],
                }
            )
        return "Section covers Saad's AI work at Tkxel from Jan 2025 to Nov 2026."

    return fake_complete


@pytest.fixture(autouse=True)
def _clean_summaries(monkeypatch):
    monkeypatch.setattr(llm_client, "complete", make_fake_complete([]))
    yield
    summarizer.delete_cached_summaries("doc_test")


def test_generate_summary_short(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    monkeypatch.setattr(
        vector_store, "get_all_chunks_for_doc", lambda doc_id: list(FAKE_CHUNKS)
    )
    result = asyncio.run(summarizer.generate_summary("doc_test", detail="short"))
    assert result["doc_id"] == "doc_test"
    assert result["filename"] == "Saad_Ali_Hamid_CV.pdf"
    assert "Tkxel" in result["tldr"]
    assert len(result["key_points"]) == 5
    # Short detail omits the extra sections.
    assert result["numbers_dates"] == []
    assert result["action_items"] == []
    assert result["chunk_count"] == 12
    assert result["cached"] is False
    # 12 chunks of ~300 chars pack into 1 map group + 1 reduce call.
    assert len(calls) == 2


def test_generate_summary_detailed_and_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    monkeypatch.setattr(
        vector_store, "get_all_chunks_for_doc", lambda doc_id: list(FAKE_CHUNKS)
    )
    first = asyncio.run(summarizer.generate_summary("doc_test", detail="detailed"))
    assert first["numbers_dates"], "detailed must include numbers/dates"
    assert first["action_items"], "detailed must include action items"
    calls_before = len(calls)
    second = asyncio.run(summarizer.generate_summary("doc_test", detail="detailed"))
    assert second["cached"] is True
    assert len(calls) == calls_before, "cached call must not hit the LLM"
    assert second["tldr"] == first["tldr"]


def test_generate_summary_unknown_doc(monkeypatch):
    monkeypatch.setattr(vector_store, "get_all_chunks_for_doc", lambda doc_id: [])
    with pytest.raises(summarizer.DocumentNotFoundError):
        asyncio.run(summarizer.generate_summary("doc_missing"))


def test_generate_summary_empty_skeleton_raises_and_caches_nothing(monkeypatch):
    """An empty-JSON reduce reply must error, never be cached as a summary."""

    def fake_complete(messages, max_tokens=1024, temperature=0.1):
        if "Combine these section summaries" in messages[-1]["content"]:
            return '{"tldr": "", "key_points": ["", "", "", "", ""], "numbers_dates": [], "action_items": []}'
        return "Section summary text."

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    monkeypatch.setattr(
        vector_store, "get_all_chunks_for_doc", lambda doc_id: list(FAKE_CHUNKS)
    )
    with pytest.raises(RuntimeError, match="empty summary"):
        asyncio.run(summarizer.generate_summary("doc_test", detail="short"))
    # Nothing cached: a later GET must still 404.
    assert client.get("/api/documents/doc_test/summary").status_code == 404


def test_parse_summary_json_fallback():
    parsed = summarizer._parse_summary_json("not json at all {{{", "short")
    assert parsed["tldr"].startswith("not json")
    assert parsed["key_points"] == []


def test_parse_summary_json_markdown_fence():
    raw = '```json\n{"tldr": "Hello.", "key_points": ["a", "b"]}\n```'
    parsed = summarizer._parse_summary_json(raw, "short")
    assert parsed["tldr"] == "Hello."
    assert parsed["key_points"] == ["a", "b"]


def test_grouping_respects_char_limit():
    chunks = [{"text": "x" * 4000} for _ in range(3)]
    groups = summarizer._group_texts(chunks)
    assert len(groups) == 3
    assert all(len(g) <= 6000 for g in groups)


def test_sampling_caps_chunks():
    chunks = [{"text": "x"} for _ in range(500)]
    sampled = summarizer._sample_chunks(chunks)
    assert len(sampled) == 60  # 12 groups x 5 chunks


def test_api_post_get_and_delete_flow(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    monkeypatch.setattr(
        vector_store, "get_all_chunks_for_doc", lambda doc_id: list(FAKE_CHUNKS)
    )
    # GET before generation -> 404
    assert client.get("/api/documents/doc_test/summary").status_code == 404
    # POST generates
    resp = client.post(
        "/api/documents/doc_test/summary", json={"detail": "short"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["doc_id"] == "doc_test"
    assert len(body["key_points"]) == 5
    assert body["cached"] is False
    # GET returns the cached copy
    resp = client.get("/api/documents/doc_test/summary?detail=short")
    assert resp.status_code == 200
    assert resp.json()["cached"] is True
    # force=true regenerates (LLM called again)
    before = len(calls)
    resp = client.post(
        "/api/documents/doc_test/summary", json={"detail": "short", "force": True}
    )
    assert resp.status_code == 200
    assert resp.json()["cached"] is False
    assert len(calls) > before
    # Unknown doc -> 404
    monkeypatch.setattr(vector_store, "get_all_chunks_for_doc", lambda doc_id: [])
    resp = client.post("/api/documents/doc_missing/summary", json={})
    assert resp.status_code == 404
    # Invalid detail -> 400
    resp = client.post(
        "/api/documents/doc_test/summary", json={"detail": "long"}
    )
    assert resp.status_code == 400


def test_api_e2e_upload_then_summary(monkeypatch):
    """Real ingestion (PyMuPDF + ChromaDB) of a repo test PDF, then summary."""
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    pdfs = sorted(Path(__file__).resolve().parent.parent.parent.glob("test_documents/*.pdf"))
    assert pdfs, "expected a PDF under test_documents/"
    with open(pdfs[0], "rb") as f:
        resp = client.post(
            "/api/upload", files={"file": (pdfs[0].name, f, "application/pdf")}
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    doc_id = body["doc_id"]
    assert body["total_chunks"] > 0 or body["status"] in ("processing", "completed")
    # Ingestion runs as a background task; poll until completed.
    import time

    task_id = body["task_id"]
    for _ in range(60):
        status = client.get(f"/api/progress/{task_id}/status").json()
        if status.get("status") == "completed":
            break
        time.sleep(1)
    else:
        pytest.fail(f"ingestion did not complete: {status}")
    resp = client.post(f"/api/documents/{doc_id}/summary", json={"detail": "short"})
    assert resp.status_code == 200, resp.text
    summary = resp.json()
    assert summary["chunk_count"] > 0
    assert summary["tldr"]
    assert len(summary["key_points"]) == 5
    summarizer.delete_cached_summaries(doc_id)
