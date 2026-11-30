"""Tests for lazy YouTube indexing.

The summary job must never touch ChromaDB or the ONNX embedding
engine; the transcript is cached as JSON and indexed only on the
first chat question about the video. No real network, no real Groq,
no real ONNX: the LLM and the embedding engine are mocked.
Run:  .venv/bin/python -m pytest tests/test_lazy_indexing.py -v
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app import summarizer, youtube
from app.agents import router as router_mod
from app.llm import llm_client
from app.vectorstore import vector_store
from app.main import app

client = TestClient(app)

VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
VIDEO_ID = "dQw4w9WgXcQ"


def make_segments(n=45, step=4.0, topic="artificial intelligence"):
    return [
        {
            "text": f"This is segment number {i} about {topic} and machine learning.",
            "start": i * step,
            "duration": step,
        }
        for i in range(n)
    ]


def make_fake_complete(calls):
    """Canned Groq replies: map calls -> one-liners, reduce call -> JSON."""

    def fake_complete(messages, max_tokens=1024, temperature=0.1):
        calls.append(messages)
        user_text = messages[-1]["content"]
        if "Combine these section summaries" in user_text:
            return json.dumps(
                {
                    "tldr": "This video explains artificial intelligence and machine learning in simple terms.",
                    "key_points": [
                        "AI learns from data",
                        "Machine learning is a subset of AI",
                        "Models improve with more examples",
                        "Real-world uses are growing fast",
                        "Start small and iterate",
                    ],
                    "numbers_dates": ["45 segments", "3 minutes"],
                    "action_items": ["Try one small ML project"],
                }
            )
        return "Section covers artificial intelligence and machine learning."

    return fake_complete


def make_result(video_id, url, segments, duration_seconds, title="Test Video"):
    return youtube.TranscriptResult(
        video_id=video_id,
        url=url,
        title=title,
        channel="Test Channel",
        thumbnail_url=f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        duration_seconds=duration_seconds,
        segments=segments,
        source="transcript_api",
    )


def _fake_oembed(url):
    return {
        "title": "Test Video About AI",
        "channel": "Test Channel",
        "thumbnail_url": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
    }


def _mock_embed(monkeypatch, calls):
    """Fake the ONNX engine: record calls, return dummy 384-d vectors."""

    def fake_embed_documents(texts, batch_size=8):
        calls.append(len(texts))
        return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr(
        "app.vectorstore.embedding_engine.embed_documents", fake_embed_documents
    )


def _run_job(monkeypatch, job_id, video_id=VIDEO_ID, url=VIDEO_URL, n=45, duration=180.0):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    result = make_result(video_id, url, make_segments(n=n), duration)
    monkeypatch.setattr("app.youtube.fetch_transcript", lambda u: result)
    monkeypatch.setattr("app.youtube._fetch_oembed", _fake_oembed)
    youtube.init_youtube_job(job_id)
    asyncio.run(youtube.run_youtube_job(job_id, url, "short"))
    return youtube.get_youtube_job(job_id), calls


def test_summary_job_never_touches_embedding_or_chroma(monkeypatch):
    """The summary path must not call the embedding engine or write
    ChromaDB at all — both are rigged to raise if touched."""
    embed_calls = []
    _mock_embed(monkeypatch, embed_calls)

    def _raise_add(*a, **k):
        raise AssertionError("summary path must not write ChromaDB")

    monkeypatch.setattr(youtube.vector_store, "add_chunks", _raise_add)
    try:
        job, _calls = _run_job(monkeypatch, "job_lazy_noembed")
        assert job["status"] == "done", job
        assert job["result"]["summary"]["tldr"]
        assert job["result"]["chapters"]
        assert embed_calls == [], "ONNX embedding must not run on the summary path"
        assert vector_store.get_all_chunks_for_doc(f"yt_{VIDEO_ID}") == []
        cached = youtube.load_transcript_cache(f"yt_{VIDEO_ID}")
        assert cached is not None
        assert len(cached["segments"]) == 45
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


def test_fast_path_returns_cached_summary_with_chapters(monkeypatch):
    """Second run: cached summary + chapters, no fetch, no LLM, no quota."""
    try:
        first, calls = _run_job(monkeypatch, "job_lazy_cache_1")
        assert first["status"] == "done", first
        assert first["result"]["summary"]["cached"] is False
        assert first["result"]["duration_seconds"] == 180.0
        assert first["result"]["chapters"]
        used_after_first = youtube.get_usage()["used"]
        calls.clear()

        fetch_calls = []
        orig_fetch = youtube.fetch_transcript

        def counting_fetch(url):
            fetch_calls.append(url)
            return orig_fetch(url)

        monkeypatch.setattr("app.youtube.fetch_transcript", counting_fetch)
        youtube.init_youtube_job("job_lazy_cache_2")
        asyncio.run(youtube.run_youtube_job("job_lazy_cache_2", VIDEO_URL, "short"))
        second = youtube.get_youtube_job("job_lazy_cache_2")
        assert second["status"] == "done", second
        assert second["result"]["summary"]["cached"] is True
        assert second["result"]["duration_seconds"] == 180.0
        assert second["result"]["chapters"]
        assert fetch_calls == [], "cached run must not fetch the transcript"
        assert calls == [], "cached run must not call the LLM"
        assert youtube.get_usage()["used"] == used_after_first
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


def test_first_chat_indexes_once_second_does_not(monkeypatch):
    """First question embeds the cached transcript once; the second
    question reuses the index and does not embed again."""
    embed_calls = []
    _mock_embed(monkeypatch, embed_calls)
    try:
        job, _calls = _run_job(monkeypatch, "job_lazy_chat_1")
        assert job["status"] == "done", job
        doc_id = f"yt_{VIDEO_ID}"
        assert youtube.youtube_needs_indexing(doc_id) is True

        prep1 = youtube.ensure_indexed_for_chat(doc_id)
        assert prep1["indexed"] is True
        assert prep1["chunk_count"] > 0
        assert embed_calls, "first chat must embed the transcript"
        chunks = vector_store.get_all_chunks_for_doc(doc_id)
        assert chunks
        assert chunks[0].get("start_seconds") is not None
        assert youtube.youtube_needs_indexing(doc_id) is False

        embed_calls.clear()
        prep2 = youtube.ensure_indexed_for_chat(doc_id)
        assert prep2["indexed"] is False
        assert embed_calls == [], "second chat must not embed again"
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


def test_chat_without_transcript_cache_falls_back(monkeypatch):
    """No cache (e.g. wiped by a redeploy): no indexing, no re-fetch,
    no Supadata — the caller answers from whatever retrieval finds."""
    assert youtube.youtube_needs_indexing("yt_nonexistent123") is False
    assert youtube.ensure_indexed_for_chat("yt_nonexistent123") == {
        "indexed": False,
        "chunk_count": 0,
    }
    # Non-yt docs are never touched either.
    assert youtube.ensure_indexed_for_chat("doc_abc123") == {
        "indexed": False,
        "chunk_count": 0,
    }


def test_delete_clears_transcript_cache_and_lists_unindexed(monkeypatch):
    """GET /api/documents lists the video (indexed=False) before the
    first chat; DELETE removes the transcript cache + cached summary."""
    try:
        job, _calls = _run_job(monkeypatch, "job_lazy_delete_1")
        assert job["status"] == "done", job
        doc_id = f"yt_{VIDEO_ID}"

        docs = client.get("/api/documents").json()["documents"]
        listed = [d for d in docs if d["doc_id"] == doc_id]
        assert len(listed) == 1
        assert listed[0]["indexed"] is False
        assert listed[0]["chunk_count"] > 0

        resp = client.delete(f"/api/documents/{doc_id}")
        assert resp.status_code == 200
        assert youtube.load_transcript_cache(doc_id) is None
        assert client.get(f"/api/documents/{doc_id}/summary").status_code == 404
        docs = client.get("/api/documents").json()["documents"]
        assert all(d["doc_id"] != doc_id for d in docs)
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


def test_generate_summary_from_chunks_does_not_touch_chroma(monkeypatch):
    """Summarizing supplied chunk dicts writes the same cache files as
    generate_summary, without reading or writing ChromaDB."""
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    doc_id = "yt_chunks_unit_1"
    try:
        chunks = youtube.build_text_chunks(
            "chunks_unit_1", "Unit Test Video", make_segments(n=20)
        )
        assert chunks
        payload = asyncio.run(
            summarizer.generate_summary_from_chunks(
                chunks, doc_id, "Unit Test Video", detail="short"
            )
        )
        assert payload["tldr"]
        assert len(payload["key_points"]) == 5
        assert payload["chunk_count"] == len(chunks)
        assert vector_store.get_all_chunks_for_doc(doc_id) == []
        # The cache file is shared: a plain GET returns it.
        resp = client.get(f"/api/documents/{doc_id}/summary")
        assert resp.status_code == 200
        assert resp.json()["cached"] is True
    finally:
        client.delete(f"/api/documents/{doc_id}")


def test_summary_endpoint_falls_back_to_transcript_cache(monkeypatch):
    """POST /api/documents/yt_.../summary for another detail level
    summarizes from the cached transcript instead of 404ing."""
    try:
        job, _calls = _run_job(monkeypatch, "job_lazy_detail_1")
        assert job["status"] == "done", job
        doc_id = f"yt_{VIDEO_ID}"
        resp = client.post(
            f"/api/documents/{doc_id}/summary", json={"detail": "detailed"}
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["detail"] == "detailed"
        assert "numbers_dates" in resp.json()
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


def test_agent_qa_node_prepares_video_on_first_question(monkeypatch):
    """Agent mode: the qa node indexes the video on the first question
    (visible as a step) and not on the second."""
    embed_calls = []
    _mock_embed(monkeypatch, embed_calls)
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    monkeypatch.setattr(
        router_mod.hybrid_retriever, "retrieve",
        lambda query, doc_id=None: vector_store.get_all_chunks_for_doc(doc_id),
    )
    monkeypatch.setattr(
        router_mod.reranker, "rerank",
        lambda query, candidates, top_k=3: candidates[:top_k],
    )
    try:
        job, _calls = _run_job(monkeypatch, "job_lazy_agent_1")
        assert job["status"] == "done", job
        doc_id = f"yt_{VIDEO_ID}"

        first = router_mod.qa_node(
            {"question": "What is this video about?", "doc_ids": [doc_id]}
        )
        assert any(
            "Prepared this video for chat" in s.get("message", "")
            for s in first["steps"]
        ), first["steps"]
        assert embed_calls, "first Agent question must index the video"

        embed_calls.clear()
        second = router_mod.qa_node(
            {"question": "What else is in the video?", "doc_ids": [doc_id]}
        )
        assert not any(
            "Prepared this video for chat" in s.get("message", "")
            for s in second["steps"]
        ), second["steps"]
        assert embed_calls == [], "second Agent question must not index again"
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


def test_agent_youtube_node_summarizes_without_embedding(monkeypatch):
    """Agent mode: pasting a YouTube link must use the same lazy path
    as the /api/youtube/summary job — no ONNX, no Chroma write — and
    still cache the transcript for a later chat question."""
    embed_calls = []
    _mock_embed(monkeypatch, embed_calls)
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    result = make_result(VIDEO_ID, VIDEO_URL, make_segments(n=45), 180.0)
    monkeypatch.setattr(router_mod, "fetch_transcript", lambda u: result)

    def _raise_add(*a, **k):
        raise AssertionError("Agent YouTube path must not write ChromaDB")

    monkeypatch.setattr(youtube.vector_store, "add_chunks", _raise_add)
    try:
        out = router_mod.youtube_node(
            {"question": f"Please summarize {VIDEO_URL}", "youtube_url": VIDEO_URL}
        )
        assert "artificial intelligence" in out["draft"].lower(), out["draft"]
        assert embed_calls == [], "Agent YouTube path must not run ONNX embedding"
        assert vector_store.get_all_chunks_for_doc(f"yt_{VIDEO_ID}") == []
        cached = youtube.load_transcript_cache(f"yt_{VIDEO_ID}")
        assert cached is not None
        assert len(cached["segments"]) == 45
        assert out["chunks"], "fact-checker evidence must still be the text chunks"
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")
