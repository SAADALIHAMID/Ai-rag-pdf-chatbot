"""Tests for the Phase 2 YouTube summarizer (transcript-only, v1).

No real network: the transcript library and Supadata are mocked, the LLM
is monkeypatched (same pattern as test_summarizer.py). The ChromaDB
embedding step is real (ONNX), like the existing e2e upload test.
Run:  .venv/bin/python -m pytest tests/ -v
"""
import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from app import summarizer, youtube
from app.llm import llm_client
from app.vectorstore import vector_store
from app.main import app
from youtube_transcript_api._errors import NoTranscriptFound, RequestBlocked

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


# ---------------------------------------------------------------------------
# extract_video_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?t=42",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "https://music.youtube.com/watch?v=dQw4w9WgXcQ&si=abc",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
    ],
)
def test_extract_video_id_forms(url):
    assert youtube.extract_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "https://example.com/?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/playlist?list=PL123",
        "https://youtu.be/",
    ],
)
def test_extract_video_id_invalid(url):
    with pytest.raises(ValueError):
        youtube.extract_video_id(url)


# ---------------------------------------------------------------------------
# Rasta A normalization + error mapping (mocked library)
# ---------------------------------------------------------------------------


class FakeSnippet:
    def __init__(self, text, start, duration):
        self.text = text
        self.start = start
        self.duration = duration


class FakeTranscript:
    def __init__(self, language_code="en", is_generated=False, snippets=None, error=None):
        self.language_code = language_code
        self.is_generated = is_generated
        self._snippets = snippets or []
        self._error = error

    def fetch(self, preserve_formatting=False):
        if self._error is not None:
            raise self._error
        return self._snippets


class FakeApi:
    def __init__(self, transcripts=None, list_error=None):
        self._transcripts = transcripts or []
        self._list_error = list_error

    def list(self, video_id):
        if self._list_error is not None:
            raise self._list_error
        return self._transcripts


def test_fetch_transcript_api_segments(monkeypatch):
    snippets = [FakeSnippet(f"hello world {i}", i * 4.0, 4.0) for i in range(5)]
    fake = FakeApi([FakeTranscript("en", False, snippets)])
    monkeypatch.setattr(
        "app.youtube.YouTubeTranscriptApi", lambda *a, **k: fake
    )
    segments = youtube._fetch_transcript_api(VIDEO_ID)
    assert len(segments) == 5
    assert segments[0] == {"text": "hello world 0", "start": 0.0, "duration": 4.0}
    assert segments[4]["start"] == 16.0


def test_fetch_transcript_api_prefers_manual_english(monkeypatch):
    generated_en = FakeTranscript(
        "en", True, [FakeSnippet("generated", 0.0, 4.0)]
    )
    manual_es = FakeTranscript(
        "es", False, [FakeSnippet("manual spanish", 0.0, 4.0)]
    )
    manual_en = FakeTranscript(
        "en", False, [FakeSnippet("manual english", 0.0, 4.0)]
    )
    fake = FakeApi([generated_en, manual_es, manual_en])
    monkeypatch.setattr(
        "app.youtube.YouTubeTranscriptApi", lambda *a, **k: fake
    )
    segments = youtube._fetch_transcript_api(VIDEO_ID)
    assert segments[0]["text"] == "manual english"


def test_fetch_transcript_api_no_captions(monkeypatch):
    fake = FakeApi(
        list_error=NoTranscriptFound(VIDEO_ID, ("en",), [])
    )
    monkeypatch.setattr(
        "app.youtube.YouTubeTranscriptApi", lambda *a, **k: fake
    )
    with pytest.raises(youtube.TranscriptUnavailableError):
        youtube._fetch_transcript_api(VIDEO_ID)


def test_fetch_transcript_api_blocked(monkeypatch):
    fake = FakeApi(list_error=RequestBlocked(VIDEO_ID))
    monkeypatch.setattr(
        "app.youtube.YouTubeTranscriptApi", lambda *a, **k: fake
    )
    with pytest.raises(youtube.TranscriptBlockedError):
        youtube._fetch_transcript_api(VIDEO_ID)


# ---------------------------------------------------------------------------
# Supadata parsing (mocked httpx)
# ---------------------------------------------------------------------------


class FakeResp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_supadata_sync_segments_ms_to_seconds(monkeypatch):
    """Supadata reports offset/duration in milliseconds — convert to seconds."""
    monkeypatch.setattr(
        youtube.settings, "SUPADATA_API_KEY", "test_key"
    )
    payload = {
        "lang": "en",
        "content": [
            {"text": "first line", "offset": 0, "duration": 4000},
            {"text": "second line", "offset": 42000, "duration": 3500},
        ],
    }
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        return FakeResp(200, payload)

    monkeypatch.setattr("app.youtube.httpx.get", fake_get)
    segments, duration = youtube._fetch_supadata(VIDEO_URL, VIDEO_ID)
    assert segments == [
        {"text": "first line", "start": 0.0, "duration": 4.0},
        {"text": "second line", "start": 42.0, "duration": 3.5},
    ]
    assert duration is None  # no duration metadata in this payload
    assert len(calls) == 1


def test_supadata_202_poll_flow(monkeypatch):
    monkeypatch.setattr(
        youtube.settings, "SUPADATA_API_KEY", "test_key"
    )
    payload = {
        "status": "done",
        "content": [{"text": "polled line", "offset": 1000, "duration": 2000}],
    }
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        if len(calls) == 1:
            return FakeResp(202, {"jobId": "job_123"})
        return FakeResp(200, payload)

    monkeypatch.setattr("app.youtube.httpx.get", fake_get)
    segments, _ = youtube._fetch_supadata(
        VIDEO_URL, VIDEO_ID, poll_interval=0.01, timeout=5.0
    )
    assert segments == [{"text": "polled line", "start": 1.0, "duration": 2.0}]
    assert calls[1].endswith("/transcript/job_123")


def test_supadata_not_configured(monkeypatch):
    monkeypatch.setattr(youtube.settings, "SUPADATA_API_KEY", "")
    with pytest.raises(youtube.SupadataNotConfiguredError):
        youtube._fetch_supadata(VIDEO_URL, VIDEO_ID)


def test_supadata_402_credits_out(monkeypatch):
    monkeypatch.setattr(
        youtube.settings, "SUPADATA_API_KEY", "test_key"
    )
    monkeypatch.setattr(
        "app.youtube.httpx.get",
        lambda *a, **k: FakeResp(402, {"error": "credits exhausted"}),
    )
    with pytest.raises(youtube.YouTubeError, match="credits ran out"):
        youtube._fetch_supadata(VIDEO_URL, VIDEO_ID)


# ---------------------------------------------------------------------------
# Chapters
# ---------------------------------------------------------------------------


def test_build_chapters_groups_by_five_minutes():
    segments = make_segments(n=100, step=4.0)  # 400 seconds
    chapters = youtube.build_chapters(segments)
    assert len(chapters) == 2  # 0-300s and 300-400s
    assert chapters[0]["start_seconds"] == 0.0
    assert chapters[1]["start_seconds"] == 300.0
    assert chapters[0]["title"]  # first 8 words of the block


def test_build_chapters_short_video_is_one_chapter():
    segments = make_segments(n=10, step=4.0)  # 40 seconds
    assert len(youtube.build_chapters(segments)) == 1


# ---------------------------------------------------------------------------
# Duration cap + quota (job runner)
# ---------------------------------------------------------------------------


def test_duration_cap_rejects_long_video(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    long_segments = make_segments(n=675, step=4.0)  # 45 minutes
    result = make_result(VIDEO_ID, VIDEO_URL, long_segments, 2700.0)
    monkeypatch.setattr("app.youtube.fetch_transcript", lambda url: result)
    youtube.init_youtube_job("job_long")
    asyncio.run(youtube.run_youtube_job("job_long", VIDEO_URL, "short"))
    job = youtube.get_youtube_job("job_long")
    assert job["status"] == "error"
    assert "30 minutes" in job["error"]
    assert "45 minutes" in job["error"]
    # Nothing indexed, no quota counted, no LLM call.
    assert vector_store.get_all_chunks_for_doc(f"yt_{VIDEO_ID}") == []
    assert youtube.get_usage()["used"] == 0
    assert calls == []


# ---------------------------------------------------------------------------
# End-to-end job with mocked fetch + mocked LLM (real Chroma embedding)
# ---------------------------------------------------------------------------


def test_e2e_job_with_mocked_fetch_and_llm(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    segments = make_segments(n=45, step=4.0)  # 3 minutes
    result = make_result(VIDEO_ID, VIDEO_URL, segments, 180.0, title="Test Video About AI")
    monkeypatch.setattr("app.youtube.fetch_transcript", lambda url: result)
    monkeypatch.setattr(
        "app.youtube._fetch_oembed",
        lambda url: {"title": "Test Video About AI", "channel": "Test Channel",
                     "thumbnail_url": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg"},
    )
    job_id = "job_e2e"
    youtube.init_youtube_job(job_id)
    asyncio.run(youtube.run_youtube_job(job_id, VIDEO_URL, "short"))
    job = youtube.get_youtube_job(job_id)
    assert job["status"] == "done", job
    res = job["result"]
    assert res["video_id"] == VIDEO_ID
    assert res["title"] == "Test Video About AI"
    assert res["duration_seconds"] == 180.0
    assert res["doc_id"] == f"yt_{VIDEO_ID}"
    assert len(res["summary"]["key_points"]) == 5
    assert res["chapters"], "expected at least one chapter"
    assert res["chapters"][0]["start_seconds"] == 0.0
    assert youtube.get_usage()["used"] >= 1
    # Chunks stored with transcript timestamps.
    chunks = vector_store.get_all_chunks_for_doc(res["doc_id"])
    assert chunks
    assert chunks[0].get("start_seconds") is not None
    # Summary is cached: plain GET returns it.
    resp = client.get(f"/api/documents/{res['doc_id']}/summary")
    assert resp.status_code == 200
    assert resp.json()["cached"] is True
    # DELETE flows through: chunks + cached summary are gone.
    resp = client.delete(f"/api/documents/{res['doc_id']}")
    assert resp.status_code == 200
    assert vector_store.get_all_chunks_for_doc(res["doc_id"]) == []
    assert client.get(f"/api/documents/{res['doc_id']}/summary").status_code == 404


def test_e2e_second_run_uses_cache_without_quota(monkeypatch):
    """Running the same video twice: the second run returns the cached
    summary and does not count quota, re-fetch, or call the LLM."""
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    segments = make_segments(n=45, step=4.0)
    result = make_result(VIDEO_ID, VIDEO_URL, segments, 180.0, title="Test Video About AI")
    fetch_calls = []

    def fake_fetch(url):
        fetch_calls.append(url)
        return result

    monkeypatch.setattr("app.youtube.fetch_transcript", fake_fetch)
    monkeypatch.setattr(
        "app.youtube._fetch_oembed",
        lambda url: {"title": "Test Video About AI", "channel": "Test Channel",
                     "thumbnail_url": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg"},
    )
    try:
        # First run: full fetch -> index -> summarize.
        youtube.init_youtube_job("job_cache_1")
        asyncio.run(youtube.run_youtube_job("job_cache_1", VIDEO_URL, "short"))
        first = youtube.get_youtube_job("job_cache_1")
        assert first["status"] == "done", first
        assert first["result"]["summary"]["cached"] is False
        used_after_first = youtube.get_usage()["used"]
        fetch_calls.clear()
        calls.clear()

        # Second run: cached, no fetch, no LLM, no quota.
        youtube.init_youtube_job("job_cache_2")
        asyncio.run(youtube.run_youtube_job("job_cache_2", VIDEO_URL, "short"))
        second = youtube.get_youtube_job("job_cache_2")
        assert second["status"] == "done", second
        assert second["result"]["summary"]["cached"] is True
        assert fetch_calls == [], "cached run must not fetch the transcript"
        assert calls == [], "cached run must not call the LLM"
        assert youtube.get_usage()["used"] == used_after_first, (
            "cached run must not count quota"
        )
    finally:
        client.delete(f"/api/documents/yt_{VIDEO_ID}")


# ---------------------------------------------------------------------------
# HTTP endpoints
# ---------------------------------------------------------------------------


def test_post_validation_and_unknown_job():
    assert client.post(
        "/api/youtube/summary", json={"url": "https://example.com/xyz"}
    ).status_code == 400
    assert client.post(
        "/api/youtube/summary", json={"url": VIDEO_URL, "detail": "long"}
    ).status_code == 400
    assert client.get("/api/youtube/summary/job_nope").status_code == 404
    usage = client.get("/api/youtube/usage").json()
    assert set(usage) == {"month", "used", "limit", "remaining"}
    assert usage["limit"] == 100
    assert usage["remaining"] == 100 - usage["used"]


def test_post_busy_returns_429(monkeypatch):
    monkeypatch.setattr("app.main.youtube_busy", lambda: True)
    resp = client.post("/api/youtube/summary", json={"url": VIDEO_URL})
    assert resp.status_code == 429
    assert "already running" in resp.json()["detail"]


def test_post_and_poll_job(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    vid = "aBcDeFgHiJk"
    url = f"https://youtu.be/{vid}"
    segments = make_segments(n=30, step=4.0)  # 2 minutes
    result = make_result(vid, url, segments, 120.0, title="Endpoint Test Video")
    monkeypatch.setattr("app.youtube.fetch_transcript", lambda u: result)
    resp = client.post("/api/youtube/summary", json={"url": url})
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]
    assert resp.json()["status"] == "processing"
    job = None
    for _ in range(90):
        job = client.get(f"/api/youtube/summary/{job_id}").json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(1)
    assert job["status"] == "done", job
    assert job["result"]["video_id"] == vid
    assert job["result"]["chapters"]
    assert job["result"]["summary"]["tldr"]
    # Clean up.
    client.delete(f"/api/documents/yt_{vid}")


def test_monthly_quota_blocks_101st(monkeypatch):
    usage = youtube.get_usage()
    path = youtube._usage_path()
    try:
        path.write_text(json.dumps({usage["month"]: 100}))
        resp = client.post("/api/youtube/summary", json={"url": VIDEO_URL})
        assert resp.status_code == 429
        assert "Monthly YouTube limit" in resp.json()["detail"]
    finally:
        path.unlink(missing_ok=True)
