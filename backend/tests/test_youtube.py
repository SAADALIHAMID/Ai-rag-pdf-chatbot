"""Tests for the Phase 2 YouTube summarizer (transcript-only, v1).

No real network: the transcript library and Supadata are mocked, the LLM
is monkeypatched (same pattern as test_summarizer.py). Since lazy
indexing, the summary job never touches ChromaDB/ONNX; the embedding
step only runs on the first chat about a video (mocked in
test_lazy_indexing.py).
Run:  .venv/bin/python -m pytest tests/ -v
"""
import asyncio
import json
import sys
import time
import types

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
    used_before = youtube.get_usage()["used"]
    youtube.init_youtube_job("job_long")
    asyncio.run(youtube.run_youtube_job("job_long", VIDEO_URL, "short"))
    job = youtube.get_youtube_job("job_long")
    assert job["status"] == "error"
    assert "30 minutes" in job["error"]
    assert "45 minutes" in job["error"]
    # Nothing indexed, no transcript cached, no quota counted, no LLM call.
    assert vector_store.get_all_chunks_for_doc(f"yt_{VIDEO_ID}") == []
    assert youtube.load_transcript_cache(f"yt_{VIDEO_ID}") is None
    assert youtube.get_usage()["used"] == used_before
    assert calls == []


# ---------------------------------------------------------------------------
# End-to-end job with mocked fetch + mocked LLM (lazy indexing: the job
# writes no Chroma chunks and loads no ONNX model — the transcript is
# cached as JSON and indexed only on first chat)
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
    # Lazy indexing: the summary job writes NO Chroma chunks and loads
    # no ONNX model — the transcript is cached as JSON instead.
    assert vector_store.get_all_chunks_for_doc(res["doc_id"]) == []
    cached = youtube.load_transcript_cache(res["doc_id"])
    assert cached is not None
    assert len(cached["segments"]) == 45
    assert cached["segments"][0]["start"] == 0.0
    assert cached["chunk_count"] == res["summary"]["chunk_count"]
    assert res["summary"]["chunk_count"] > 0
    # Summary is cached: plain GET returns it.
    resp = client.get(f"/api/documents/{res['doc_id']}/summary")
    assert resp.status_code == 200
    assert resp.json()["cached"] is True
    # DELETE flows through: transcript cache + cached summary are gone.
    resp = client.delete(f"/api/documents/{res['doc_id']}")
    assert resp.status_code == 200
    assert vector_store.get_all_chunks_for_doc(res["doc_id"]) == []
    assert youtube.load_transcript_cache(res["doc_id"]) is None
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


def test_two_youtube_jobs_accepted_and_saved(monkeypatch):
    """Two jobs posted back-to-back are both accepted (no 429
    'already running' any more), both complete, and both save a run
    (History) under their job id."""
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    monkeypatch.setattr("app.youtube.fetch_transcript", lambda u: _http_fetch(u))

    vid_a, vid_b = "aBcDeFgHiJ1", "aBcDeFgHiJ2"
    resp_a = client.post("/api/youtube/summary", json={"url": f"https://youtu.be/{vid_a}"})
    resp_b = client.post("/api/youtube/summary", json={"url": f"https://youtu.be/{vid_b}"})
    assert resp_a.status_code == 202, resp_a.text
    assert resp_b.status_code == 202, resp_b.text
    job_a, job_b = resp_a.json()["job_id"], resp_b.json()["job_id"]
    assert job_a != job_b

    done = {}
    for _ in range(60):
        for job_id, key in ((job_a, "a"), (job_b, "b")):
            job = client.get(f"/api/youtube/summary/{job_id}").json()
            if job["status"] in ("done", "error"):
                done[key] = job
        if len(done) == 2:
            break
        time.sleep(0.5)
    assert done.get("a", {}).get("status") == "done", done
    assert done.get("b", {}).get("status") == "done", done
    run_a = client.get(f"/api/runs/{job_a}").json()
    assert run_a["agent"] == "youtube" and run_a["status"] == "done"
    assert run_a["result"]["video_id"] == vid_a
    # Clean up.
    client.delete(f"/api/documents/yt_{vid_a}")
    client.delete(f"/api/documents/yt_{vid_b}")


def _http_fetch(url):
    vid = url.rsplit("=", 1)[-1].rsplit("/", 1)[-1][:11]
    segments = make_segments(n=30, step=4.0)
    return make_result(vid, url, segments, 120.0, title=f"Video {vid}")


def test_two_youtube_jobs_overlap_in_time(monkeypatch):
    """Concurrency proof at the coroutine level: with the single-job
    lock removed, two run_youtube_job coroutines gathered together
    fetch their transcripts at the same time. (Two sequential
    TestClient posts can never overlap — the test client runs each
    request's background tasks before the next post returns — so the
    overlap is proven here, where the lock used to serialize them.)

    Before the lock removal the second job would wait for the first:
    no overlap and ~4s total. After: overlap and ~2s total.
    """
    calls = []
    monkeypatch.setattr(llm_client, "complete", make_fake_complete(calls))
    timings = {}

    def slow_fetch(url):
        vid = url.rsplit("=", 1)[-1].rsplit("/", 1)[-1][:11]
        timings[vid] = {"start": time.monotonic()}
        time.sleep(2)  # blocking sleep in the worker thread
        timings[vid]["end"] = time.monotonic()
        segments = make_segments(n=30, step=4.0)
        return make_result(vid, url, segments, 120.0, title=f"Video {vid}")

    monkeypatch.setattr("app.youtube.fetch_transcript", slow_fetch)

    from app import store

    vid_a, vid_b = "aBcDeFgHiJ3", "aBcDeFgHiJ4"
    job_a, job_b = f"ytjob_{vid_a}", f"ytjob_{vid_b}"
    for job_id, vid in ((job_a, vid_a), (job_b, vid_b)):
        store.create_run(
            "youtube", f"https://youtu.be/{vid}",
            input_summary=f"https://youtu.be/{vid}",
            run_id=job_id, status="processing", stage="Queued", progress=0,
        )
        youtube.init_youtube_job(job_id)

    started = time.monotonic()

    async def _run_both():
        await asyncio.gather(
            youtube.run_youtube_job(job_a, f"https://youtu.be/{vid_a}", "short"),
            youtube.run_youtube_job(job_b, f"https://youtu.be/{vid_b}", "short"),
        )

    asyncio.run(_run_both())
    elapsed = time.monotonic() - started
    # Both fetches overlapped (each slept 2s in its own thread).
    assert timings[vid_b]["start"] < timings[vid_a]["end"]
    assert timings[vid_a]["start"] < timings[vid_b]["end"]
    # And the pair finished in ~2s, not ~4s.
    assert elapsed < 3.5, f"jobs ran sequentially: {elapsed:.1f}s"
    assert youtube.get_youtube_job(job_a)["status"] == "done"
    assert youtube.get_youtube_job(job_b)["status"] == "done"
    # Clean up.
    client.delete(f"/api/documents/yt_{vid_a}")
    client.delete(f"/api/documents/yt_{vid_b}")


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


# ---------------------------------------------------------------------------
# yt-dlp subtitles rung (extra rung, before Supadata — mocked yt-dlp)
# ---------------------------------------------------------------------------

FAKE_VTT = """WEBVTT

00:00:01.360 --> 00:00:03.040
<c.colorCCCCCC>Never gonna give you up</c>

00:00:03.040 --> 00:00:05.000
Never gonna give you up

00:00:05.000 --> 00:00:07.500
Never gonna let you down
"""

FAKE_JSON3 = {
    "events": [
        {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "Hello world"}]},
        {"tStartMs": 3000, "dDurationMs": 1500, "segs": [{"utf8": "Second line"}]},
        {"tStartMs": 4500, "dDurationMs": 500},  # no segs -> skipped
    ]
}


class _FakeDownloadError(Exception):
    """Stands in for yt_dlp.utils.DownloadError."""


class _FakeYoutubeDL:
    """Fake yt_dlp.YoutubeDL: extract_info returns canned info or raises."""

    def __init__(self, opts, info=None, error=None):
        self.opts = opts
        self._info = info
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=False):
        if self._error is not None:
            raise self._error
        return self._info


def _fake_ytdlp_module(info=None, error=None):
    """Build a fake `yt_dlp` module and install it in sys.modules."""
    module = types.ModuleType("yt_dlp")
    module.YoutubeDL = lambda opts: _FakeYoutubeDL(opts, info=info, error=error)
    module.utils = types.SimpleNamespace(DownloadError=_FakeDownloadError)
    return module


def _fake_track_get(monkeypatch, text=None, payload=None, status=200):
    """Mock app.youtube.httpx.get for the subtitle-track download."""

    class _Resp:
        status_code = status

        def __init__(self):
            self.text = text or ""

        def json(self):
            return payload

    monkeypatch.setattr("app.youtube.httpx.get", lambda url, timeout=None: _Resp())


def test_ytdlp_vtt_segments(monkeypatch):
    info = {
        "subtitles": {
            "en": [{"url": "https://example.com/caps.en.vtt", "ext": "vtt"}]
        }
    }
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_ytdlp_module(info=info))
    _fake_track_get(monkeypatch, text=FAKE_VTT)
    segments = youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)
    # Duplicate cue ("Never gonna give you up" twice) merges into one.
    assert len(segments) == 2
    assert segments[0]["text"] == "Never gonna give you up"
    assert "<c." not in segments[0]["text"]  # VTT tags stripped
    assert segments[0]["start"] == pytest.approx(1.36)
    assert segments[1]["text"] == "Never gonna let you down"
    assert segments[1]["start"] == pytest.approx(5.0)


def test_ytdlp_prefers_manual_english(monkeypatch):
    info = {
        "automatic_captions": {
            "en": [{"url": "https://example.com/auto.en.vtt", "ext": "vtt"}]
        },
        "subtitles": {
            "en": [{"url": "https://example.com/manual.en.vtt", "ext": "vtt"}]
        },
    }
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_ytdlp_module(info=info))
    fetched = {}

    class _Resp:
        status_code = 200
        text = FAKE_VTT

        def json(self):
            return {}

    def fake_get(url, timeout=None):
        fetched["url"] = url
        return _Resp()

    monkeypatch.setattr("app.youtube.httpx.get", fake_get)
    youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)
    assert fetched["url"] == "https://example.com/manual.en.vtt"


def test_ytdlp_json3_segments(monkeypatch):
    info = {
        "subtitles": {
            "en": [{"url": "https://example.com/caps.en.json3", "ext": "json3"}]
        }
    }
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_ytdlp_module(info=info))
    _fake_track_get(monkeypatch, payload=FAKE_JSON3)
    segments = youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)
    assert len(segments) == 2
    assert segments[0] == {"text": "Hello world", "start": 1.0, "duration": 2.0}
    assert segments[1]["text"] == "Second line"


def test_ytdlp_no_subtitles(monkeypatch):
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_ytdlp_module(info={"title": "x"}))
    with pytest.raises(youtube.TranscriptUnavailableError, match="no subtitles"):
        youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)


def test_ytdlp_bot_check_maps_to_blocked(monkeypatch):
    error = _FakeDownloadError(
        "ERROR: Sign in to confirm you're not a bot. "
        "Use --cookies-from-browser or --cookies."
    )
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_ytdlp_module(error=error))
    with pytest.raises(youtube.TranscriptBlockedError, match="blocked"):
        youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)


def test_ytdlp_disabled(monkeypatch):
    monkeypatch.setattr(youtube.settings, "YOUTUBE_YTDLP_ENABLED", False)
    with pytest.raises(youtube.TranscriptUnavailableError, match="disabled"):
        youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)
    monkeypatch.setattr(youtube.settings, "YOUTUBE_YTDLP_ENABLED", True)


def test_ytdlp_track_download_failure(monkeypatch):
    info = {
        "subtitles": {
            "en": [{"url": "https://example.com/caps.en.vtt", "ext": "vtt"}]
        }
    }
    monkeypatch.setitem(sys.modules, "yt_dlp", _fake_ytdlp_module(info=info))
    _fake_track_get(monkeypatch, text="", status=404)
    with pytest.raises(youtube.TranscriptUnavailableError):
        youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)


def test_fetch_transcript_chain_ytdlp_before_supadata(monkeypatch):
    """Rasta A blocked -> yt-dlp works -> Supadata is NEVER called."""
    monkeypatch.setattr(
        youtube, "_fetch_transcript_api", lambda *a, **k: (_ for _ in ()).throw(
            youtube.TranscriptBlockedError("YouTube blocked the transcript request.")
        ),
    )
    monkeypatch.setattr(youtube.settings, "YOUTUBE_COOKIES_FILE", "")
    monkeypatch.setattr(youtube.settings, "SUPADATA_API_KEY", "test-key")
    ytdlp_segments = make_segments(n=10, step=4.0)
    monkeypatch.setattr(youtube, "_fetch_ytdlp", lambda *a: ytdlp_segments)
    monkeypatch.setattr(
        youtube,
        "_fetch_supadata",
        lambda *a: (_ for _ in ()).throw(AssertionError("Supadata must not be called")),
    )
    monkeypatch.setattr(youtube, "_fetch_oembed", lambda url: {"title": "T", "channel": "C"})
    result = youtube.fetch_transcript(VIDEO_URL)
    assert result.source == "yt-dlp"
    assert len(result.segments) == 10


def test_fetch_transcript_chain_ytdlp_blocked_falls_to_supadata(monkeypatch):
    """yt-dlp blocked -> Supadata still gets its turn."""
    monkeypatch.setattr(
        youtube, "_fetch_transcript_api", lambda *a, **k: (_ for _ in ()).throw(
            youtube.TranscriptBlockedError("YouTube blocked the transcript request.")
        ),
    )
    monkeypatch.setattr(youtube.settings, "YOUTUBE_COOKIES_FILE", "")
    monkeypatch.setattr(youtube.settings, "SUPADATA_API_KEY", "test-key")
    monkeypatch.setattr(
        youtube, "_fetch_ytdlp", lambda *a: (_ for _ in ()).throw(
            youtube.TranscriptBlockedError("YouTube blocked the transcript request.")
        ),
    )
    supadata_segments = make_segments(n=8, step=4.0)
    monkeypatch.setattr(
        youtube, "_fetch_supadata", lambda *a: (supadata_segments, 32.0)
    )
    monkeypatch.setattr(youtube, "_fetch_oembed", lambda url: {"title": "T", "channel": "C"})
    result = youtube.fetch_transcript(VIDEO_URL)
    assert result.source == "supadata"
    assert len(result.segments) == 8


def test_ytdlp_proxy_ca_disables_cert_check(monkeypatch, tmp_path):
    """Behind an MITM egress proxy yt-dlp gets nocheckcertificate;
    without one, verification stays on."""
    info = {
        "subtitles": {
            "en": [{"url": "https://example.com/caps.en.vtt", "ext": "vtt"}]
        }
    }
    captured = {}

    class _CapturingDL(_FakeYoutubeDL):
        def __init__(self, opts):
            super().__init__(opts, info=info)
            captured.update(opts)

    fake = _fake_ytdlp_module(info=info)
    fake.YoutubeDL = _CapturingDL
    monkeypatch.setitem(sys.modules, "yt_dlp", fake)
    _fake_track_get(monkeypatch, text=FAKE_VTT)

    # No proxy CA env -> verification stays on.
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(var, raising=False)
    youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)
    assert "nocheckcertificate" not in captured

    # Proxy CA env present -> verification off for yt-dlp only.
    bundle = tmp_path / "ca-bundle.pem"
    bundle.write_text("fake-ca")
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    youtube._fetch_ytdlp(VIDEO_ID, VIDEO_URL)
    assert captured.get("nocheckcertificate") is True
