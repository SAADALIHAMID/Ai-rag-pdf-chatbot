"""
YouTube summarizer (Phase 2 — Agentic Roadmap), v1: transcript-only.

A video is never "watched" — its captions are fetched as text, stored as a
document in ChromaDB (doc_id ``yt_<video_id>``) and summarized with the
Phase 1 map-reduce summarizer, so chat over the video works too (citations
carry a transcript timestamp in ``start_seconds`` instead of a page number).

Transcript sources, tried in this order:
  1. ``youtube-transcript-api`` (free, no key) — the same captions the
     YouTube web player shows, with per-segment timestamps.
  2. Same library with cookies from ``YOUTUBE_COOKIES_FILE`` — a cookies.txt
     (Mozilla format) from a THROWAWAY Google account, never the main
     account's. The library's own ``cookie_path`` argument is disabled in
     youtube-transcript-api 1.2.x, so the cookies are loaded into a
     ``requests.Session`` and passed as ``http_client`` instead.
  3. Supadata hosted API (``SUPADATA_API_KEY``) — a hosted transcript
     service that handles IP rotation itself, with an AI fallback for
     videos that have no captions. Optional: the app works without a key.
No Playwright and no yt-dlp/whisper in v1 — Chromium never runs on this
server, so the 512 MB Render RAM limit is not a problem here.

Limits (user-approved):
  - 100 completed summaries per calendar month (``youtube_usage.json``).
  - One active YouTube job at a time (asyncio lock).
  - 30 minutes maximum video length (``YOUTUBE_MAX_MINUTES``).
All user-facing messages are in English.
"""
import asyncio
import http.cookiejar
import json
import logging
import re
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import requests
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeRequestFailed,
    YouTubeTranscriptApiException,
)

from app.celery_app import update_task_progress
from app.chunker import chunk_pages_data
from app.config import settings
from app.summarizer import generate_summary, get_cached_summary, SummaryNotGeneratedError
from app.vectorstore import vector_store
from app.hybrid_retriever import hybrid_retriever

logger = logging.getLogger(__name__)

SUPADATA_BASE_URL = "https://api.supadata.ai/v1"
# How long a Supadata async (202) job may run before we give up.
SUPADATA_POLL_TIMEOUT_SECONDS = 120.0
SUPADATA_POLL_INTERVAL_SECONDS = 5.0
# Chapters group the transcript into ~5-minute blocks (at most 12).
CHAPTER_BLOCK_SECONDS = 300
CHAPTER_MAX_COUNT = 12

# ---------------------------------------------------------------------------
# Errors (all messages are user-facing, so they are plain English)
# ---------------------------------------------------------------------------


class YouTubeError(Exception):
    """Base error for the YouTube summarizer; str(e) is shown to the user."""


class TranscriptUnavailableError(YouTubeError):
    """The video has no captions, is unavailable, or cannot be fetched."""


class TranscriptBlockedError(YouTubeError):
    """YouTube blocked the request (IP / rate limit / bot check)."""


class VideoTooLongError(YouTubeError):
    """The video is longer than YOUTUBE_MAX_MINUTES."""


class MonthlyQuotaError(YouTubeError):
    """The monthly YouTube summary quota is exhausted."""


class SupadataNotConfiguredError(YouTubeError):
    """No SUPADATA_API_KEY is configured, so the hosted fallback is skipped."""


# ---------------------------------------------------------------------------
# Transcript data
# ---------------------------------------------------------------------------


@dataclass
class TranscriptResult:
    video_id: str
    url: str
    title: str
    channel: str
    thumbnail_url: str
    duration_seconds: Optional[float]
    segments: List[Dict[str, Any]]  # [{text, start (float seconds), duration}]
    source: str  # "transcript_api" | "transcript_api+cookies" | "supadata"


# ---------------------------------------------------------------------------
# URL handling
# ---------------------------------------------------------------------------

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_VIDEO_ID_PATTERNS = [
    re.compile(r"[?&]v=([A-Za-z0-9_-]{11})"),  # youtube.com/watch?v=, music.youtube.com
    re.compile(r"youtu\.be/([A-Za-z0-9_-]{11})"),
    re.compile(r"/shorts/([A-Za-z0-9_-]{11})"),
    re.compile(r"/embed/([A-Za-z0-9_-]{11})"),
    re.compile(r"/live/([A-Za-z0-9_-]{11})"),
    re.compile(r"/v/([A-Za-z0-9_-]{11})"),
]


def extract_video_id(url: str) -> str:
    """Return the 11-character YouTube video ID for a video URL.

    Handles watch?v=, youtu.be/, /shorts/, /embed/, /live/ and
    music.youtube.com links. Raises ValueError for anything else.
    """
    if not url or not isinstance(url, str):
        raise ValueError("Please paste a YouTube video link.")
    url = url.strip()
    host = urllib.parse.urlparse(url).netloc.lower().split(":")[0]
    if not (
        host == "youtu.be"
        or host.endswith("youtube.com")
        or host.endswith("youtube-nocookie.com")
    ):
        raise ValueError("That does not look like a YouTube video link.")
    for pattern in _VIDEO_ID_PATTERNS:
        match = pattern.search(url)
        if match:
            return match.group(1)
    raise ValueError("Could not find a video ID in that YouTube link.")


# ---------------------------------------------------------------------------
# Rasta A: youtube-transcript-api (free) — with optional cookies
# ---------------------------------------------------------------------------

# "No captions exist for this video" — Supadata's AI mode can still help.
_NO_TRANSCRIPT_ERRORS = (NoTranscriptFound, TranscriptsDisabled)
# "YouTube refused the request" — try cookies, then Supadata.
_BLOCKED_ERRORS = (
    RequestBlocked,
    IpBlocked,
    PoTokenRequired,
    YouTubeRequestFailed,
    CouldNotRetrieveTranscript,
)
# "This video cannot be transcribed at all."
_UNAVAILABLE_ERRORS = (
    VideoUnavailable,
    VideoUnplayable,
    AgeRestricted,
    InvalidVideoId,
)


def _load_cookies_session(cookies_file: str) -> Optional[requests.Session]:
    """Build a requests session carrying a Mozilla-format cookies.txt.

    Returns None (and logs a warning) when the file is missing or
    unreadable, so the caller falls back to a plain session.
    """
    try:
        jar = http.cookiejar.MozillaCookieJar(cookies_file)
        jar.load(ignore_discard=True, ignore_expires=True)
        session = requests.Session()
        session.cookies = jar  # type: ignore[assignment]
        logger.info(f"Loaded {len(jar)} cookies from {cookies_file}")
        return session
    except Exception as e:
        logger.warning(f"Could not load YouTube cookies from {cookies_file}: {e}")
        return None


def _rank_transcripts(transcript_list) -> list:
    """Best transcript first: manual English, generated English,
    manual any language, generated any language."""
    transcripts = list(transcript_list)

    def sort_key(t):
        lang = (getattr(t, "language_code", "") or "").lower()
        is_english = 0 if lang.startswith("en") else 1
        is_generated = 0 if not getattr(t, "is_generated", True) else 1
        return (is_english, is_generated)

    return sorted(transcripts, key=sort_key)


def _segments_from_snippets(snippets) -> List[Dict[str, Any]]:
    return [
        {
            "text": (s.text or "").strip(),
            "start": float(s.start),
            "duration": float(s.duration),
        }
        for s in snippets
        if (s.text or "").strip()
    ]


def _fetch_transcript_api(
    video_id: str, cookies_file: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Fetch timestamped transcript segments via youtube-transcript-api.

    Raises TranscriptUnavailableError when the video has no captions,
    TranscriptBlockedError when YouTube refuses the request.
    """
    session = None
    if cookies_file:
        session = _load_cookies_session(cookies_file)
    api = (
        YouTubeTranscriptApi(http_client=session)
        if session is not None
        else YouTubeTranscriptApi()
    )
    try:
        transcript_list = api.list(video_id)
    except _NO_TRANSCRIPT_ERRORS as e:
        raise TranscriptUnavailableError(
            "This video has no captions, so no transcript is available."
        ) from e
    except _UNAVAILABLE_ERRORS as e:
        raise TranscriptUnavailableError(
            "This video is unavailable, private, or age-restricted."
        ) from e
    except _BLOCKED_ERRORS as e:
        raise TranscriptBlockedError(
            "YouTube blocked the transcript request. Try again later."
        ) from e
    except YouTubeTranscriptApiException as e:
        raise TranscriptBlockedError(
            f"YouTube transcript request failed: {e}"
        ) from e

    candidates = _rank_transcripts(transcript_list)
    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            fetched = candidate.fetch()
            segments = _segments_from_snippets(fetched)
            if segments:
                return segments
        except _NO_TRANSCRIPT_ERRORS as e:
            last_error = e
        except _BLOCKED_ERRORS as e:
            last_error = e
        except YouTubeTranscriptApiException as e:
            last_error = e
    if isinstance(last_error, _BLOCKED_ERRORS):
        raise TranscriptBlockedError(
            "YouTube blocked the transcript request. Try again later."
        )
    raise TranscriptUnavailableError(
        "This video has no captions, so no transcript is available."
    )


# ---------------------------------------------------------------------------
# Metadata: title / channel / thumbnail via YouTube oEmbed (free, no key)
# ---------------------------------------------------------------------------


def _fetch_oembed(url: str) -> Dict[str, str]:
    """Best-effort video metadata from YouTube oEmbed. Never raises."""
    try:
        resp = httpx.get(
            "https://www.youtube.com/oembed",
            params={"url": url, "format": "json"},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return {}
        data = resp.json()
        return {
            "title": str(data.get("title", "") or ""),
            "channel": str(data.get("author_name", "") or ""),
            "thumbnail_url": str(data.get("thumbnail_url", "") or ""),
        }
    except Exception as e:
        logger.warning(f"YouTube oEmbed lookup failed for {url}: {e}")
        return {}


# ---------------------------------------------------------------------------
# Rasta 3: Supadata hosted transcript API (optional fallback)
# ---------------------------------------------------------------------------


def _supadata_headers() -> Dict[str, str]:
    return {"x-api-key": settings.SUPADATA_API_KEY}


def _segment_from_dict(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize one Supadata segment dict to {text, start, duration}.

    Supadata reports ``offset`` and ``duration`` in MILLISECONDS (verified
    against the live API); they are converted to seconds here.
    """
    text = item.get("text") or item.get("content") or ""
    text = str(text).strip()
    if not text:
        return None
    if item.get("offset") is not None:
        try:
            start = float(item["offset"]) / 1000.0
        except (TypeError, ValueError):
            start = 0.0
    else:
        try:
            start = float(item.get("start", item.get("start_time", 0.0)))
        except (TypeError, ValueError):
            start = 0.0
    duration = item.get("duration", item.get("dur"))
    if duration is None and item.get("end") is not None:
        try:
            duration = float(item["end"]) / 1000.0 - start
        except (TypeError, ValueError):
            duration = 0.0
    try:
        duration = float(duration) / 1000.0 if duration is not None else 0.0
    except (TypeError, ValueError):
        duration = 0.0
    return {"text": text, "start": start, "duration": max(duration, 0.0)}


def _split_plain_text(text: str) -> List[Dict[str, Any]]:
    """Split a timestamp-less transcript into ~1000-char pseudo-segments."""
    words = text.split()
    segments: List[Dict[str, Any]] = []
    current: List[str] = []
    current_len = 0
    for word in words:
        if current and current_len + len(word) + 1 > 1000:
            segments.append({"text": " ".join(current), "start": 0.0, "duration": 0.0})
            current, current_len = [], 0
        current.append(word)
        current_len += len(word) + 1
    if current:
        segments.append({"text": " ".join(current), "start": 0.0, "duration": 0.0})
    return segments


def _parse_supadata_payload(payload: Dict[str, Any]):
    """Parse a Supadata transcript payload.

    Returns (segments, duration_seconds|None). Accepts the segment list
    under "segments"/"content"/"transcript", or a plain "text" string.
    """
    if isinstance(payload.get("data"), dict):
        payload = payload["data"]
    duration = None
    for key in ("duration", "duration_seconds", "video_duration", "videoDuration"):
        if payload.get(key) is not None:
            try:
                duration = float(payload[key])
                break
            except (TypeError, ValueError):
                pass
    raw_segments = None
    for key in ("segments", "content", "transcript"):
        value = payload.get(key)
        if isinstance(value, list) and value:
            raw_segments = value
            break
    if raw_segments is not None:
        segments = [
            seg
            for item in raw_segments
            if isinstance(item, dict) and (seg := _segment_from_dict(item)) is not None
        ]
        if segments:
            return segments, duration
    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        return _split_plain_text(text), duration
    return [], duration


def _supadata_get(url: str, params: Optional[Dict[str, Any]] = None):
    """One Supadata GET, with a single retry after 1.2s on HTTP 429
    (the free tier allows 1 request per second)."""
    resp = None
    for attempt in (1, 2):
        try:
            resp = httpx.get(
                url, params=params, headers=_supadata_headers(), timeout=30.0
            )
        except Exception as e:
            raise YouTubeError(f"Supadata request failed: {e}") from e
        if resp.status_code == 429 and attempt == 1:
            time.sleep(1.2)
            continue
        return resp
    return resp


def _fetch_supadata(
    url: str,
    video_id: str,
    poll_interval: float = SUPADATA_POLL_INTERVAL_SECONDS,
    timeout: float = SUPADATA_POLL_TIMEOUT_SECONDS,
):
    """Fetch a transcript from Supadata. Returns (segments, duration|None).

    200 = synchronous result; 202 = async job, polled until done.
    Raises SupadataNotConfiguredError when no API key is set.
    """
    if not settings.SUPADATA_API_KEY:
        raise SupadataNotConfiguredError(
            "Supadata is not configured (no SUPADATA_API_KEY)."
        )
    params = {"url": url, "mode": "auto"}
    resp = _supadata_get(f"{SUPADATA_BASE_URL}/transcript", params=params)
    if resp.status_code in (401, 403):
        raise YouTubeError(
            "Supadata rejected the API key. Check SUPADATA_API_KEY."
        )
    if resp.status_code == 402:
        raise YouTubeError(
            "Supadata credits ran out for this month. Wait for next month "
            "or upgrade the Supadata plan."
        )
    if resp.status_code == 202:
        try:
            job_id = resp.json().get("jobId") or resp.json().get("job_id")
        except Exception:
            job_id = None
        if not job_id:
            raise YouTubeError("Supadata returned an async job without a job ID.")
        return _poll_supadata(job_id, poll_interval, timeout)
    if resp.status_code != 200:
        raise YouTubeError(
            f"Supadata request failed (HTTP {resp.status_code})."
        )
    try:
        payload = resp.json()
    except Exception as e:
        raise YouTubeError(f"Supadata returned an unreadable response: {e}") from e
    segments, duration = _parse_supadata_payload(payload)
    if not segments:
        raise TranscriptUnavailableError(
            "Supadata could not produce a transcript for this video."
        )
    return segments, duration


def _poll_supadata(
    job_id: str,
    poll_interval: float = SUPADATA_POLL_INTERVAL_SECONDS,
    timeout: float = SUPADATA_POLL_TIMEOUT_SECONDS,
):
    """Poll a Supadata async transcript job until it finishes."""
    deadline = time.monotonic() + timeout
    while True:
        resp = _supadata_get(f"{SUPADATA_BASE_URL}/transcript/{job_id}")
        if resp.status_code == 200:
            try:
                payload = resp.json()
            except Exception:
                payload = {}
            status = str(payload.get("status", "") or "").lower()
            if status in ("failed", "error"):
                raise YouTubeError(
                    "Supadata could not transcribe this video: "
                    f"{payload.get('error') or payload.get('message') or 'unknown error'}"
                )
            segments, duration = _parse_supadata_payload(payload)
            if segments:
                return segments, duration
            if status == "done":
                raise TranscriptUnavailableError(
                    "Supadata could not produce a transcript for this video."
                )
        if time.monotonic() >= deadline:
            raise YouTubeError(
                "Supadata transcript job timed out. Try again later."
            )
        time.sleep(poll_interval)


# ---------------------------------------------------------------------------
# Orchestrator: try each source in order
# ---------------------------------------------------------------------------


def fetch_transcript(url: str) -> TranscriptResult:
    """Fetch a video's transcript, trying each source in order.

    1. youtube-transcript-api (free)
    2. Same library with cookies (if YOUTUBE_COOKIES_FILE is set)
    3. Supadata hosted API (if SUPADATA_API_KEY is set)
    """
    video_id = extract_video_id(url)
    meta = _fetch_oembed(url)

    def build(segments, duration, source):
        if duration is None and segments:
            last = segments[-1]
            duration = float(last["start"]) + float(last["duration"])
        return TranscriptResult(
            video_id=video_id,
            url=url,
            title=meta.get("title") or f"YouTube video {video_id}",
            channel=meta.get("channel", ""),
            thumbnail_url=meta.get("thumbnail_url", ""),
            duration_seconds=duration,
            segments=segments,
            source=source,
        )

    last_error: Optional[Exception] = None

    # 1. Free library, no cookies.
    try:
        return build(_fetch_transcript_api(video_id), None, "transcript_api")
    except TranscriptUnavailableError as e:
        # No captions exist — Supadata's AI mode can still generate one.
        last_error = e
    except TranscriptBlockedError as e:
        last_error = e
        # 2. Same library, with cookies (throwaway account).
        if settings.YOUTUBE_COOKIES_FILE:
            try:
                return build(
                    _fetch_transcript_api(
                        video_id, cookies_file=settings.YOUTUBE_COOKIES_FILE
                    ),
                    None,
                    "transcript_api+cookies",
                )
            except YouTubeError as e2:
                last_error = e2

    # 3. Hosted fallback.
    if settings.SUPADATA_API_KEY:
        try:
            segments, duration = _fetch_supadata(url, video_id)
            return build(segments, duration, "supadata")
        except SupadataNotConfiguredError:
            pass
        except YouTubeError as e:
            last_error = e

    if last_error is not None:
        raise last_error
    raise TranscriptUnavailableError(
        "Could not fetch a transcript for this video."
    )


# ---------------------------------------------------------------------------
# Chapters
# ---------------------------------------------------------------------------


def _chapter_title(block_text: str) -> str:
    words = block_text.split()
    title = " ".join(words[:8]).strip()
    return title or "Introduction"


def _group_segments(segments: List[Dict[str, Any]], block_seconds: int = CHAPTER_BLOCK_SECONDS):
    """Group segments into ~block_seconds blocks. Returns a list of
    (block_start_seconds, [segments])."""
    blocks: List[Any] = []
    current: List[Dict[str, Any]] = []
    current_start: Optional[float] = None
    for seg in segments:
        start = float(seg["start"])
        if current_start is None:
            current_start = start
        if current and start - current_start >= block_seconds:
            blocks.append((current_start, current))
            current, current_start = [], start
        current.append(seg)
    if current:
        blocks.append((current_start or 0.0, current))
    return blocks


def build_chapters(
    segments: List[Dict[str, Any]],
    block_seconds: int = CHAPTER_BLOCK_SECONDS,
    max_chapters: int = CHAPTER_MAX_COUNT,
) -> List[Dict[str, Any]]:
    """Chapter list: one chapter per ~5-minute block of the transcript."""
    chapters = []
    for start, block_segments in _group_segments(segments, block_seconds):
        text = " ".join(s["text"] for s in block_segments)
        chapters.append({"start_seconds": float(start), "title": _chapter_title(text)})
    return chapters[:max_chapters]


# ---------------------------------------------------------------------------
# Store the transcript as a ChromaDB document (chat works too)
# ---------------------------------------------------------------------------


def _find_chunk_start(chunk_text: str, block_text: str, block_segments) -> float:
    """Find where a chunk begins inside its block, via the first words of
    the chunk text. Falls back to the block's start time."""
    block_start = float(block_segments[0]["start"]) if block_segments else 0.0
    probe = " ".join(chunk_text.split())[:60]
    if not probe:
        return block_start
    idx = block_text.find(probe)
    if idx < 0:
        # Try a shorter probe — the splitter may have trimmed the start.
        probe = probe[:30]
        idx = block_text.find(probe) if probe else -1
    if idx < 0:
        return block_start
    # Map the character offset back to the segment containing it.
    offset = 0
    for seg in block_segments:
        seg_len = len(seg["text"]) + 1  # +1 for the joining space
        if offset <= idx < offset + seg_len:
            return float(seg["start"])
        offset += seg_len
    return block_start


def _assign_chunk_starts(chunks: List[Dict[str, Any]], blocks) -> None:
    """Set start_seconds on every chunk from its position in the transcript."""
    for chunk in chunks:
        page = int(chunk.get("page_number", 1))
        if 1 <= page <= len(blocks):
            block_start, block_segments = blocks[page - 1]
            block_text = " ".join(s["text"] for s in block_segments)
            chunk["start_seconds"] = _find_chunk_start(
                chunk["text"], block_text, block_segments
            )
        else:
            chunk["start_seconds"] = 0.0


def store_transcript_as_document(
    video_id: str, title: str, segments: List[Dict[str, Any]]
):
    """Index a transcript in ChromaDB as doc ``yt_<video_id>``.

    Returns (doc_id, chunk_count, already_indexed). Reuses the document
    chunker; each chunk keeps its transcript timestamp in start_seconds.
    """
    doc_id = f"yt_{video_id}"
    existing = vector_store.get_all_chunks_for_doc(doc_id)
    if existing:
        return doc_id, len(existing), True
    blocks = _group_segments(segments)
    pages_data = [
        {"page": i + 1, "text": " ".join(s["text"] for s in segs)}
        for i, (_start, segs) in enumerate(blocks)
    ]
    chunks = chunk_pages_data(pages_data, doc_id, title)
    _assign_chunk_starts(chunks, blocks)
    vector_store.add_chunks(chunks, file_hash=doc_id, total_pages=len(blocks))
    hybrid_retriever.update_bm25_index(doc_id)
    return doc_id, len(chunks), False


def _chapters_from_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rebuild the chapter list from stored chunks (cache-hit fast path)."""
    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for chunk in chunks:
        by_page.setdefault(int(chunk.get("page_number", 1)), []).append(chunk)
    chapters = []
    for page in sorted(by_page):
        page_chunks = sorted(
            by_page[page], key=lambda c: c.get("chunk_id", "")
        )
        first_text = page_chunks[0].get("text", "") if page_chunks else ""
        starts = [
            float(c["start_seconds"])
            for c in page_chunks
            if c.get("start_seconds") is not None
        ]
        chapters.append(
            {
                "start_seconds": min(starts) if starts else 0.0,
                "title": _chapter_title(first_text),
            }
        )
    return chapters[:CHAPTER_MAX_COUNT]


# ---------------------------------------------------------------------------
# Monthly quota (JSON file under the data dir, keyed by YYYY-MM)
# ---------------------------------------------------------------------------


def _usage_path() -> Path:
    return settings.DATA_DIR / "youtube_usage.json"


def _read_usage_file() -> Dict[str, int]:
    try:
        with open(_usage_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): int(v) for k, v in data.items()}
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def get_usage() -> Dict[str, Any]:
    """{month, used, limit, remaining} for the current calendar month."""
    month = _current_month()
    used = _read_usage_file().get(month, 0)
    limit = settings.YOUTUBE_MONTHLY_LIMIT
    return {
        "month": month,
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used),
    }


def _increment_usage() -> Dict[str, Any]:
    """Count one completed summary. Only the current month is kept."""
    month = _current_month()
    data = {month: _read_usage_file().get(month, 0) + 1}
    path = _usage_path()
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    tmp_path.replace(path)
    return get_usage()


# ---------------------------------------------------------------------------
# Job state + runner (one active job at a time)
# ---------------------------------------------------------------------------

_youtube_jobs: Dict[str, Dict[str, Any]] = {}
# The single-job lock is created lazily per event loop: the app runs one
# loop in production, but tests mix asyncio.run() and the TestClient
# portal, and an asyncio.Lock bound to one loop cannot be used in another.
_youtube_lock: Optional[asyncio.Lock] = None
_youtube_lock_loop: Any = None


def _get_youtube_lock() -> asyncio.Lock:
    global _youtube_lock, _youtube_lock_loop
    loop = asyncio.get_running_loop()
    if _youtube_lock is None or _youtube_lock_loop is not loop:
        _youtube_lock = asyncio.Lock()
        _youtube_lock_loop = loop
    return _youtube_lock


def get_youtube_job(job_id: str) -> Optional[Dict[str, Any]]:
    return _youtube_jobs.get(job_id)


def youtube_busy() -> bool:
    """True while a YouTube job is running (one active job at a time)."""
    return bool(_youtube_lock is not None and _youtube_lock.locked())


def init_youtube_job(job_id: str) -> None:
    """Create the pending job record so GET finds it immediately."""
    _set_job(job_id, "pending", "Queued", 0)


def _set_job(
    job_id: str,
    status: str,
    stage: str = "",
    progress: int = 0,
    doc_id: str = "",
    filename: str = "",
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    """Update the job record and mirror it into the upload progress store."""
    job: Dict[str, Any] = {
        "job_id": job_id,
        "status": status,
        "stage": stage,
        "progress": progress,
    }
    if result is not None:
        job["result"] = result
    if error is not None:
        job["error"] = error
    _youtube_jobs[job_id] = job
    mirror_status = {
        "pending": "queued",
        "processing": "processing",
        "done": "completed",
        "error": "error",
    }.get(status, status)
    update_task_progress(
        job_id, doc_id, filename, mirror_status, progress, stage or status
    )


async def run_youtube_job(job_id: str, url: str, detail: str) -> None:
    """Fetch → length check → index → summarize → count quota.

    Runs as a FastAPI background task; holds the single-job lock for the
    whole run. Blocking work (network, ONNX embedding) runs in a thread
    so the event loop stays free.
    """
    lock = _get_youtube_lock()
    async with lock:
        doc_id = ""
        filename = url
        try:
            video_id = extract_video_id(url)
            doc_id = f"yt_{video_id}"
            _set_job(job_id, "processing", "Checking video", 5, doc_id, filename)

            # Fast path: already summarized — return the cached result
            # without re-fetching and without counting quota.
            existing_chunks = await asyncio.to_thread(
                vector_store.get_all_chunks_for_doc, doc_id
            )
            if existing_chunks:
                try:
                    cached = get_cached_summary(doc_id, detail)
                except SummaryNotGeneratedError:
                    cached = None
                if cached is not None:
                    meta = await asyncio.to_thread(_fetch_oembed, url)
                    result = {
                        "video_id": video_id,
                        "url": url,
                        "title": cached.get("filename", f"YouTube video {video_id}"),
                        "channel": meta.get("channel", ""),
                        "thumbnail_url": meta.get("thumbnail_url", ""),
                        "duration_seconds": None,
                        "doc_id": doc_id,
                        "summary": cached,
                        "chapters": _chapters_from_chunks(existing_chunks),
                    }
                    _set_job(
                        job_id, "done", "Summary loaded from cache", 100,
                        doc_id, result["title"], result=result,
                    )
                    return

            _set_job(
                job_id, "processing", "Fetching transcript", 15, doc_id, filename
            )
            transcript = await asyncio.to_thread(fetch_transcript, url)
            filename = transcript.title

            # Length cap — checked before any indexing or LLM work, so a
            # too-long video burns no summary credits.
            # NOTE: for Supadata AI mode the transcript itself may already
            # have cost credits before the length is known; the cap still
            # stops all further work.
            duration = transcript.duration_seconds
            if duration is not None and duration > settings.YOUTUBE_MAX_MINUTES * 60:
                raise VideoTooLongError(
                    f"This video is {int(duration // 60)} minutes long. "
                    f"Videos over {settings.YOUTUBE_MAX_MINUTES} minutes are "
                    "not supported yet."
                )

            _set_job(
                job_id, "processing", "Indexing transcript", 45, doc_id, filename
            )
            _doc_id, chunk_count, _cached = await asyncio.to_thread(
                store_transcript_as_document,
                transcript.video_id,
                transcript.title,
                transcript.segments,
            )
            logger.info(
                f"YouTube {transcript.video_id}: indexed {chunk_count} chunks "
                f"(source={transcript.source})"
            )

            _set_job(
                job_id, "processing", "Summarizing video", 70, doc_id, filename
            )
            summary = await generate_summary(doc_id, detail=detail)

            chapters = build_chapters(transcript.segments)
            result = {
                "video_id": transcript.video_id,
                "url": url,
                "title": transcript.title,
                "channel": transcript.channel,
                "thumbnail_url": transcript.thumbnail_url,
                "duration_seconds": duration,
                "doc_id": doc_id,
                "summary": summary,
                "chapters": chapters,
            }
            _increment_usage()
            _set_job(
                job_id, "done", "Summary ready", 100,
                doc_id, filename, result=result,
            )
        except VideoTooLongError as e:
            logger.info(f"YouTube job {job_id} rejected (too long): {e}")
            _set_job(job_id, "error", "Video too long", 0, doc_id, filename, error=str(e))
        except YouTubeError as e:
            logger.info(f"YouTube job {job_id} failed: {e}")
            _set_job(job_id, "error", "Transcript failed", 0, doc_id, filename, error=str(e))
        except ValueError as e:
            _set_job(job_id, "error", "Invalid link", 0, doc_id, filename, error=str(e))
        except RuntimeError as e:
            # Groq API key missing (llm_client.complete raises RuntimeError).
            logger.error(f"YouTube job {job_id} failed: {e}")
            _set_job(
                job_id, "error", "Summary failed", 0, doc_id, filename,
                error=f"Summary service is not available: {e}",
            )
        except Exception as e:
            logger.error(f"YouTube job {job_id} failed: {e}", exc_info=True)
            _set_job(
                job_id, "error", "Summary failed", 0, doc_id, filename,
                error=f"YouTube summary failed: {e}",
            )
