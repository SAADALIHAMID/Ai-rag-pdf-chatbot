"""
YouTube summarizer (Phase 2 — Agentic Roadmap), v1: transcript-only.

A video is never "watched" — its captions are fetched as text and
summarized with the Phase 1 map-reduce summarizer over in-memory
text chunks (lazy indexing): the summary path never touches ChromaDB
and never loads the ONNX embedding model, so a long video cannot
OOM-kill the 512 MB Render worker the way the old index-first flow
did (29 Nov 2026: 501 MB peak, backend crash). The transcript is
cached as JSON next to the summary cache; on the FIRST chat question
about a video, the cached transcript is indexed once
(``ensure_indexed_for_chat``) and chat then works normally, with
citations carrying a transcript timestamp in ``start_seconds``
instead of a page number.

Transcript sources, tried in this order:
  1. ``youtube-transcript-api`` (free, no key) — the same captions the
     YouTube web player shows, with per-segment timestamps.
  2. Same library with cookies from ``YOUTUBE_COOKIES_FILE`` — a cookies.txt
     (Mozilla format) from a THROWAWAY Google account, never the main
     account's. The library's own ``cookie_path`` argument is disabled in
     youtube-transcript-api 1.2.x, so the cookies are loaded into a
     ``requests.Session`` and passed as ``http_client`` instead.
  3. yt-dlp subtitles-only (free, no key, no media download) — resolves
     the caption-track URL and fetches the track text. Sits BEFORE
     Supadata so no credits burn when it works.
  4. Supadata hosted API (``SUPADATA_API_KEY``) — a hosted transcript
     service that handles IP rotation itself, with an AI fallback for
     videos that have no captions. Optional: the app works without a key.
No Playwright and no Whisper — Chromium never runs on this server,
so the 512 MB Render RAM limit is not a problem here.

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
import os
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
from app.summarizer import (
    generate_summary_from_chunks,
    get_cached_summary,
    SummaryNotGeneratedError,
)
from app.transcript_cache import (
    delete_transcript_cache,
    load_transcript_cache,
    save_transcript_cache,
)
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
    source: str  # "transcript_api" | "transcript_api+cookies" | "yt-dlp" | "supadata"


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
# Rasta 3: yt-dlp subtitles-only (free, no key, no media download)
# ---------------------------------------------------------------------------
#
# yt-dlp is used ONLY to resolve the caption-track URL (extract_info with
# download=False) and the track itself is then fetched with httpx. No
# video or audio is ever downloaded — there is no Whisper step and no
# audio handling anywhere in this module.
#
# Player clients: "android_vr" and "tv" are tried because they do not
# need a PO token (the token dance is what the transcript library trips
# over on datacenter IPs). Extractor args are kept minimal on purpose —
# extra flags break more often than they help.
# Best effort only: on Render's flagged IP this rung can still be
# blocked, and then the chain moves on to Supadata as before.


# Timestamp line of a VTT / SRT cue: "00:01:23.456 --> 00:01:26.789".
_VTT_TS_RE = re.compile(
    r"(\d+):(\d+):(\d+)[.,](\d+)\s*-->\s*(\d+):(\d+):(\d+)[.,](\d+)"
)
_VTT_TAG_RE = re.compile(r"<[^>]+>")


def _parse_vtt_cues(text: str) -> List[Dict[str, Any]]:
    """Parse VTT (or SRT — same cue shape) into {text, start, duration}.

    Strips markup tags and merges consecutive cues with identical text
    (auto-captions repeat the same line across cues).
    """
    segments: List[Dict[str, Any]] = []
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        match = _VTT_TS_RE.search(lines[i])
        if not match:
            i += 1
            continue
        start = (
            int(match.group(1)) * 3600
            + int(match.group(2)) * 60
            + int(match.group(3))
            + int(match.group(4)) / 1000.0
        )
        end = (
            int(match.group(5)) * 3600
            + int(match.group(6)) * 60
            + int(match.group(7))
            + int(match.group(8)) / 1000.0
        )
        i += 1
        cue_lines: List[str] = []
        while i < len(lines) and lines[i].strip():
            cue_lines.append(lines[i].strip())
            i += 1
        cue_text = _VTT_TAG_RE.sub("", " ".join(cue_lines))
        cue_text = cue_text.replace("&nbsp;", " ").replace("&amp;", "&").strip()
        if cue_text:
            segments.append(
                {
                    "text": cue_text,
                    "start": start,
                    "duration": max(0.0, end - start),
                }
            )
    deduped: List[Dict[str, Any]] = []
    for seg in segments:
        if deduped and deduped[-1]["text"] == seg["text"]:
            prev = deduped[-1]
            prev["duration"] = max(
                prev["duration"], seg["start"] + seg["duration"] - prev["start"]
            )
            continue
        deduped.append(seg)
    return deduped


def _parse_json3_cues(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse a YouTube json3 caption track into segments."""
    segments: List[Dict[str, Any]] = []
    for event in payload.get("events", []) or []:
        if not isinstance(event, dict):
            continue
        parts = event.get("segs")
        if not parts:
            continue
        text = "".join(
            str(s.get("utf8", "")) for s in parts if isinstance(s, dict)
        )
        text = text.replace("\n", " ").strip()
        if not text:
            continue
        try:
            start = float(event.get("tStartMs", 0)) / 1000.0
            duration = float(event.get("dDurationMs", 0)) / 1000.0
        except (TypeError, ValueError):
            continue
        segments.append({"text": text, "start": start, "duration": max(duration, 0.0)})
    return segments


def _pick_subtitle_track(info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Pick the best caption track from yt-dlp info.

    Order: manual English, automatic English, manual any language,
    automatic any language. Within a language prefer vtt, then json3,
    then srt. Returns the track dict ({url, ext}) or None.
    """
    for key in ("subtitles", "automatic_captions"):
        tracks = info.get(key) or {}
        if not isinstance(tracks, dict):
            continue
        lang = None
        for candidate in ("en", "en-US", "en-GB"):
            if candidate in tracks:
                lang = candidate
                break
        if lang is None:
            for candidate in sorted(tracks):
                if candidate.startswith("en"):
                    lang = candidate
                    break
        if lang is None and tracks:
            lang = sorted(tracks)[0]
        if lang is None:
            continue
        entries = tracks.get(lang) or []
        for ext in ("vtt", "json3", "srt"):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("ext") == ext and entry.get("url"):
                    return entry
        for entry in entries:
            if isinstance(entry, dict) and entry.get("url"):
                return entry
    return None


def _proxy_ca_bundle() -> Optional[str]:
    """Extra CA bundle for MITM egress proxies (this VM, corporate nets).

    The sandbox sets SSL_CERT_FILE / REQUESTS_CA_BUNDLE to the proxy's
    CA, and httpx/requests honor those — but yt-dlp's curl_cffi handler
    verifies against its own bundled certifi store and has no option to
    add an extra CA. The only supported lever is ``nocheckcertificate``,
    so _fetch_ytdlp enables it ONLY when one of these variables points
    at an existing file (i.e. the operator already trusts that proxy).
    On Render no such variable is set, so verification stays on.
    """
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        path = os.environ.get(var)
        if path and os.path.isfile(path):
            return path
    return None


def _fetch_ytdlp(video_id: str, url: str) -> List[Dict[str, Any]]:
    """Fetch subtitle segments via yt-dlp (subtitles only).

    Raises TranscriptUnavailableError when the video has no subtitles,
    TranscriptBlockedError when YouTube asks for a sign-in / bot check.
    Never downloads video or audio.
    """
    if not settings.YOUTUBE_YTDLP_ENABLED:
        raise TranscriptUnavailableError("yt-dlp subtitles are disabled.")
    try:
        import yt_dlp
    except ImportError as e:
        raise TranscriptUnavailableError("yt-dlp is not installed.") from e

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "cachedir": False,
        "socket_timeout": settings.YOUTUBE_YTDLP_TIMEOUT_SECONDS,
        "extractor_args": {
            "youtube": {
                # Player clients that do not need a PO token, in order.
                # Evidence 29 Nov 2026 (this VM's egress IP): "android"
                # works; "android_vr"/"tv" alone got "Sign in to confirm
                # you're not a bot"; "web"/"ios"/"mweb" failed with
                # "Requested format is not available". yt-dlp tries the
                # next client when one fails, so the list is a fallback
                # chain, not a single choice. On Render's flagged IP the
                # outcome may differ — best effort, Supadata is next.
                "player_client": ["android", "android_vr", "tv"],
            }
        },
    }
    ca_bundle = _proxy_ca_bundle()
    if ca_bundle:
        # MITM egress proxy (see _proxy_ca_bundle): yt-dlp cannot be
        # told to trust an extra CA, so verification is switched off
        # ONLY in that case. Everywhere else it stays on.
        ydl_opts["nocheckcertificate"] = True
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:
        message = str(e)
        lowered = message.lower()
        if (
            "sign in to confirm" in lowered
            or "not a bot" in lowered
            or "403" in message
            or "forbidden" in lowered
        ):
            raise TranscriptBlockedError(
                "YouTube blocked the transcript request. Try again later."
            ) from e
        raise TranscriptUnavailableError(
            "yt-dlp could not read this video's captions."
        ) from e

    if not isinstance(info, dict):
        raise TranscriptUnavailableError(
            "yt-dlp could not read this video's captions."
        )
    track = _pick_subtitle_track(info)
    if track is None:
        raise TranscriptUnavailableError(
            "This video has no subtitles, so no transcript is available."
        )
    try:
        resp = httpx.get(
            track["url"], timeout=float(settings.YOUTUBE_YTDLP_TIMEOUT_SECONDS)
        )
        if resp.status_code != 200:
            raise TranscriptUnavailableError(
                "yt-dlp found subtitles but the caption file could not be downloaded."
            )
    except TranscriptUnavailableError:
        raise
    except Exception as e:
        raise TranscriptUnavailableError(
            "yt-dlp found subtitles but the caption file could not be downloaded."
        ) from e

    ext = str(track.get("ext", "")).lower()
    if ext == "json3":
        try:
            segments = _parse_json3_cues(resp.json())
        except Exception as e:
            raise TranscriptUnavailableError(
                "yt-dlp returned a subtitle track that could not be parsed."
            ) from e
    else:
        segments = _parse_vtt_cues(resp.text)
    if not segments:
        raise TranscriptUnavailableError(
            "yt-dlp returned a subtitle track with no usable text."
        )
    logger.info(
        f"yt-dlp subtitles for {video_id}: {len(segments)} segments "
        f"(ext={ext or 'vtt'})"
    )
    return segments


# ---------------------------------------------------------------------------
# Rasta 4: Supadata hosted transcript API (optional fallback)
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
    3. yt-dlp subtitles-only (free, no media download)
    4. Supadata hosted API (if SUPADATA_API_KEY is set)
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

    # 3. yt-dlp subtitles-only (free, no key, no media download).
    # Sits BEFORE Supadata so no credits burn when it works.
    if settings.YOUTUBE_YTDLP_ENABLED:
        try:
            return build(_fetch_ytdlp(video_id, url), None, "yt-dlp")
        except YouTubeError as e:
            last_error = e

    # 4. Hosted fallback.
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


def build_text_chunks(
    video_id: str, title: str, segments: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Chunk a transcript into text chunk dicts (no embedding, no Chroma).

    Same chunking as indexing uses, so the summary and the later chat
    index see identical chunks. Each chunk keeps its transcript
    timestamp in start_seconds.
    """
    doc_id = f"yt_{video_id}"
    blocks = _group_segments(segments)
    pages_data = [
        {"page": i + 1, "text": " ".join(s["text"] for s in segs)}
        for i, (_start, segs) in enumerate(blocks)
    ]
    chunks = chunk_pages_data(pages_data, doc_id, title)
    _assign_chunk_starts(chunks, blocks)
    return chunks


def store_transcript_as_document(
    video_id: str, title: str, segments: List[Dict[str, Any]]
):
    """Index a transcript in ChromaDB as doc ``yt_<video_id>``.

    Returns (doc_id, chunk_count, already_indexed). Only called on the
    first chat question about a video (lazy indexing) — never on the
    summary path.
    """
    doc_id = f"yt_{video_id}"
    existing = vector_store.get_all_chunks_for_doc(doc_id)
    if existing:
        return doc_id, len(existing), True
    chunks = build_text_chunks(video_id, title, segments)
    total_pages = max((c.get("page_number", 1) for c in chunks), default=0)
    vector_store.add_chunks(chunks, file_hash=doc_id, total_pages=total_pages)
    hybrid_retriever.update_bm25_index(doc_id)
    return doc_id, len(chunks), False


def youtube_needs_indexing(doc_id: str) -> bool:
    """Cheap check: would a first chat question on this video need to
    index the transcript first? True only for a yt_ doc with no Chroma
    chunks yet and a cached transcript to index from."""
    if not doc_id.startswith("yt_"):
        return False
    if vector_store.get_all_chunks_for_doc(doc_id):
        return False
    return load_transcript_cache(doc_id) is not None


def ensure_indexed_for_chat(doc_id: str) -> Dict[str, Any]:
    """Index a summarized YouTube video for chat, on first use only.

    Returns {"indexed": bool, "chunk_count": int} — "indexed" is True
    only when this call actually embedded the transcript. No-op for
    non-yt docs, already-indexed docs, and videos with no transcript
    cache (e.g. cache wiped by a redeploy): the caller then answers
    from whatever retrieval finds, exactly as it does for any missing
    document. Never re-fetches YouTube and never burns Supadata credits.
    """
    if not doc_id.startswith("yt_"):
        return {"indexed": False, "chunk_count": 0}
    existing = vector_store.get_all_chunks_for_doc(doc_id)
    if existing:
        return {"indexed": False, "chunk_count": len(existing)}
    cached = load_transcript_cache(doc_id)
    if cached is None:
        return {"indexed": False, "chunk_count": 0}
    video_id = doc_id[len("yt_"):]
    _doc_id, count, _already = store_transcript_as_document(
        video_id, cached.get("title") or f"YouTube video {video_id}",
        cached["segments"],
    )
    logger.info(f"YouTube {video_id}: lazy-indexed {count} chunks for chat")
    return {"indexed": True, "chunk_count": count}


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
    """Fetch → length check → summarize from text chunks → count quota.

    Lazy indexing: the transcript is chunked in memory and summarized
    directly — no ChromaDB write, no ONNX model load — so a long video
    cannot OOM-kill the 512 MB worker. The transcript is cached as JSON
    next to the summary cache; chat indexes it on first use
    (``ensure_indexed_for_chat``).

    Runs as a FastAPI background task; holds the single-job lock for the
    whole run. Blocking work (network) runs in a thread so the event
    loop stays free.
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
            # without re-fetching and without counting quota. Chapters
            # rebuild from the cached transcript segments.
            cached = load_transcript_cache(doc_id)
            if cached is not None:
                try:
                    summary = get_cached_summary(doc_id, detail)
                except SummaryNotGeneratedError:
                    summary = None
                if summary is not None:
                    meta = await asyncio.to_thread(_fetch_oembed, url)
                    result = {
                        "video_id": video_id,
                        "url": url,
                        "title": summary.get("filename", f"YouTube video {video_id}"),
                        "channel": meta.get("channel", ""),
                        "thumbnail_url": meta.get("thumbnail_url", ""),
                        "duration_seconds": cached.get("duration_seconds"),
                        "doc_id": doc_id,
                        "summary": summary,
                        "chapters": build_chapters(cached["segments"]),
                    }
                    _set_job(
                        job_id, "done", "Summary loaded from cache", 100,
                        doc_id, result["title"], result=result,
                    )
                    return

            # Segments: reuse the cached transcript when present (a
            # re-run for another detail level), otherwise fetch.
            if cached is not None:
                segments = cached["segments"]
                title = cached.get("title") or f"YouTube video {video_id}"
                channel = cached.get("channel", "")
                thumbnail_url = cached.get("thumbnail_url", "")
                duration = cached.get("duration_seconds")
                source = "transcript_cache"
                filename = title
            else:
                _set_job(
                    job_id, "processing", "Fetching transcript", 15, doc_id, filename
                )
                transcript = await asyncio.to_thread(fetch_transcript, url)
                segments = transcript.segments
                title = transcript.title
                channel = transcript.channel
                thumbnail_url = transcript.thumbnail_url
                duration = transcript.duration_seconds
                source = transcript.source
                filename = title

            # Length cap — checked before any LLM work, so a too-long
            # video burns no summary credits.
            # NOTE: for Supadata AI mode the transcript itself may already
            # have cost credits before the length is known; the cap still
            # stops all further work.
            if duration is not None and duration > settings.YOUTUBE_MAX_MINUTES * 60:
                raise VideoTooLongError(
                    f"This video is {int(duration // 60)} minutes long. "
                    f"Videos over {settings.YOUTUBE_MAX_MINUTES} minutes are "
                    "not supported yet."
                )

            # Chunk in memory (no embedding, no ChromaDB) and cache the
            # transcript for the fast path and first-chat indexing.
            chunks = await asyncio.to_thread(
                build_text_chunks, video_id, title, segments
            )
            total_pages = max(
                (c.get("page_number", 1) for c in chunks), default=0
            )
            save_transcript_cache(
                doc_id, video_id, title, channel, thumbnail_url, duration,
                segments, len(chunks), total_pages,
            )
            logger.info(
                f"YouTube {video_id}: {len(chunks)} text chunks "
                f"(source={source}, no indexing yet)"
            )

            _set_job(
                job_id, "processing", "Summarizing video", 70, doc_id, filename
            )
            summary = await generate_summary_from_chunks(
                chunks, doc_id, title, detail=detail
            )

            chapters = build_chapters(segments)
            result = {
                "video_id": video_id,
                "url": url,
                "title": title,
                "channel": channel,
                "thumbnail_url": thumbnail_url,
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
