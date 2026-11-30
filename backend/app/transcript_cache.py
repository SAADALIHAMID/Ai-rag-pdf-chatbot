"""
Transcript cache for summarized YouTube videos (lazy indexing).

A summarized video's transcript segments are cached as JSON next to
the summary cache (settings.SUMMARY_CACHE_DIR). The summary job no
longer embeds the transcript into ChromaDB — the summary is built
from text chunks only — so a video costs no ONNX memory until the
user actually chats about it. On first chat, the cached segments are
indexed once (see youtube.ensure_indexed_for_chat).

Same free-tier behaviour as the summary cache: the files live on
Render's ephemeral disk, so a redeploy wipes them exactly like it
wipes cached summaries. If the cache is gone, chat falls back to
"not found" as it does for any missing document — never silently
re-fetch YouTube and never burn Supadata credits.
"""
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings

logger = logging.getLogger(__name__)

_SUFFIX = "_transcript.json"


def _transcript_cache_path(doc_id: str) -> Path:
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}{_SUFFIX}"


def save_transcript_cache(
    doc_id: str,
    video_id: str,
    title: str,
    channel: str,
    thumbnail_url: str,
    duration_seconds: Optional[float],
    segments: List[Dict[str, Any]],
    chunk_count: int,
    total_pages: int = 1,
) -> None:
    """Atomically write the transcript cache for a summarized video."""
    path = _transcript_cache_path(doc_id)
    payload = {
        "doc_id": doc_id,
        "video_id": video_id,
        "title": title,
        "channel": channel,
        "thumbnail_url": thumbnail_url,
        "duration_seconds": duration_seconds,
        "chunk_count": chunk_count,
        "total_pages": total_pages,
        "segments": segments,
    }
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    tmp_path.replace(path)


def load_transcript_cache(doc_id: str) -> Optional[Dict[str, Any]]:
    """Return the cached transcript for a video, or None if absent/broken."""
    path = _transcript_cache_path(doc_id)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read transcript cache {path}: {e}")
        return None
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        logger.warning(f"Transcript cache {path} has an unexpected shape")
        return None
    return data


def delete_transcript_cache(doc_id: str) -> None:
    """Remove the transcript cache for a video (called on document delete)."""
    path = _transcript_cache_path(doc_id)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(f"Could not delete transcript cache {path}")


def list_cached_transcript_doc_ids() -> List[str]:
    """doc_ids of all videos with a transcript cache on disk."""
    return [
        p.name[: -len(_SUFFIX)]
        for p in settings.SUMMARY_CACHE_DIR.glob(f"*{_SUFFIX}")
    ]
