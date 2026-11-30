"""
Document summarizer (Phase 1 — Agentic Roadmap).

Map-reduce summarization over the chunks already stored in ChromaDB:
  1. Load the document's stored chunks (no re-parsing, no re-chunking).
  2. MAP: pack chunk text into groups and ask Groq for a 2-3 sentence
     summary of each group. Groups run with limited concurrency.
  3. REDUCE: combine the group summaries into one structured JSON
     summary: TL;DR, key points, numbers/dates, action items.
  4. Cache the result as a JSON file so a summary is generated once
     per document + detail level, never on every request.

Grounding: every prompt instructs the model to use ONLY the supplied
text and to quote numbers, dates and names exactly as written.
"""
import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.llm import llm_client
from app.vectorstore import vector_store

logger = logging.getLogger(__name__)

MAP_SYSTEM_PROMPT = (
    "You are a precise document summarizer. Summarize ONLY the text you are "
    "given. Do not use any outside knowledge. Quote numbers, dates and names "
    "exactly as written in the text. Do not invent anything."
)

MAP_USER_TEMPLATE = (
    "Summarize the following excerpt from the document in 2-3 concise sentences. "
    "Keep only the important facts.\n\n--- EXCERPT ---\n{text}\n--- END ---"
)

REDUCE_SYSTEM_PROMPT_SHORT = (
    "You are a precise document summarizer. Combine the section summaries below "
    "into one short summary. Use ONLY the given summaries. Quote numbers and "
    "dates exactly as written. Reply with JSON only, no markdown fences, no "
    "extra text. The JSON object must have exactly these keys: "
    '"tldr" (string, 3-5 lines), "key_points" (array of exactly 5 short strings).'
)

REDUCE_SYSTEM_PROMPT_DETAILED = (
    "You are a precise document summarizer. Combine the section summaries below "
    "into one structured summary. Use ONLY the given summaries. Quote numbers "
    "and dates exactly as written. Reply with JSON only, no markdown fences, "
    "no extra text. The JSON object must have exactly these keys: "
    '"tldr" (string, 3-5 lines), "key_points" (array of exactly 5 short strings), '
    '"numbers_dates" (array of short strings, every important number, date, '
    "amount or deadline mentioned), "
    '"action_items" (array of short strings, concrete tasks, deadlines or '
    "next steps mentioned; empty array if there are none)."
)


class DocumentNotFoundError(ValueError):
    """Raised when a doc_id has no chunks stored in ChromaDB."""


class SummaryNotGeneratedError(ValueError):
    """Raised by get_cached_summary when no cached summary exists yet."""


# One lock per document so two simultaneous requests for the same doc
# generate the summary once instead of racing two LLM runs.
_doc_locks: Dict[str, asyncio.Lock] = {}


def _get_lock(doc_id: str) -> asyncio.Lock:
    lock = _doc_locks.get(doc_id)
    if lock is None:
        lock = asyncio.Lock()
        _doc_locks[doc_id] = lock
    return lock


def _cache_path(doc_id: str, detail: str) -> Path:
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    safe_detail = "detailed" if detail == "detailed" else "short"
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}_{safe_detail}.json"


def get_cached_summary(doc_id: str, detail: str = "short") -> Dict[str, Any]:
    """Return a previously generated summary, or raise SummaryNotGeneratedError."""
    path = _cache_path(doc_id, detail)
    if not path.exists():
        raise SummaryNotGeneratedError(
            f"No {detail} summary generated yet for document {doc_id}. "
            "POST to this endpoint first to generate it."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["cached"] = True
    return data


def delete_cached_summaries(doc_id: str) -> None:
    """Remove every cached summary for a document (called on document delete)."""
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    for path in settings.SUMMARY_CACHE_DIR.glob(f"{safe_doc}_*.json"):
        try:
            path.unlink()
        except OSError:
            logger.warning(f"Could not delete cached summary {path}")


def _load_chunks(doc_id: str) -> List[Dict[str, Any]]:
    chunks = vector_store.get_all_chunks_for_doc(doc_id)
    if not chunks:
        raise DocumentNotFoundError(
            f"Document {doc_id} not found or has no indexed chunks."
        )
    # Stored order is insertion order; sort by page then sequence so the
    # summary follows the document instead of the index.
    chunks.sort(key=lambda c: (c.get("page_number", 1), c.get("chunk_id", "")))
    return chunks


def _sample_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evenly sample chunks when a document is too large to map in full.

    Max mappable chunks = MAX_MAP_GROUPS * 5 (12 groups x ~5 chunks).
    Sampling evenly keeps whole-document coverage instead of only the
    beginning. Returns the (possibly sampled) list actually used.
    """
    max_chunks = settings.SUMMARY_MAX_MAP_GROUPS * 5
    if len(chunks) <= max_chunks:
        return chunks
    step = len(chunks) / max_chunks
    sampled = [chunks[int(i * step)] for i in range(max_chunks)]
    logger.info(
        f"Summary sampling: {len(chunks)} chunks -> {len(sampled)} evenly sampled"
    )
    return sampled


def _group_texts(chunks: List[Dict[str, Any]]) -> List[str]:
    """Pack chunk texts into groups of at most SUMMARY_MAP_GROUP_CHARS chars."""
    groups: List[str] = []
    current: List[str] = []
    current_len = 0
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        if current and current_len + len(text) > settings.SUMMARY_MAP_GROUP_CHARS:
            groups.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(text)
        current_len += len(text)
    if current:
        groups.append("\n\n".join(current))
    return groups[: settings.SUMMARY_MAX_MAP_GROUPS]


def _parse_summary_json(raw: str, detail: str) -> Dict[str, Any]:
    """Parse the reduce-step JSON, tolerating markdown fences and extra text.

    Falls back to treating the raw text as the TL;DR so a malformed model
    reply still yields a usable summary instead of an error.
    """
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    parsed: Dict[str, Any] = {}
    parsed_ok = False
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            parsed_ok = isinstance(parsed, dict)
        except json.JSONDecodeError:
            parsed_ok = False
    if not parsed_ok:
        # Not JSON at all: use the raw prose as the TL;DR so a malformed
        # model reply still yields a usable summary instead of an error.
        return {
            "tldr": text[:1500] if text else "",
            "key_points": [],
            "numbers_dates": [],
            "action_items": [],
        }
    result = {
        "tldr": str(parsed.get("tldr", "") or "").strip(),
        "key_points": [str(p).strip() for p in parsed.get("key_points", []) if str(p).strip()][:5],
        "numbers_dates": [str(p).strip() for p in parsed.get("numbers_dates", []) if str(p).strip()],
        "action_items": [str(p).strip() for p in parsed.get("action_items", []) if str(p).strip()],
    }
    if detail == "short":
        result["numbers_dates"] = []
        result["action_items"] = []
    return result


def _write_cache(doc_id: str, detail: str, payload: Dict[str, Any]) -> None:
    path = _cache_path(doc_id, detail)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


async def _map_reduce_summary(
    chunks: List[Dict[str, Any]], doc_id: str, filename: str, detail: str
) -> Dict[str, Any]:
    """Map-reduce chunk dicts into the structured summary payload.

    Shared by generate_summary (chunks loaded from ChromaDB) and
    generate_summary_from_chunks (caller-supplied chunks, e.g. a
    YouTube transcript — no ChromaDB read). Does not touch the cache.
    """
    used_chunks = _sample_chunks(chunks)
    groups = _group_texts(used_chunks)
    logger.info(
        f"Summarizing {doc_id} ({filename}): {len(chunks)} chunks, "
        f"{len(used_chunks)} used, {len(groups)} map groups, detail={detail}"
    )

    # MAP: summarize each group (max 3 concurrent Groq calls).
    # Budget 1024: gpt-oss spends ~500 tokens on reasoning before any
    # content token, so 512 starves the call (empty reply, finish=length).
    semaphore = asyncio.Semaphore(3)

    async def map_one(group_text: str) -> str:
        async with semaphore:
            return await asyncio.to_thread(
                llm_client.complete,
                messages=[
                    {"role": "system", "content": MAP_SYSTEM_PROMPT},
                    {"role": "user", "content": MAP_USER_TEMPLATE.format(text=group_text)},
                ],
                max_tokens=1024,
                temperature=0.1,
            )

    group_summaries = await asyncio.gather(*(map_one(g) for g in groups))
    combined = "\n\n".join(
        f"[Section {i + 1}]\n{s}" for i, s in enumerate(group_summaries)
    )

    # REDUCE: combine into the structured summary.
    # Budget 2048: the reduce input is larger and its JSON output is
    # longer, so it needs the same reasoning headroom as the map step.
    system_prompt = (
        REDUCE_SYSTEM_PROMPT_DETAILED
        if detail == "detailed"
        else REDUCE_SYSTEM_PROMPT_SHORT
    )
    reduce_raw = await asyncio.to_thread(
        llm_client.complete,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "Combine these section summaries into the summary "
                    f"for the document '{filename}':\n\n{combined}"
                ),
            },
        ],
        max_tokens=2048,
        temperature=0.1,
    )
    parsed = _parse_summary_json(reduce_raw, detail)
    if not parsed["tldr"]:
        # Never cache an empty summary: surface a 502 so the caller can
        # retry instead of serving a blank cached result.
        raise RuntimeError("Summary generation returned an empty summary.")

    return {
        "doc_id": doc_id,
        "filename": filename,
        "detail": detail,
        "tldr": parsed["tldr"],
        "key_points": parsed["key_points"],
        "numbers_dates": parsed["numbers_dates"],
        "action_items": parsed["action_items"],
        "chunk_count": len(chunks),
        "chunks_used": len(used_chunks),
        "model": settings.GROQ_MODEL,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cached": False,
    }


async def generate_summary(
    doc_id: str,
    detail: str = "short",
    force: bool = False,
) -> Dict[str, Any]:
    """Generate (or return the cached) structured summary for a document.

    detail: "short" -> TL;DR + 5 key points.
            "detailed" -> short + numbers/dates + action items.
    force: True ignores the cache and regenerates.
    """
    detail = "detailed" if detail == "detailed" else "short"

    if not force:
        try:
            return get_cached_summary(doc_id, detail)
        except SummaryNotGeneratedError:
            pass

    async with _get_lock(doc_id):
        # Re-check inside the lock: another request may have just finished.
        if not force:
            try:
                return get_cached_summary(doc_id, detail)
            except SummaryNotGeneratedError:
                pass

        chunks = _load_chunks(doc_id)
        filename = chunks[0].get("filename", "Unknown")
        payload = await _map_reduce_summary(chunks, doc_id, filename, detail)
        _write_cache(doc_id, detail, payload)
        return payload


async def generate_summary_from_chunks(
    chunks: List[Dict[str, Any]],
    doc_id: str,
    filename: str,
    detail: str = "short",
    force: bool = False,
) -> Dict[str, Any]:
    """Summarize caller-supplied chunk dicts without touching ChromaDB.

    Used by the YouTube job (lazy indexing): the transcript is chunked
    in memory and summarized directly, so no ONNX model is loaded and
    no vectors are written. Same cache files as generate_summary, so
    GET/POST summary for the same doc_id + detail returns the cached
    result afterwards. ``chunks`` must be chunk dicts with "text" (the
    same shape chunk_pages_data produces).
    """
    detail = "detailed" if detail == "detailed" else "short"
    if not chunks:
        raise DocumentNotFoundError(
            f"Document {doc_id} has no text chunks to summarize."
        )

    if not force:
        try:
            return get_cached_summary(doc_id, detail)
        except SummaryNotGeneratedError:
            pass

    async with _get_lock(doc_id):
        # Re-check inside the lock: another request may have just finished.
        if not force:
            try:
                return get_cached_summary(doc_id, detail)
            except SummaryNotGeneratedError:
                pass

        payload = await _map_reduce_summary(chunks, doc_id, filename, detail)
        _write_cache(doc_id, detail, payload)
        return payload
