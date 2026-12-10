"""Answer cache — save Groq tokens on repeat questions (PR #26).

The main agent answers the same question on the same documents
again and again (Saad re-asks while demoing, or two chats ask
the same thing). Every re-ask used to cost a full LLM call —
router classification + specialist + fact-checker + synthesizer.
This cache answers a repeat from storage with ZERO LLM calls.

Key: sha256(normalized question + sorted doc_ids attached to the
message). Normalization is case/whitespace-insensitive, so
" What  is X? " and "what is x?" hit the same entry.

Scope + invalidation: the key alone is not enough — a cached
answer was answered FROM particular documents, and those can
change. Each entry stores the fingerprint of the documents its
sources came from ({doc_id: file_hash}). On lookup the
fingerprint is re-checked against the live index: if any source
document was deleted or re-indexed with different content, the
entry is stale and dropped. An unrelated document being added
does NOT invalidate an entry — it was never in scope.

Storage: Postgres when DATABASE_URL is set (same pattern as the
CV cache — app/store.py), otherwise an in-memory LRU dict with a
size cap. Research answers are never cached (fresh web facts),
and scrape answers are never cached either (the URL dedupe in
scraper_client already returns the existing document instantly,
and a cached "Done — scraped" answer would be wrong after the
document was deleted).
"""
import hashlib
import logging
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from app import store

logger = logging.getLogger(__name__)

# Intents whose answers are safe to replay: doc-grounded or
# general knowledge. Research is fresh web facts by definition.
CACHEABLE_INTENTS = ("qa", "summary", "compare", "general_chat")

# In-memory fallback cap (DB mode is unbounded — Postgres holds it).
_MEMORY_CACHE_MAX = 200
_memory_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_lock = threading.Lock()


def normalize_question(question: str) -> str:
    """Case/whitespace-insensitive form, so the same question
    asked twice — with different casing or spacing — hits."""
    text = (question or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def answer_cache_key(question: str, doc_ids: Optional[List[str]] = None) -> str:
    """Cache key: hash(normalized question + sorted doc_ids in
    scope). The doc_ids are the ones attached to the message —
    the same question on a different document is a different
    answer, so it must be a different entry."""
    scope = ",".join(sorted(doc_ids or []))
    raw = f"{normalize_question(question)}|{scope}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _current_doc_hashes() -> Dict[str, str]:
    """Live {doc_id: file_hash} for every indexed document."""
    try:
        from app.vectorstore import vector_store

        docs = vector_store.get_all_documents()
    except Exception:
        return {}
    return {d.get("doc_id"): d.get("file_hash", "") for d in docs or [] if d.get("doc_id")}


def _source_doc_ids(result: Dict[str, Any]) -> List[str]:
    """Doc ids the answer actually drew on (chunk sources only —
    web sources have no doc_id)."""
    ids = set()
    for src in result.get("sources") or []:
        if isinstance(src, dict) and src.get("doc_id"):
            ids.add(src["doc_id"])
    return sorted(ids)


def _read_entry(cache_key: str) -> Optional[Dict[str, Any]]:
    if store.db_enabled():
        try:
            return store.get_answer_cache(cache_key)
        except Exception:
            logger.debug("Answer cache DB read failed", exc_info=True)
            return None
    with _lock:
        entry = _memory_cache.get(cache_key)
        if entry is not None:
            _memory_cache.move_to_end(cache_key)
        return dict(entry) if entry is not None else None


def _write_entry(cache_key: str, payload: Dict[str, Any]) -> None:
    if store.db_enabled():
        try:
            store.upsert_answer_cache(cache_key, payload)
            return
        except Exception:
            logger.debug("Answer cache DB write failed", exc_info=True)
    with _lock:
        _memory_cache[cache_key] = payload
        _memory_cache.move_to_end(cache_key)
        while len(_memory_cache) > _MEMORY_CACHE_MAX:
            _memory_cache.popitem(last=False)


def _delete_entry(cache_key: str) -> None:
    if store.db_enabled():
        try:
            store.delete_answer_cache(cache_key)
        except Exception:
            logger.debug("Answer cache DB delete failed", exc_info=True)
    with _lock:
        _memory_cache.pop(cache_key, None)


def get_cached_answer(
    question: str, doc_ids: Optional[List[str]] = None
) -> Optional[Dict[str, Any]]:
    """Return the cached run_agent result for this question +
    scope, or None. A hit replays the stored answer, steps,
    sources and verification with ``cached: True`` and no LLM
    call. An entry whose source documents changed (deleted or
    re-indexed) is dropped and counts as a miss."""
    cache_key = answer_cache_key(question, doc_ids)
    entry = _read_entry(cache_key)
    if entry is None:
        return None
    fingerprint = entry.get("fingerprint") or {}
    if fingerprint:
        current = _current_doc_hashes()
        for doc_id, file_hash in fingerprint.items():
            if current.get(doc_id) != file_hash:
                logger.info(
                    "Answer cache entry %s stale: %s changed — dropping",
                    cache_key[:8],
                    doc_id,
                )
                _delete_entry(cache_key)
                return None
    result = dict(entry.get("result") or {})
    if not result.get("answer"):
        _delete_entry(cache_key)
        return None
    result["cached"] = True
    steps = list(result.get("steps") or [])
    steps.append(
        {
            "node": "cache",
            "message": "Served from the answer cache — no LLM call.",
        }
    )
    result["steps"] = steps
    return result


def store_answer(
    question: str,
    doc_ids: Optional[List[str]],
    result: Dict[str, Any],
) -> None:
    """Cache a fresh agent result. Only cacheable intents are
    stored; anything else is ignored silently."""
    if (result or {}).get("intent") not in CACHEABLE_INTENTS:
        return
    if not (result or {}).get("answer"):
        return
    source_ids = _source_doc_ids(result)
    current = _current_doc_hashes()
    fingerprint = {doc_id: current.get(doc_id, "") for doc_id in source_ids}
    payload = {
        "result": {
            "answer": result.get("answer", ""),
            "intent": result.get("intent", ""),
            "steps": result.get("steps") or [],
            "sources": result.get("sources") or [],
            "verification": result.get("verification") or {},
        },
        "fingerprint": fingerprint,
    }
    _write_entry(answer_cache_key(question, doc_ids), payload)


def clear_answer_cache() -> None:
    """Drop every cached answer (tests)."""
    try:
        store.clear_answer_cache()
    except Exception:
        logger.debug("Answer cache clear failed", exc_info=True)
    with _lock:
        _memory_cache.clear()
