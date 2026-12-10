"""Tests for the answer cache + URL dedupe (PR #26).

- Same question on the same documents: second answer comes from
  the cache with zero LLM calls.
- A cached answer is dropped when a document it was answered from
  is deleted or re-indexed; an unrelated document does not
  invalidate it.
- A website scraped once is never re-scraped: single-URL, batch
  rows and the chat scrape command all return the existing doc
  instantly.
Run:  .venv/bin/python -m pytest tests/test_answer_cache.py -v
"""
import asyncio
import socket

import pytest
from fastapi.testclient import TestClient

import app.answer_cache as cache_mod
import app.scraper_batch as batch_module
import app.scraper_client as scraper_client_mod
from app import store
from app.answer_cache import (
    answer_cache_key,
    clear_answer_cache,
    get_cached_answer,
    normalize_question,
    store_answer,
)
from app.config import settings
from app.main import app
import app.main as main_module

client = TestClient(app)

QA_RESULT = {
    "answer": "Tkxel is an AI-native technology partner.",
    "intent": "qa",
    "steps": [{"node": "router", "message": "Router chose document Q&A."}],
    "sources": [
        {"doc_id": "d1", "filename": "tkxel.txt", "text": "Tkxel is AI-native."}
    ],
    "verification": {"checked": 1, "supported": 1, "removed": 0},
}


def _public_addrinfo(*args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


@pytest.fixture(autouse=True)
def _clean_cache(monkeypatch):
    clear_answer_cache()
    # Fingerprint lookups read the live index; tests control it.
    monkeypatch.setattr(cache_mod, "_current_doc_hashes", lambda: {"d1": "hash1"})
    yield
    clear_answer_cache()


# --- Keys -----------------------------------------------------------------


def test_normalize_question_and_key():
    assert normalize_question("  What  IS  X? ") == "what is x?"
    assert answer_cache_key("What is X?", ["d1"]) == answer_cache_key(
        "  what is x? ", ["d1"]
    )
    assert answer_cache_key("What is X?", ["d1"]) != answer_cache_key(
        "What is X?", ["d2"]
    )
    assert answer_cache_key("What is X?", ["d1"]) != answer_cache_key(
        "What is X?", []
    )
    # Doc order does not matter.
    assert answer_cache_key("What is X?", ["d1", "d2"]) == answer_cache_key(
        "What is X?", ["d2", "d1"]
    )


# --- Store / hit / invalidation -------------------------------------------


def test_store_and_get_hit_marks_cached():
    store_answer("What is Tkxel?", ["d1"], QA_RESULT)
    got = get_cached_answer("  WHAT is tkxel? ", ["d1"])
    assert got is not None
    assert got["cached"] is True
    assert got["answer"] == QA_RESULT["answer"]
    assert got["intent"] == "qa"
    assert got["sources"] == QA_RESULT["sources"]
    assert got["steps"][-1]["node"] == "cache"
    assert "no LLM call" in got["steps"][-1]["message"]


def test_cache_miss_on_different_scope():
    store_answer("What is Tkxel?", ["d1"], QA_RESULT)
    assert get_cached_answer("What is Tkxel?", ["d2"]) is None
    assert get_cached_answer("What is Tkxel?", []) is None
    assert get_cached_answer("What is something else?", ["d1"]) is None


def test_invalidation_when_source_doc_deleted(monkeypatch):
    store_answer("What is Tkxel?", ["d1"], QA_RESULT)
    assert get_cached_answer("What is Tkxel?", ["d1"]) is not None
    monkeypatch.setattr(cache_mod, "_current_doc_hashes", lambda: {})
    assert get_cached_answer("What is Tkxel?", ["d1"]) is None


def test_invalidation_when_source_doc_reindexed(monkeypatch):
    store_answer("What is Tkxel?", ["d1"], QA_RESULT)
    monkeypatch.setattr(
        cache_mod, "_current_doc_hashes", lambda: {"d1": "different-hash"}
    )
    assert get_cached_answer("What is Tkxel?", ["d1"]) is None


def test_unrelated_doc_added_does_not_invalidate(monkeypatch):
    store_answer("What is Tkxel?", ["d1"], QA_RESULT)
    monkeypatch.setattr(
        cache_mod, "_current_doc_hashes", lambda: {"d1": "hash1", "d2": "hash2"}
    )
    assert get_cached_answer("What is Tkxel?", ["d1"]) is not None


def test_research_and_scrape_answers_are_not_cached():
    store_answer(
        "Research Tkxel", ["d1"], dict(QA_RESULT, intent="research")
    )
    assert get_cached_answer("Research Tkxel", ["d1"]) is None
    store_answer("scrap tkxel.com", [], dict(QA_RESULT, intent="scrape"))
    assert get_cached_answer("scrap tkxel.com", []) is None


def test_memory_cache_evicts_oldest(monkeypatch):
    monkeypatch.setattr(cache_mod, "_MEMORY_CACHE_MAX", 2)
    for i in range(3):
        store_answer(
            f"Question {i}?",
            [],
            dict(QA_RESULT, answer=f"Answer {i}", sources=[]),
        )
    assert get_cached_answer("Question 0?", []) is None  # evicted
    assert get_cached_answer("Question 1?", []) is not None
    assert get_cached_answer("Question 2?", []) is not None


def test_answer_cache_sqlite_roundtrip(monkeypatch, tmp_path):
    """The Postgres path, exercised against SQLite (same SQLAlchemy
    code path as production Postgres)."""
    monkeypatch.setattr(
        settings, "DATABASE_URL", f"sqlite:///{tmp_path}/answers.db"
    )
    store_answer("What is Tkxel?", ["d1"], QA_RESULT)
    got = get_cached_answer("What is Tkxel?", ["d1"])
    assert got is not None and got["cached"] is True
    assert store.get_answer_cache(answer_cache_key("What is Tkxel?", ["d1"]))
    assert store.delete_answer_cache(answer_cache_key("What is Tkxel?", ["d1"]))
    assert get_cached_answer("What is Tkxel?", ["d1"]) is None


# --- URL dedupe: find_website_doc ------------------------------------------


def test_find_website_doc_hit_and_miss(monkeypatch):
    def _fake_validate(url):
        url = (url or "").strip()
        return url if url.startswith("http") else "https://" + url

    monkeypatch.setattr(scraper_client_mod, "validate_url", _fake_validate)
    docs = [
        {
            "doc_id": "doc_tkxel",
            "filename": "tkxel.txt",
            "source_type": "website",
            "source_url": "https://tkxel.com",
        },
        {"doc_id": "doc_pdf", "filename": "cv.pdf", "source_type": "upload"},
    ]
    monkeypatch.setattr(
        "app.vectorstore.vector_store.get_all_documents", lambda: docs
    )
    hit = scraper_client_mod.find_website_doc("tkxel.com")
    assert hit is not None and hit["doc_id"] == "doc_tkxel"
    assert scraper_client_mod.find_website_doc("example.com") is None
    # An upload is not a website doc, even with a matching filename.
    assert scraper_client_mod.find_website_doc("cv.pdf") is None


# --- URL dedupe: single-URL from-url ---------------------------------------


def test_from_url_returns_existing_doc_without_scraping(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    monkeypatch.setattr(
        main_module, "validate_url", lambda u: "https://tkxel.com"
    )
    monkeypatch.setattr(
        main_module,
        "find_website_doc",
        lambda url: {
            "doc_id": "doc_tkxel",
            "filename": "tkxel.txt",
            "source_type": "website",
            "source_url": "https://tkxel.com",
            "chunk_count": 6,
        },
    )
    monkeypatch.setattr(
        main_module.hybrid_retriever, "update_bm25_index", lambda *a, **k: None
    )

    async def _boom(url):
        raise AssertionError("scrape_website must not run for a cached URL")

    monkeypatch.setattr(main_module, "scrape_website", _boom)
    res = client.post("/api/documents/from-url", json={"url": "tkxel.com"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["cached"] is True
    assert body["doc_id"] == "doc_tkxel"
    assert body["filename"] == "tkxel.txt"
    assert body["status"] == "completed"


# --- URL dedupe: batch ------------------------------------------------------


def _fake_batch_validate(url):
    return url


def test_batch_url_dedupe_cached_row_never_reaches_service(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_batch_validate)

    def _fake_find(url):
        if url == "https://example.com/":
            return {
                "doc_id": "doc_example",
                "filename": "Example_Domain.txt",
                "source_type": "website",
                "source_url": "https://example.com/",
            }
        return None

    monkeypatch.setattr(batch_module, "find_website_doc", _fake_find)
    # Queue path (no running loop needed): the batch waits behind a
    # fake running batch instead of starting a background task.
    batch_module._active_batches.add("run_busy")
    try:
        started = batch_module.start_scraper_batch(
            ["https://example.com/", "https://fresh.example/"], 2
        )
        assert started["status"] == "queued"
        assert started["total"] == 2
        entry = batch_module._batch_queue[-1]
        # Only the fresh URL is handed to the service.
        assert entry["urls"] == ["https://fresh.example/"]
        assert len(entry["pre_cached"]) == 1
        state = batch_module.get_batch_state(started["batch_id"])
        assert state["succeeded"] == 1
        assert state["failed"] == 0
        rows = {r["url"]: r for r in state["results"]}
        cached = rows["https://example.com/"]
        assert cached["success"] is True
        assert cached["cached"] is True
        assert cached["doc_id"] == "doc_example"
        assert cached["indexed"] is True
    finally:
        batch_module._batch_queue.clear()
        batch_module._active_batches.discard("run_busy")


def test_batch_all_cached_finishes_without_service(monkeypatch):
    async def _boom(urls, workers):
        raise AssertionError("the service must not start when all URLs are cached")

    monkeypatch.setattr(batch_module, "start_batch_on_service", _boom)
    run = store.create_run("scraper", "all cached", status="queued")
    batch_id = run["id"]
    cached_row = batch_module._cached_row(
        {
            "doc_id": "doc_example",
            "filename": "Example_Domain.txt",
            "source_type": "website",
            "source_url": "https://example.com/",
        },
        "https://example.com/",
    )
    asyncio.run(
        batch_module.run_scraper_batch(batch_id, [], [], 2, [cached_row])
    )
    state = batch_module.get_batch_state(batch_id)
    assert state["status"] == "done"
    assert state["succeeded"] == 1
    assert state["failed"] == 0
    assert state["results"][0]["cached"] is True
    assert state["results"][0]["doc_id"] == "doc_example"
