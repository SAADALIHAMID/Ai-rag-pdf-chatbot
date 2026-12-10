"""Tests for the chat scrape tool (PR #26).

"scrap tkxel.com" in Chats must scrape the site into a document.
Before this PR the chat had no scrape tool at all: the message
routed to qa (the tkxel doc existed) or general chat and spun
"Agent is working" forever. The LLM, retriever and scraper
service are all mocked — no real network, no real Groq calls.
Run:  .venv/bin/python -m pytest tests/test_chat_scrape.py -v
"""
import json
from types import SimpleNamespace

import pytest

from app.agents import router as router_mod
from app.llm import llm_client
from app.scraper_client import ScraperServiceError

CHUNK = {
    "chunk_id": "c1",
    "doc_id": "d1",
    "filename": "tkxel.txt",
    "page_number": 1,
    "text": "Tkxel is an AI-native technology partner.",
    "score": 0.9,
    "rerank_score": 0.9,
}


def _fake_llm_qa(messages, max_tokens=1024, temperature=0.1):
    """The fake classifier answers qa for everything — so a scrape
    intent proves the deterministic pre-check, not the LLM."""
    system = "".join(
        m.get("content", "") for m in messages if m.get("role") == "system"
    )
    if "route a user's message" in system:
        return json.dumps({"intent": "qa"})
    return "Tkxel is an AI-native technology partner."


@pytest.fixture(autouse=True)
def _fake_llm(monkeypatch):
    monkeypatch.setattr(llm_client, "complete", _fake_llm_qa)


def _fake_validate(url):
    url = (url or "").strip()
    if url.startswith("http://") or url.startswith("https://"):
        return url
    return "https://" + url


def _mock_scrape_deps(monkeypatch, docs=None, scrape=None, ingest=None):
    """Mock everything the scrape node touches. ``docs`` is the
    get_all_documents() return; ``scrape`` an async fake for
    scrape_website; ``ingest`` a fake for execute_ingestion_pipeline."""
    import app.scraper_client as scraper_client_mod

    # validate_url is looked up in BOTH namespaces: the node calls
    # router_mod.validate_url, find_website_doc calls its own
    # module's validate_url.
    monkeypatch.setattr(router_mod, "validate_url", _fake_validate)
    monkeypatch.setattr(scraper_client_mod, "validate_url", _fake_validate)
    monkeypatch.setattr(
        router_mod.vector_store, "get_all_documents", lambda: list(docs or [])
    )
    monkeypatch.setattr(
        router_mod.vector_store, "check_hash_exists", lambda file_hash: None
    )
    monkeypatch.setattr(
        router_mod.vector_store, "get_all_chunks_for_doc", lambda doc_id: [CHUNK]
    )
    if scrape is not None:
        monkeypatch.setattr(router_mod, "scrape_website", scrape)
    if ingest is not None:
        monkeypatch.setattr(router_mod, "execute_ingestion_pipeline", ingest)


# --- URL extraction -------------------------------------------------------


def test_extract_scrape_url_bare_domain():
    assert router_mod.extract_scrape_url("scrap tkxel.com") == "tkxel.com"
    assert router_mod.extract_scrape_url("scrape example.com:8080") == "example.com:8080"


def test_extract_scrape_url_full_url_and_path():
    assert (
        router_mod.extract_scrape_url("scrape https://example.com/page?q=1")
        == "https://example.com/page?q=1"
    )
    assert (
        router_mod.extract_scrape_url("scrape www.example.com/about.")
        == "www.example.com/about"
    )


def test_extract_scrape_url_none_and_email():
    assert router_mod.extract_scrape_url("scrape this website") is None
    assert router_mod.extract_scrape_url("no url here at all") is None
    # An email address is not a website to scrape.
    assert router_mod.extract_scrape_url("email me at saad@example.com") is None


# --- Command detection ----------------------------------------------------


def test_is_scrape_command():
    assert router_mod._is_scrape_command("scrap tkxel.com")
    assert router_mod._is_scrape_command("scrape https://example.com")
    assert router_mod._is_scrape_command("scrape this website")
    assert router_mod._is_scrape_command("is website ko scrape karo")
    assert router_mod._is_scrape_command("please scrape tkxel.com for me")
    assert router_mod._is_scrape_command("scrape tkxel.com and example.com")


def test_is_scrape_command_not_a_question():
    # A question ABOUT scraping, or about a scraped site, is not a
    # scrape command — it must still route to general chat / qa.
    assert not router_mod._is_scrape_command("what is web scraping?")
    assert not router_mod._is_scrape_command("what does tkxel.com do?")
    assert not router_mod._is_scrape_command("tell me about tkxel")
    assert not router_mod._is_scrape_command("hello")


# --- Classification -------------------------------------------------------


def test_classify_scrape_command_beats_llm():
    # The fake LLM says qa for everything — the deterministic
    # pre-check must still win.
    assert router_mod._classify("scrap tkxel.com", False)["intent"] == "scrape"
    assert router_mod._classify("scrape this website", False)["intent"] == "scrape"


def test_classify_scrape_command_with_doc_attached():
    # The old doc-attached override forced qa; a scrape command
    # must reach the scraper even with a document open.
    assert (
        router_mod._classify("scrap tkxel.com", True, doc_ids=["d1"])["intent"]
        == "scrape"
    )


def test_classify_scrape_question_stays_qa():
    assert (
        router_mod._classify("What does tkxel.com do?", True)["intent"] == "qa"
    )


# --- Scrape node ----------------------------------------------------------


def test_scrape_node_missing_url_asks(monkeypatch):
    _mock_scrape_deps(monkeypatch)
    result = router_mod.scrape_node({"question": "scrape this website", "doc_ids": []})
    assert "Which website" in result["draft"]
    assert "tkxel.com" in result["draft"]


def test_scrape_node_already_scraped_no_rescrape(monkeypatch):
    async def _boom(url):
        raise AssertionError("scrape_website must not run for an already-scraped URL")

    docs = [
        {
            "doc_id": "doc_tkxel",
            "filename": "tkxel.txt",
            "source_type": "website",
            "source_url": "https://tkxel.com",
        }
    ]
    _mock_scrape_deps(monkeypatch, docs=docs, scrape=_boom)
    result = router_mod.scrape_node({"question": "scrap tkxel.com", "doc_ids": []})
    assert "already scraped" in result["draft"]
    assert "tkxel.txt" in result["draft"]
    assert result["chunks"] == [CHUNK]


def test_scrape_node_invalid_url(monkeypatch):
    def _bad_validate(url):
        from app.scraper_client import WebsiteScrapeError

        raise WebsiteScrapeError("That URL has no hostname.")

    _mock_scrape_deps(monkeypatch)
    monkeypatch.setattr(router_mod, "validate_url", _bad_validate)
    result = router_mod.scrape_node({"question": "scrape example.com", "doc_ids": []})
    assert "no hostname" in result["draft"]


def test_scrape_node_success_indexes_document(monkeypatch):
    async def _fake_scrape(url):
        assert url == "https://example.com"
        return (
            SimpleNamespace(name="Example Site"),
            "Example Site is a demo website.",
        )

    def _fake_ingest(**kwargs):
        assert kwargs["extra_meta"] == {
            "source_type": "website",
            "source_url": "https://example.com",
        }
        assert kwargs["filename"] == "Example_Site.txt"
        return {"status": "completed", "total_chunks": 2}

    _mock_scrape_deps(monkeypatch, scrape=_fake_scrape, ingest=_fake_ingest)
    result = router_mod.scrape_node({"question": "scrap example.com", "doc_ids": []})
    assert "Done" in result["draft"]
    assert "Example_Site.txt" in result["draft"]
    assert "Ask me anything about it" in result["draft"]
    assert result["chunks"] == [CHUNK]


def test_scrape_node_service_error(monkeypatch):
    async def _failing_scrape(url):
        raise ScraperServiceError("The scraper could not read that website.")

    _mock_scrape_deps(monkeypatch, scrape=_failing_scrape)
    result = router_mod.scrape_node({"question": "scrap example.com", "doc_ids": []})
    assert "could not read that website" in result["draft"]


def test_scrape_node_attached_website_doc_is_the_target(monkeypatch):
    """'scrape this website' with a scraped site open re-uses that
    site's URL — and the URL dedupe answers instantly."""
    docs = [
        {
            "doc_id": "doc_tkxel",
            "filename": "tkxel.txt",
            "source_type": "website",
            "source_url": "https://tkxel.com",
        }
    ]
    _mock_scrape_deps(monkeypatch, docs=docs)
    result = router_mod.scrape_node(
        {"question": "scrape this website", "doc_ids": ["doc_tkxel"]}
    )
    assert "already scraped" in result["draft"]


# --- End to end through run_agent -----------------------------------------


def test_scrape_path_end_to_end(monkeypatch):
    async def _fake_scrape(url):
        return (SimpleNamespace(name="Example Site"), "Example Site is a demo.")

    def _fake_ingest(**kwargs):
        return {"status": "completed", "total_chunks": 1}

    _mock_scrape_deps(monkeypatch, scrape=_fake_scrape, ingest=_fake_ingest)
    result = router_mod.run_agent("scrap example.com")
    assert result["intent"] == "scrape"
    assert "Done" in result["answer"]
    assert "Example_Site.txt" in result["answer"]
    assert result["cached"] is False
    assert any(s["node"] == "scraper_agent" for s in result["steps"])
