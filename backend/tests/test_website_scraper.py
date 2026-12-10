"""Tests for the "Add from URL" feature: DocuMind calls Saad's
Node + Puppeteer scraper service (POST /test-url) and indexes the
extracted details as a document. No real network: the scraper
service is mocked, and DNS lookups are mocked where the test would
otherwise depend on them.

Run:  .venv/bin/python -m pytest tests/test_website_scraper.py -v
"""
import asyncio
import socket

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.config import settings
from app.main import app
from app.scraper_client import (
    ScraperNotConfiguredError,
    ScraperServiceError,
    WebsiteScrapeError,
    map_scraper_data,
    scrape_website,
    validate_url,
)

client = TestClient(app)

# A realistic payload from the Node scraper's extractPageData
# (POST /test-url -> { result: { success, data } }).
SAMPLE_NODE_DATA = {
    "title": "Testville Dental Clinic",
    "url": "https://testville.example/",
    "metaDescription": "Family dental care in Testville since 2010.",
    "websiteInfo": "About us: we are a family dental clinic in Testville.",
    "logoUrl": "https://testville.example/logo.png",
    "emails": ["hello@testville.example", "info@testville.example"],
    "primaryEmail": "hello@testville.example",
    "phones": ["+92 300 1234567"],
    "primaryPhone": "+92 300 1234567",
    "personNames": ["Dr. Test Person (Owner)"],
    "socialMedia": {"facebook": "https://facebook.com/testville"},
    "businessHours": "Mon-Fri 9am-5pm",
    "address": "1 Main Street, Testville",
}


def _public_addrinfo(*args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


def _private_addrinfo(*args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.10", 443))]


# --- validate_url -------------------------------------------------------

def test_validate_url_accepts_public_https(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    assert validate_url("https://example.com/about") == "https://example.com/about"


def test_validate_url_adds_https_when_missing(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    assert validate_url("example.com") == "https://example.com"


def test_validate_url_bare_domain_with_port(monkeypatch):
    # urlparse used to read "example.com" as the scheme here.
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    assert validate_url("example.com:8080") == "https://example.com:8080"


def test_validate_url_bare_domain_with_path_and_query(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    assert validate_url("tkxel.com/about?x=1") == "https://tkxel.com/about?x=1"


def test_validate_url_lowercases_bare_host(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    assert validate_url("TKXEL.COM") == "https://tkxel.com"


def test_validate_url_rejects_single_label_host(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    with pytest.raises(WebsiteScrapeError):
        validate_url("tkxel")


def test_validate_url_rejects_spaces_inside(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _public_addrinfo)
    with pytest.raises(WebsiteScrapeError):
        validate_url("tkxel .com")


def test_validate_url_rejects_non_http_scheme():
    with pytest.raises(WebsiteScrapeError):
        validate_url("ftp://example.com/file.txt")


def test_validate_url_rejects_localhost():
    with pytest.raises(WebsiteScrapeError):
        validate_url("http://localhost:3000/")


def test_validate_url_rejects_embedded_credentials():
    with pytest.raises(WebsiteScrapeError):
        validate_url("https://user:pass@example.com/")


def test_validate_url_rejects_empty():
    with pytest.raises(WebsiteScrapeError):
        validate_url("   ")


def test_validate_url_rejects_private_ip(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _private_addrinfo)
    with pytest.raises(WebsiteScrapeError):
        validate_url("https://example.com/")


def test_validate_url_rejects_unresolvable_host(monkeypatch):
    def _boom(*args, **kwargs):
        raise socket.gaierror("Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", _boom)
    with pytest.raises(WebsiteScrapeError):
        validate_url("https://does-not-exist.invalid/")


# --- map_scraper_data ---------------------------------------------------

def test_map_scraper_data_full_payload():
    details, text = map_scraper_data(SAMPLE_NODE_DATA, "https://testville.example/")
    assert details.name == "Testville Dental Clinic"
    assert details.description == "Family dental care in Testville since 2010."
    assert details.emails == ["hello@testville.example", "info@testville.example"]
    assert details.phones == ["+92 300 1234567"]
    assert "hello@testville.example" in text
    assert "Family dental care" in text
    assert "family dental clinic" in text  # about text becomes doc body


def test_map_scraper_data_missing_fields_falls_back_to_hostname():
    details, text = map_scraper_data({}, "https://testville.example/some-page")
    assert details.name == "testville.example"
    assert details.emails == []
    assert details.phones == []
    assert "Website: https://testville.example/some-page" in text


def test_map_scraper_data_error_payload():
    with pytest.raises(ScraperServiceError):
        map_scraper_data({"error": "Navigation timeout"}, "https://example.com/")


# --- scrape_website (service client) ------------------------------------

def test_scrape_website_not_configured(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "")
    with pytest.raises(ScraperNotConfiguredError):
        asyncio.run(scrape_website("https://example.com/"))


def test_scrape_website_success(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "http://scraper:3000")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"result": {"success": True, "data": dict(SAMPLE_NODE_DATA)}}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            assert url == "http://scraper:3000/test-url"
            assert json == {"url": "https://example.com/"}
            return FakeResponse()

    import app.scraper_client as sc

    monkeypatch.setattr(sc.httpx, "AsyncClient", FakeClient)
    details, text = asyncio.run(scrape_website("https://example.com/"))
    assert details.name == "Testville Dental Clinic"
    assert "hello@testville.example" in text


def test_scrape_website_service_reports_failure(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "http://scraper:3000")

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "result": {
                    "success": False,
                    "error": {"message": "Navigation timeout of 60000 ms exceeded"},
                }
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            return FakeResponse()

    import app.scraper_client as sc

    monkeypatch.setattr(sc.httpx, "AsyncClient", FakeClient)
    with pytest.raises(ScraperServiceError, match="Navigation timeout"):
        asyncio.run(scrape_website("https://example.com/"))


# --- POST /api/documents/from-url (endpoint) -----------------------------

def test_from_url_rejects_bad_scheme():
    res = client.post("/api/documents/from-url", json={"url": "ftp://example.com/x"})
    assert res.status_code == 400


def test_from_url_not_configured(monkeypatch):
    # Valid URL passes validation; the real client then refuses
    # because no scraper service is configured in the test env.
    monkeypatch.setattr(main_module, "validate_url", lambda u: u)
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "")
    res = client.post("/api/documents/from-url", json={"url": "https://example.com/"})
    assert res.status_code == 503
    assert "scraper service is not connected" in res.json()["detail"]


def test_from_url_success(monkeypatch):
    async def fake_scrape(url):
        details, text = map_scraper_data(
            dict(SAMPLE_NODE_DATA), "https://testville.example/"
        )
        return details, text

    calls = {}

    def fake_ingest(**kwargs):
        calls.update(kwargs)

    monkeypatch.setattr(main_module, "validate_url", lambda u: u)
    monkeypatch.setattr(main_module, "scrape_website", fake_scrape)
    monkeypatch.setattr(main_module, "execute_ingestion_pipeline", fake_ingest)
    monkeypatch.setattr(
        main_module.vector_store, "check_hash_exists", lambda h: None
    )

    res = client.post(
        "/api/documents/from-url", json={"url": "https://testville.example/"}
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "processing"
    assert body["doc_id"].startswith("doc_")
    assert body["details"]["name"] == "Testville Dental Clinic"
    assert body["details"]["emails"] == [
        "hello@testville.example",
        "info@testville.example",
    ]
    assert body["details"]["phones"] == ["+92 300 1234567"]
    assert body["url"] == "https://testville.example/"
    # Ingestion was queued with the website source metadata.
    assert calls["extra_meta"] == {
        "source_type": "website",
        "source_url": "https://testville.example/",
    }
    assert calls["doc_id"] == body["doc_id"]


def test_from_url_scraper_down(monkeypatch):
    async def fake_scrape(url):
        raise ScraperServiceError("Could not reach the website scraper service.")

    monkeypatch.setattr(main_module, "validate_url", lambda u: u)
    monkeypatch.setattr(main_module, "scrape_website", fake_scrape)
    res = client.post("/api/documents/from-url", json={"url": "https://example.com/"})
    assert res.status_code == 502
    assert "scraper service" in res.json()["detail"]
