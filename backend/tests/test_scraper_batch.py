"""Tests for the batch Scraper Agents section (PR #20): DocuMind
starts the scraper service's own batch run (POST /start-scrape),
polls its /status, fetches /results, carries EVERY field through
per site, and indexes successful sites as documents. No real
network: the scraper service and the ingestion pipeline are
mocked.

Run:  .venv/bin/python -m pytest tests/test_scraper_batch.py -v
"""
import asyncio
import io

import pytest
from fastapi.testclient import TestClient

import app.scraper_batch as batch_module
from app import main as main_module
from app.config import settings
from app.main import app
from app.scraper_batch import (
    batch_to_csv,
    batch_to_excel,
    batch_to_json,
    prepare_batch,
    run_scraper_batch,
)
from app.scraper_client import map_batch_result, map_scraper_data

client = TestClient(app)

# A realistic batch result from the Node service's GET /results:
# the tool's extractPageData output, with personNames as objects
# and socialMedia as lists per platform — the REAL shapes (the
# PR #19 fixtures simplified both).
BATCH_NODE_DATA = {
    "title": "Testville Dental Clinic",
    "url": "https://testville.example/",
    "metaDescription": "Family dental care in Testville since 2010.",
    "websiteInfo": "About us: we are a family dental clinic in Testville.",
    "logoUrl": "https://testville.example/logo.png",
    "emails": ["hello@testville.example", "info@testville.example"],
    "primaryEmail": "hello@testville.example",
    "phones": ["+92 300 1234567"],
    "primaryPhone": "+92 300 1234567",
    "personNames": [
        {
            "fullName": "Dr. Test Person",
            "firstName": "Dr.",
            "middleName": "",
            "lastName": "Person",
            "title": "Owner",
            "source": "team-page",
            "imageUrl": "https://testville.example/team.jpg",
        }
    ],
    "personalNumber": "+92 300 9999999",
    "socialMedia": {
        "facebook": ["https://facebook.com/testville"],
        "twitter": [],
        "linkedin": ["https://linkedin.com/company/testville"],
        "instagram": [],
        "youtube": [],
        "pinterest": [],
        "whatsapp": [],
        "telegram": [],
        "tiktok": [],
        "snapchat": [],
        "reddit": [],
        "medium": [],
        "github": [],
        "tumblr": [],
        "vimeo": [],
        "allSocial": [
            {"platform": "facebook", "url": "https://facebook.com/testville"},
            {"platform": "linkedin", "url": "https://linkedin.com/company/testville"},
        ],
    },
    "businessHours": "Mon-Fri 9am-5pm",
    "address": "1 Main Street, Testville",
    "description": "",
    "socialLinks": "",
}

BATCH_RAW_RESULT = {
    "url": "https://testville.example/",
    "success": True,
    "successfulUrl": "https://testville.example/",
    "data": dict(BATCH_NODE_DATA),
    "timings": {"total": 4321},
    "startTime": "2026-12-10T00:00:00.000Z",
    "endTime": "2026-12-10T00:00:04.321Z",
}


def _fake_validate(url):
    if "bad-scheme" in url:
        from app.scraper_client import WebsiteScrapeError

        raise WebsiteScrapeError("Only http:// and https:// URLs are supported.")
    return url


# --- map_scraper_data: full fidelity -----------------------------------

def test_map_full_fidelity_carries_every_field():
    details, text = map_scraper_data(dict(BATCH_NODE_DATA), "https://testville.example/")
    assert details.name == "Testville Dental Clinic"
    assert details.description == "Family dental care in Testville since 2010."
    assert details.emails == ["hello@testville.example", "info@testville.example"]
    assert details.primaryEmail == "hello@testville.example"
    assert details.phones == ["+92 300 1234567"]
    assert details.primaryPhone == "+92 300 1234567"
    assert details.logoUrl == "https://testville.example/logo.png"
    assert details.websiteInfo.startswith("About us:")
    assert details.address == "1 Main Street, Testville"
    assert details.businessHours == "Mon-Fri 9am-5pm"
    assert details.personalNumber == "+92 300 9999999"
    assert len(details.personNames) == 1
    person = details.personNames[0]
    assert person.fullName == "Dr. Test Person"
    assert person.title == "Owner"
    assert person.source == "team-page"
    assert person.imageUrl == "https://testville.example/team.jpg"
    assert details.socialMedia.facebook == ["https://facebook.com/testville"]
    assert details.socialMedia.linkedin == ["https://linkedin.com/company/testville"]
    assert len(details.socialMedia.allSocial) == 2
    assert details.successfulUrl == "https://testville.example/"
    # Doc text carries the fields too, so Doc Q&A can answer from them.
    assert "hello@testville.example" in text
    assert "Dr. Test Person (Owner)" in text
    assert "+92 300 9999999" in text
    assert "facebook: https://facebook.com/testville" in text
    assert "1 Main Street, Testville" in text


def test_map_null_emails_phones_keeps_primary():
    # The single-URL /test-url path clobbers emails/phones to null
    # (tool quirk, see scraper_client docstring) — the lists stay
    # empty but primaryEmail/primaryPhone survive.
    data = dict(BATCH_NODE_DATA, emails=None, phones=None)
    details, text = map_scraper_data(data, "https://testville.example/")
    assert details.emails == []
    assert details.phones == []
    assert details.primaryEmail == "hello@testville.example"
    assert details.primaryPhone == "+92 300 1234567"
    assert "Primary email: hello@testville.example" in text


def test_map_string_person_and_social_shapes():
    # PR #19 fixture shapes (plain strings) still map cleanly.
    data = dict(
        BATCH_NODE_DATA,
        personNames=["Dr. Test Person (Owner)"],
        socialMedia={"facebook": "https://facebook.com/testville"},
    )
    details, _text = map_scraper_data(data, "https://testville.example/")
    assert details.personNames[0].fullName == "Dr. Test Person (Owner)"
    assert details.socialMedia.facebook == ["https://facebook.com/testville"]


# --- map_batch_result ---------------------------------------------------

def test_map_batch_result_success():
    envelope, details, text = map_batch_result(dict(BATCH_RAW_RESULT))
    assert envelope["success"] is True
    assert envelope["timingsMs"] == 4321
    assert envelope["successfulUrl"] == "https://testville.example/"
    assert details is not None
    assert details.timingsMs == 4321
    assert "Testville Dental Clinic" in text


def test_map_batch_result_failure_message_only():
    raw = {
        "url": "https://broken.example/",
        "success": False,
        "error": {"message": "Navigation timeout", "stack": "Error: x\n at foo"},
        "timings": {"total": 60000},
    }
    envelope, details, text = map_batch_result(raw)
    assert envelope["success"] is False
    assert details is None
    assert text == ""
    assert envelope["error"] == "Navigation timeout"
    assert "at foo" not in envelope["error"]  # stack never surfaces


# --- prepare_batch ------------------------------------------------------

def test_prepare_batch_empty_and_too_many(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    with pytest.raises(ValueError, match="at least one"):
        prepare_batch([], None)
    with pytest.raises(ValueError, match="At most 20"):
        prepare_batch([f"https://example.com/{i}" for i in range(21)], None)


def test_prepare_batch_bad_worker_count(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    with pytest.raises(ValueError, match="Worker count"):
        prepare_batch(["https://example.com/"], 0)
    with pytest.raises(ValueError, match="Worker count"):
        prepare_batch(["https://example.com/"], 17)


def test_prepare_batch_invalid_url_becomes_failed_row(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    urls, pre_failed, workers = prepare_batch(
        ["https://example.com/", "bad-scheme://x/", "https://example.com/"],
        4,
    )
    assert urls == ["https://example.com/"]  # deduped
    assert workers == 4
    assert len(pre_failed) == 1
    assert pre_failed[0]["url"] == "bad-scheme://x/"
    assert pre_failed[0]["success"] is False


def test_prepare_batch_default_workers_is_two(monkeypatch):
    # Free tier (512 MB): 3 concurrent Chromes thrashed live
    # (10 Dec), so the default is 2; the max stays 16.
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    urls, _pre_failed, workers = prepare_batch(["https://example.com/"], None)
    assert urls == ["https://example.com/"]
    assert workers == 2


def test_prepare_batch_all_invalid_raises(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    with pytest.raises(ValueError, match="No usable URL"):
        prepare_batch(["bad-scheme://x/"], None)


def _fake_normalizing_validate(url):
    # Mimics the real validate_url's bare-domain handling.
    if "://" not in url:
        url = "https://" + url
    return url


def test_prepare_batch_bare_domains_normalize_and_dedupe(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_normalizing_validate)
    urls, pre_failed, workers = prepare_batch(
        ["tkxel.com", "https://tkxel.com", "example.com"], 2
    )
    assert urls == ["https://tkxel.com", "https://example.com"]
    assert pre_failed == []
    assert workers == 2


# --- exports ------------------------------------------------------------

def _sample_rows():
    envelope, details, _text = map_batch_result(dict(BATCH_RAW_RESULT))
    return [
        {
            "url": envelope["url"],
            "success": True,
            "status": "done",
            "error": None,
            "details": details.model_dump(),
            "doc_id": "doc_test123",
            "indexed": True,
            "timingsMs": 4321,
        },
        {
            "url": "https://broken.example/",
            "success": False,
            "status": "error",
            "error": "Navigation timeout",
            "details": None,
            "doc_id": None,
            "indexed": False,
            "timingsMs": 60000,
        },
    ]


def test_batch_to_csv_same_columns_as_tool():
    import csv as csv_mod

    rows = _sample_rows()
    text = batch_to_csv(rows)
    reader = csv_mod.DictReader(io.StringIO(text))
    assert reader.fieldnames == [
        "url", "domain", "title", "metaDescription", "personalNumber",
        "primaryEmail", "primaryPhone", "address", "businessHours",
        "facebook", "twitter", "linkedin", "instagram", "youtube",
        "whatsapp", "telegram", "allEmails", "allPhones",
        "allPersonNames", "success", "error", "processingTime",
    ]
    data_rows = list(reader)
    assert data_rows[0]["primaryEmail"] == "hello@testville.example"
    assert data_rows[0]["allEmails"] == "hello@testville.example; info@testville.example"
    assert data_rows[0]["allPersonNames"] == "Dr. Test Person"
    assert data_rows[0]["facebook"] == "https://facebook.com/testville"
    assert data_rows[1]["success"] == "false"
    assert data_rows[1]["error"] == "Navigation timeout"


def test_batch_to_json_and_excel():
    rows = _sample_rows()
    parsed = __import__("json").loads(batch_to_json(rows))
    assert len(parsed) == 2
    assert parsed[0]["details"]["name"] == "Testville Dental Clinic"

    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(batch_to_excel(rows)))
    ws = wb.active
    assert ws.title == "Results"
    headers = [c.value for c in ws[1]]
    assert headers[0] == "url"
    assert "primaryEmail" in headers
    assert ws.cell(row=2, column=1).value == "https://testville.example/"
    assert ws.cell(row=3, column=20).value == "false"


# --- run_scraper_batch (mocked service) ---------------------------------

def test_run_batch_happy_path(monkeypatch):
    monkeypatch.setattr(batch_module, "BATCH_POLL_SECONDS", 0)
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)

    async def fake_start(urls, workers):
        assert urls == ["https://example.com/", "https://testville.example/"]
        assert workers == 4
        return {"status": "Scraping started", "total": 2, "workers": 4}

    status_calls = {"n": 0}

    async def fake_status():
        status_calls["n"] += 1
        if status_calls["n"] == 1:
            return {
                "isScrapingInProgress": True,
                "totalUrls": 2,
                "completedUrls": 1,
                "avgTimePerUrl": 5,
                "estimatedTimeRemaining": 5,
                "successRate": 50,
            }
        return {
            "isScrapingInProgress": False,
            "totalUrls": 2,
            "completedUrls": 2,
            "avgTimePerUrl": 5,
            "estimatedTimeRemaining": 0,
            "successRate": 100,
        }

    async def fake_results():
        return [
            dict(BATCH_RAW_RESULT, url="https://testville.example/"),
            {
                "url": "https://example.com/",
                "success": True,
                "successfulUrl": "https://example.com/",
                "data": {
                    "title": "Example Domain",
                    "url": "https://example.com/",
                    "metaDescription": "",
                    "websiteInfo": "",
                },
                "timings": {"total": 1000},
            },
        ]

    indexed = {}

    async def fake_index(url, details, text):
        doc_id = f"doc_{url.split('//')[1].split('.')[0]}"
        indexed[url] = doc_id
        return doc_id

    monkeypatch.setattr(batch_module, "start_batch_on_service", fake_start)
    monkeypatch.setattr(batch_module, "get_batch_status_on_service", fake_status)
    monkeypatch.setattr(batch_module, "get_batch_results_on_service", fake_results)
    monkeypatch.setattr(batch_module, "_index_website", fake_index)

    from app import store

    run = store.create_run("scraper", "test batch", status="queued")
    batch_id = run["id"]
    batch_module._active_batches.add(batch_id)
    asyncio.run(
        run_scraper_batch(
            batch_id,
            ["https://example.com/", "https://testville.example/"],
            [],
            4,
        )
    )

    from app.scraper_batch import get_batch_state

    state = get_batch_state(batch_id)
    assert state["status"] == "done"
    assert state["total"] == 2
    assert state["completed"] == 2
    assert state["succeeded"] == 2
    assert state["failed"] == 0
    assert state["emailsFound"] == 2
    assert state["phonesFound"] == 1
    assert all(r["indexed"] for r in state["results"])
    assert indexed["https://testville.example/"] == "doc_testville"
    names = {r["url"]: (r["details"] or {}).get("name") for r in state["results"]}
    assert names["https://testville.example/"] == "Testville Dental Clinic"
    assert names["https://example.com/"] == "Example Domain"
    assert state["domainStats"][0]["domain"] in ("testville.example", "example.com")


def test_run_batch_timeout_indexes_successful_sites(monkeypatch):
    # PR #20 live gap: the 600 s deadline used to skip indexing
    # entirely, so even finished sites ended doc_id=None. A
    # timeout must now index whatever already scraped; failed
    # rows stay failed.
    import time as time_mod

    monkeypatch.setattr(batch_module, "BATCH_POLL_SECONDS", 0)
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)

    clock = {"t": 1000.0}

    def fake_monotonic():
        return clock["t"]

    monkeypatch.setattr(time_mod, "monotonic", fake_monotonic)

    async def fake_start(urls, workers):
        return {"status": "Scraping started", "total": 2, "workers": 4}

    async def fake_status():
        # Jump the clock past the 600 s deadline on the first
        # poll; the next loop check raises TimeoutError.
        clock["t"] = 2000.0
        return {
            "isScrapingInProgress": True,
            "totalUrls": 2,
            "completedUrls": 1,
            "avgTimePerUrl": 5,
            "estimatedTimeRemaining": 5,
            "successRate": 50,
        }

    async def fake_results():
        return [
            dict(BATCH_RAW_RESULT, url="https://testville.example/"),
            {
                "url": "https://broken.example/",
                "success": False,
                "error": {"message": "Navigation timeout"},
                "timings": {"total": 60000},
            },
        ]

    indexed = {}

    async def fake_index(url, details, text):
        indexed[url] = f"doc_{url.split('//')[1].split('.')[0]}"
        return indexed[url]

    monkeypatch.setattr(batch_module, "start_batch_on_service", fake_start)
    monkeypatch.setattr(batch_module, "get_batch_status_on_service", fake_status)
    monkeypatch.setattr(batch_module, "get_batch_results_on_service", fake_results)
    monkeypatch.setattr(batch_module, "_index_website", fake_index)

    from app import store

    run = store.create_run("scraper", "test timeout", status="queued")
    batch_id = run["id"]
    batch_module._active_batches.add(batch_id)
    asyncio.run(
        run_scraper_batch(
            batch_id,
            ["https://testville.example/", "https://broken.example/"],
            [],
            4,
        )
    )

    state = batch_module.get_batch_state(batch_id)
    assert state["status"] == "error"
    assert "too long" in state["error"]
    assert state["succeeded"] == 1
    assert state["failed"] == 1
    by_url = {r["url"]: r for r in state["results"]}
    good = by_url["https://testville.example/"]
    assert good["indexed"] is True
    assert good["doc_id"] == "doc_testville"
    bad = by_url["https://broken.example/"]
    assert bad["indexed"] is False
    assert bad["doc_id"] is None
    assert list(indexed) == ["https://testville.example/"]
    assert batch_id not in batch_module._active_batches


def test_run_batch_timeout_without_results_still_fails_cleanly(monkeypatch):
    # Deadline hits before the service returned any result:
    # no indexing to do, batch just fails with the timeout error.
    import time as time_mod

    monkeypatch.setattr(batch_module, "BATCH_POLL_SECONDS", 0)

    clock = {"t": 1000.0}
    monkeypatch.setattr(time_mod, "monotonic", lambda: clock["t"])

    async def fake_start(urls, workers):
        return {"status": "Scraping started", "total": 1, "workers": 4}

    async def fake_status():
        clock["t"] = 2000.0
        return {
            "isScrapingInProgress": True,
            "totalUrls": 1,
            "completedUrls": 0,
            "avgTimePerUrl": 0,
            "estimatedTimeRemaining": 0,
            "successRate": 0,
        }

    async def fake_results():
        return []

    indexed = []

    async def fake_index(url, details, text):
        indexed.append(url)
        return "doc_x"

    monkeypatch.setattr(batch_module, "start_batch_on_service", fake_start)
    monkeypatch.setattr(batch_module, "get_batch_status_on_service", fake_status)
    monkeypatch.setattr(batch_module, "get_batch_results_on_service", fake_results)
    monkeypatch.setattr(batch_module, "_index_website", fake_index)

    from app import store

    run = store.create_run("scraper", "test timeout empty", status="queued")
    batch_id = run["id"]
    batch_module._active_batches.add(batch_id)
    asyncio.run(
        run_scraper_batch(batch_id, ["https://example.com/"], [], 4)
    )

    state = batch_module.get_batch_state(batch_id)
    assert state["status"] == "error"
    assert "too long" in state["error"]
    assert indexed == []
    assert len(state["results"]) == 1
    assert state["results"][0]["success"] is False
    assert state["results"][0]["indexed"] is False
    assert batch_id not in batch_module._active_batches


def test_run_batch_failed_row_and_service_busy(monkeypatch):
    monkeypatch.setattr(batch_module, "BATCH_POLL_SECONDS", 0)

    async def fake_start(urls, workers):
        from app.scraper_client import ScraperBusyError

        raise ScraperBusyError("Another scrape is already running.")

    monkeypatch.setattr(batch_module, "start_batch_on_service", fake_start)

    from app import store

    run = store.create_run("scraper", "test busy", status="queued")
    batch_id = run["id"]
    batch_module._active_batches.add(batch_id)
    asyncio.run(
        run_scraper_batch(batch_id, ["https://example.com/"], [], 4)
    )
    state = batch_module.get_batch_state(batch_id)
    assert state["status"] == "error"
    assert "already running" in state["error"]
    assert batch_id not in batch_module._active_batches


# --- POST /api/scraper/batch (endpoint) ---------------------------------

def test_batch_endpoint_rejects_empty_and_too_many(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "http://scraper:3000")
    res = client.post("/api/scraper/batch", json={"urls": []})
    assert res.status_code == 400
    res = client.post(
        "/api/scraper/batch",
        json={"urls": [f"https://example.com/{i}" for i in range(21)]},
    )
    assert res.status_code == 400


def test_batch_endpoint_not_configured(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "")
    res = client.post(
        "/api/scraper/batch", json={"urls": ["https://example.com/"]}
    )
    assert res.status_code == 503
    assert "not connected" in res.json()["detail"]


def test_batch_endpoint_starts_and_polls(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "http://scraper:3000")
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)

    started = {}

    def fake_start(urls, workers):
        from app import store

        run = store.create_run("scraper", "fake", status="queued")
        started["batch_id"] = run["id"]
        return {
            "batch_id": run["id"],
            "status": "queued",
            "total": len(urls),
            "workers": workers,
            "message": "Batch started.",
        }

    monkeypatch.setattr(main_module, "start_scraper_batch", fake_start)
    res = client.post(
        "/api/scraper/batch",
        json={"urls": ["https://example.com/", "https://testville.example/"], "workerCount": 2},
    )
    assert res.status_code == 202, res.text
    body = res.json()
    assert body["batch_id"] == started["batch_id"]
    assert body["total"] == 2
    assert body["workers"] == 2

    res = client.get(f"/api/scraper/batch/{body['batch_id']}")
    assert res.status_code == 200
    assert res.json()["status"] == "queued"

    res = client.get("/api/scraper/batch/run_does_not_exist")
    assert res.status_code == 404

    res = client.get(f"/api/scraper/batch/{body['batch_id']}/export?format=xml")
    assert res.status_code == 400

    res = client.get(f"/api/scraper/batch/{body['batch_id']}/export?format=json")
    assert res.status_code == 409  # still running (queued), not exportable


def test_batch_endpoint_already_running(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "http://scraper:3000")

    def fake_start(urls, workers):
        raise RuntimeError("A batch scrape is already running.")

    monkeypatch.setattr(main_module, "start_scraper_batch", fake_start)
    res = client.post(
        "/api/scraper/batch", json={"urls": ["https://example.com/"]}
    )
    assert res.status_code == 409
    assert "already running" in res.json()["detail"]


# --- Batch queue: a second batch while one runs ----------------------
# The scraper service runs one batch at a time, so a second batch
# is QUEUED and starts automatically — never a 409 — so the user
# can hand out the next job while one is still working.

def test_start_batch_queues_when_one_is_running(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    batch_module._active_batches.add("run_busy")
    try:
        first = batch_module.start_scraper_batch(["https://example.com/"], 2)
        assert first["status"] == "queued"
        assert first["position"] == 1
        second = batch_module.start_scraper_batch(["https://testville.example/"], 2)
        assert second["status"] == "queued"
        assert second["position"] == 2
        assert len(batch_module._batch_queue) == 2
        state = batch_module.get_batch_state(first["batch_id"])
        assert state["status"] == "queued"
        assert state["queuePosition"] == 1
    finally:
        batch_module._batch_queue.clear()
        batch_module._active_batches.discard("run_busy")


def test_start_batch_queue_full_raises(monkeypatch):
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    batch_module._active_batches.add("run_busy")
    try:
        for i in range(batch_module.BATCH_MAX_QUEUED):
            batch_module.start_scraper_batch([f"https://example.com/{i}"], 2)
        with pytest.raises(RuntimeError, match="already waiting"):
            batch_module.start_scraper_batch(["https://example.com/overflow"], 2)
    finally:
        batch_module._batch_queue.clear()
        batch_module._active_batches.discard("run_busy")


def test_drain_batch_queue_starts_next_and_shifts_positions(monkeypatch):
    from app import store

    run_a = store.create_run("scraper", "queued A", status="queued")
    run_b = store.create_run("scraper", "queued B", status="queued")
    started = []
    coros = []

    def fake_start_background(coro):
        started.append(coro)
        coros.append(coro)
        return None

    monkeypatch.setattr(batch_module, "start_background", fake_start_background)
    batch_module._batch_queue.extend(
        [
            {
                "batch_id": run_a["id"],
                "urls": ["https://example.com/"],
                "pre_failed": [],
                "workers": 2,
            },
            {
                "batch_id": run_b["id"],
                "urls": ["https://testville.example/"],
                "pre_failed": [],
                "workers": 2,
            },
        ]
    )
    try:
        batch_module._drain_batch_queue()
        assert len(started) == 1
        assert run_a["id"] in batch_module._active_batches
        assert len(batch_module._batch_queue) == 1
        state_b = batch_module.get_batch_state(run_b["id"])
        assert state_b["queuePosition"] == 1
    finally:
        for coro in coros:
            coro.close()
        batch_module._batch_queue.clear()
        batch_module._active_batches.discard(run_a["id"])


def test_batch_endpoint_queues_second_batch(monkeypatch):
    monkeypatch.setattr(settings, "SCRAPER_SERVICE_URL", "http://scraper:3000")
    monkeypatch.setattr(batch_module, "validate_url", _fake_validate)
    monkeypatch.setattr(batch_module, "_active_batches", {"run_busy"})
    monkeypatch.setattr(batch_module, "_batch_queue", [])
    res = client.post(
        "/api/scraper/batch", json={"urls": ["https://example.com/"]}
    )
    assert res.status_code == 202, res.text
    body = res.json()
    assert body["status"] == "queued"
    assert body["position"] == 1
    assert body["batch_id"]


def test_batch_export_endpoints(monkeypatch):
    from app import store

    run = store.create_run("scraper", "export test", status="done")
    batch_id = run["id"]
    rows = _sample_rows()
    state = {
        "batch_id": batch_id,
        "status": "done",
        "total": 2,
        "completed": 2,
        "succeeded": 1,
        "failed": 1,
        "workers": 4,
        "successRate": 50,
        "elapsedSeconds": 10,
        "avgSecondsPerUrl": 5,
        "estimatedSecondsRemaining": 0,
        "emailsFound": 2,
        "phonesFound": 1,
        "domainStats": [],
        "results": rows,
        "error": None,
        "startedAt": None,
        "endedAt": None,
    }
    store.update_run(batch_id, result=state)

    res = client.get(f"/api/scraper/batch/{batch_id}/export?format=json")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/json")
    assert "Testville Dental Clinic" in res.text

    res = client.get(f"/api/scraper/batch/{batch_id}/export?format=csv")
    assert res.status_code == 200
    assert "hello@testville.example" in res.text
    assert "primaryEmail" in res.text.splitlines()[0]

    res = client.get(f"/api/scraper/batch/{batch_id}/export?format=excel")
    assert res.status_code == 200
    assert "spreadsheetml.sheet" in res.headers["content-type"]
    assert res.headers["content-disposition"].endswith('.xlsx"')
    assert len(res.content) > 1000
