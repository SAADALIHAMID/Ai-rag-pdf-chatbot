"""Batch website scraping (Scraper Agents section, PR #20).

Replicates Saad's own scraper tool's batch flow inside DocuMind:
paste many URLs, scrape them all in one go, one result row per
site — exactly like the tool's /start-scrape -> /status ->
/results flow (server.js in SAADALIHAMID/scrapax_tool).

DocuMind does NOT scrape: it starts the tool's batch on the
scraper service, polls its /status (every 2s, like the tool's
own UI), fetches /results (partial results appear live, again
like the tool), maps every field through (see scraper_client),
and indexes each successfully scraped site as a DocuMind
document (source_type "website") so the sites become askable
in Chats.

A batch is a run (agent "scraper"): POST /api/scraper/batch
returns 202 + batch_id, the frontend polls
GET /api/scraper/batch/{batch_id}, and the same id reopens
the saved run in History afterwards.

Limits, chosen to fit the free tier: at most 20 URLs per batch
(the tool itself handles thousands, but one Render free
instance runs one headless browser per site); the scrape phase
has a 600 s overall deadline; one bad URL never kills the
batch — it becomes a failed row. And one batch at a time on the
scraper service (its own /start-scrape refuses a second run) —
so a second batch submitted while one runs is QUEUED, not
rejected: it starts automatically when the running batch
finishes, and the panel stays usable meanwhile. That is how the
user works with several tools at once — give one a job, give
another while it runs.
"""
import asyncio
import csv
import io
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from app import store
from app.celery_app import execute_ingestion_pipeline, update_task_progress
from app.config import settings
from app.jobs import start_background
from app.parser import calculate_md5
from app.schemas import ScraperBatchStatus, ScraperSiteResult
from app.scraper_client import (
    MAX_DOCUMENT_CHARS,
    ScraperBusyError,
    ScraperNotConfiguredError,
    ScraperServiceError,
    find_website_doc,
    get_batch_results_on_service,
    get_batch_status_on_service,
    map_batch_result,
    map_scraper_data,
    start_batch_on_service,
    validate_url,
    WebsiteScrapeError,
)
from app.vectorstore import vector_store

logger = logging.getLogger(__name__)

BATCH_MAX_URLS = 20
# Default 2 workers, not 4: the scraper service runs on Render
# free tier (512 MB), and live verification (10 Dec) showed 3
# concurrent Chromes thrashing past the 600 s deadline. Max
# stays 16 so it can be raised if the plan ever changes.
BATCH_DEFAULT_WORKERS = 2
BATCH_MAX_WORKERS = 16
BATCH_POLL_SECONDS = 2.0
# Overall deadline for the scrape phase only (indexing after it is
# untimed — one slow site must not discard the other 19).
BATCH_SCRAPE_TIMEOUT_SECONDS = 600
# Consecutive /status failures tolerated before the batch is failed.
BATCH_STATUS_MAX_FAILURES = 5

# Batch ids currently running in this process. The scraper service
# itself also refuses a second batch (400), so this is only the
# fast path — the service's answer is authoritative.
_active_batches: set = set()

# Batches waiting for the scraper service to free up, in submit
# order. Each entry is {batch_id, urls, pre_failed, pre_cached,
# workers}. At most BATCH_MAX_QUEUED wait; beyond that a new batch is
# refused (409) instead of queueing forever on the free tier.
BATCH_MAX_QUEUED = 5
_batch_queue: List[Dict[str, Any]] = []

# The tool's CSV columns (server.js convertToCSV), in its order.
CSV_COLUMNS = [
    "url",
    "domain",
    "title",
    "metaDescription",
    "personalNumber",
    "primaryEmail",
    "primaryPhone",
    "address",
    "businessHours",
    "facebook",
    "twitter",
    "linkedin",
    "instagram",
    "youtube",
    "whatsapp",
    "telegram",
    "allEmails",
    "allPhones",
    "allPersonNames",
    "success",
    "error",
    "processingTime",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_filename(filename: str) -> str:
    """Same allowlist as main._safe_filename (kept local to avoid
    a main -> scraper_batch import cycle)."""
    from pathlib import Path

    base = Path(filename or "website").name
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return safe or "website"


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).hostname or url
    except Exception:
        return url


def _empty_status(batch_id: str, total: int, workers: int) -> Dict[str, Any]:
    return {
        "batch_id": batch_id,
        "status": "queued",
        "total": total,
        "completed": 0,
        "succeeded": 0,
        "failed": 0,
        "workers": workers,
        "successRate": 0,
        "elapsedSeconds": 0,
        "avgSecondsPerUrl": 0,
        "estimatedSecondsRemaining": 0,
        "emailsFound": 0,
        "phonesFound": 0,
        "domainStats": [],
        "results": [],
        "error": None,
        "startedAt": _now_iso(),
        "endedAt": None,
        # 1-based place in the waiting line; None once the batch
        # starts running (or when it never queued at all).
        "queuePosition": None,
    }


def _cached_row(doc: Dict[str, Any], url: str) -> Dict[str, Any]:
    """A batch row for a URL that was already scraped (PR #26 URL
    dedupe): instant, no Puppeteer run, same doc_id as the first
    scrape. ``cached`` survives to the poll response via
    ScraperSiteResult.cached, so the UI can show it."""
    filename = doc.get("filename", "website.txt")
    name = filename[:-4] if filename.endswith(".txt") else filename
    return {
        "url": url,
        "success": True,
        "status": "done",
        "error": None,
        "details": {"url": url, "name": name, "description": ""},
        "doc_id": doc["doc_id"],
        "indexed": True,
        "cached": True,
        "timingsMs": 0,
        "startTime": None,
        "endTime": None,
    }


def _summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Counts + per-domain stats + email/phone totals, from the
    mapped site results. Mirrors the tool's /status math."""
    completed = len(results)
    succeeded = sum(1 for r in results if r.get("success"))
    failed = completed - succeeded
    emails = 0
    phones = 0
    domains: Dict[str, Dict[str, Any]] = {}
    for r in results:
        details = r.get("details") or {}
        emails += len(details.get("emails") or [])
        phones += len(details.get("phones") or [])
        domain = _domain_of(r.get("url") or "")
        stat = domains.setdefault(
            domain,
            {"domain": domain, "count": 0, "success": 0, "failed": 0, "totalMs": 0},
        )
        stat["count"] += 1
        if r.get("success"):
            stat["success"] += 1
        else:
            stat["failed"] += 1
        if r.get("timingsMs"):
            stat["totalMs"] += r["timingsMs"]
    domain_stats = []
    for stat in sorted(domains.values(), key=lambda s: -s["count"]):
        domain_stats.append(
            {
                "domain": stat["domain"],
                "count": stat["count"],
                "success": stat["success"],
                "failed": stat["failed"],
                "successRate": round(100 * stat["success"] / stat["count"])
                if stat["count"]
                else 0,
                "avgTime": round(stat["totalMs"] / stat["success"])
                if stat["success"]
                else 0,
            }
        )
    return {
        "completed": completed,
        "succeeded": succeeded,
        "failed": failed,
        "emailsFound": emails,
        "phonesFound": phones,
        "domainStats": domain_stats,
    }


def prepare_batch(raw_urls, worker_count) -> Tuple[List[str], List[Dict[str, Any]], int]:
    """Validate a batch request.

    Returns (valid_urls, pre_failed_rows, workers). A URL that fails
    validation becomes a failed row — it never kills the batch.
    Raises ValueError when there is nothing to scrape at all (empty
    list, over the cap, or no valid URL).
    """
    if not isinstance(raw_urls, list) or not raw_urls:
        raise ValueError("Please paste at least one website URL.")
    if len(raw_urls) > BATCH_MAX_URLS:
        raise ValueError(
            f"At most {BATCH_MAX_URLS} URLs per batch — "
            f"you pasted {len(raw_urls)}."
        )
    workers = BATCH_DEFAULT_WORKERS if worker_count is None else worker_count
    try:
        workers = int(workers)
    except (TypeError, ValueError):
        raise ValueError("Worker count must be a whole number.")
    if workers < 1 or workers > BATCH_MAX_WORKERS:
        raise ValueError(
            f"Worker count must be between 1 and {BATCH_MAX_WORKERS}."
        )

    valid_urls: List[str] = []
    seen = set()
    pre_failed: List[Dict[str, Any]] = []
    for raw in raw_urls:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            url = validate_url(text)
        except WebsiteScrapeError as exc:
            pre_failed.append(
                {
                    "url": text,
                    "success": False,
                    "status": "error",
                    "error": str(exc),
                    "details": None,
                    "doc_id": None,
                    "indexed": False,
                    "timingsMs": None,
                    "startTime": None,
                    "endTime": None,
                }
            )
            continue
        if url in seen:
            continue
        seen.add(url)
        valid_urls.append(url)
    if not valid_urls:
        problems = "; ".join(
            f"{r['url']}: {r['error']}" for r in pre_failed
        )
        raise ValueError(
            "No usable URL in the batch. " + (problems or "All URLs were empty.")
        )
    return valid_urls, pre_failed, workers


def _set_queue_position(batch_id: str, position: Optional[int]) -> None:
    """Update a waiting batch's place in line (and its stage text)
    on the stored status. None clears it when the batch starts."""
    state = get_batch_state(batch_id)
    if state is None:
        return
    state["queuePosition"] = position
    if position is not None:
        state["stage"] = f"Queued — #{position} in line"
    _save_state(batch_id, state)


def _drain_batch_queue() -> None:
    """Start the next queued batch, if any. Called when a batch
    finishes (its finally block): the scraper service runs one
    batch at a time, so queued batches run in submit order, and
    the batches still waiting move one place up the line."""
    while _batch_queue:
        entry = _batch_queue.pop(0)
        batch_id = entry["batch_id"]
        if store.get_run(batch_id) is None:
            continue
        _active_batches.add(batch_id)
        _set_queue_position(batch_id, None)
        for i, waiting in enumerate(_batch_queue):
            _set_queue_position(waiting["batch_id"], i + 1)
        start_background(
            run_scraper_batch(
                batch_id,
                entry["urls"],
                entry["pre_failed"],
                entry["workers"],
                entry.get("pre_cached") or [],
            )
        )
        return


def start_scraper_batch(urls: List[str], worker_count: Optional[int]) -> Dict[str, Any]:
    """Create the run and start (or queue) the batch.
    Returns the 202 body. Raises ValueError (prepare_batch) for a
    bad request and RuntimeError only when the waiting line is
    full. A batch submitted while one runs is QUEUED — it starts
    automatically when the running batch finishes — instead of
    answering 409, so the user can hand out the next job while
    one is still working. (start_scraper_batch runs
    synchronously, with no await between the check and the add,
    so the check-and-add is atomic on the event loop.)
    """
    valid_urls, pre_failed, workers = prepare_batch(urls, worker_count)
    # URL dedupe (PR #26): a URL already scraped becomes an instant
    # cached row — it never reaches the scraper service. Only fresh
    # URLs are sent to the tool.
    cached_rows: List[Dict[str, Any]] = []
    fresh_urls: List[str] = []
    for url in valid_urls:
        doc = find_website_doc(url)
        if doc is not None:
            cached_rows.append(_cached_row(doc, url))
        else:
            fresh_urls.append(url)
    base_results = list(pre_failed) + cached_rows
    # Refuse before creating the run when the waiting line is
    # already full — a refused submission leaves nothing behind.
    if _active_batches and len(_batch_queue) >= BATCH_MAX_QUEUED:
        raise RuntimeError(
            f"{BATCH_MAX_QUEUED} batches are already waiting in line. "
            "Please wait for one to finish, then try again."
        )
    title = f"Batch scrape — {len(valid_urls)} site" + (
        "s" if len(valid_urls) != 1 else ""
    )
    run = store.create_run(
        "scraper",
        title,
        input_summary=", ".join(_domain_of(u) for u in valid_urls[:5])
        + ("…" if len(valid_urls) > 5 else ""),
        status="queued",
        stage="Queued",
        progress=0,
    )
    batch_id = run["id"]
    initial = _empty_status(batch_id, len(valid_urls) + len(pre_failed), workers)
    initial["results"] = base_results
    summary = _summarize_results(base_results)
    initial["completed"] = len(base_results)
    initial["succeeded"] = summary["succeeded"]
    initial["failed"] = summary["failed"]
    initial["domainStats"] = summary["domainStats"]
    if _active_batches:
        position = len(_batch_queue) + 1
        _batch_queue.append(
            {
                "batch_id": batch_id,
                "urls": fresh_urls,
                "pre_failed": pre_failed,
                "pre_cached": cached_rows,
                "workers": workers,
            }
        )
        initial["queuePosition"] = position
        initial["stage"] = f"Queued — #{position} in line"
        store.update_run(
            batch_id,
            result=initial,
            stage=initial["stage"],
        )
        return {
            "batch_id": batch_id,
            "status": "queued",
            "total": initial["total"],
            "workers": workers,
            "position": position,
            "message": (
                f"Queued — #{position} in line. It starts automatically "
                "when the current batch finishes."
            ),
        }
    _active_batches.add(batch_id)
    store.update_run(batch_id, result=initial)
    start_background(
        run_scraper_batch(batch_id, fresh_urls, pre_failed, workers, cached_rows)
    )
    return {
        "batch_id": batch_id,
        "status": "queued",
        "total": initial["total"],
        "workers": workers,
        "position": None,
        "message": f"Batch started — scraping {len(fresh_urls)} websites."
        + (f" ({len(cached_rows)} already scraped — loaded instantly.)" if cached_rows else ""),
    }


def get_batch_state(batch_id: str) -> Optional[Dict[str, Any]]:
    """Current batch status dict, or None when the id is unknown."""
    run = store.get_run(batch_id)
    if run is None or run.get("agent") != "scraper":
        return None
    result = run.get("result")
    if isinstance(result, dict) and result.get("batch_id") == batch_id:
        status = dict(result)
    else:
        status = _empty_status(batch_id, 0, 0)
    # The run row is the source of truth for the terminal state.
    status["status"] = run.get("status") or status.get("status") or "queued"
    if run.get("error"):
        status["error"] = run["error"]
    return status


def _save_state(batch_id: str, status: Dict[str, Any]) -> None:
    """Persist the live batch status on its run (poll reads it)."""
    try:
        store.update_run(
            batch_id,
            status=status["status"],
            stage=status.get("stage", ""),
            progress=status.get("progress", 0),
            result=status,
        )
    except Exception:
        logger.debug("Batch state save failed for %s", batch_id, exc_info=True)


async def _index_website(url: str, details, doc_text: str) -> Optional[str]:
    """Index one scraped site as a DocuMind document (same pipeline
    as the single-URL flow: hash dedupe, .txt file, ingestion).
    Returns the doc_id, or None when indexing failed (the scrape
    result itself stays a success — indexing is secondary)."""
    try:
        text_bytes = doc_text.encode("utf-8")
        file_hash = calculate_md5(text_bytes)
        cache_hit = vector_store.check_hash_exists(file_hash)
        if cache_hit:
            return cache_hit["doc_id"]
        from app.schemas import WebsiteDetails as _WD  # noqa: F401  (typing aid)

        doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        task_id = f"task_{uuid.uuid4().hex[:12]}"
        host = _domain_of(url)
        display = (details.name if details else "") or host
        filename = _safe_filename(f"{display}.txt")
        file_path = settings.UPLOAD_DIR / f"{doc_id}_{filename}"
        with open(file_path, "wb") as f:
            f.write(text_bytes)
        update_task_progress(
            task_id, doc_id, filename, "queued", 5,
            "Website scraped, starting background worker...",
        )
        result = await asyncio.to_thread(
            execute_ingestion_pipeline,
            file_bytes=text_bytes,
            filename=filename,
            doc_id=doc_id,
            task_id=task_id,
            file_hash=file_hash,
            extra_meta={"source_type": "website", "source_url": url},
        )
        if isinstance(result, dict) and result.get("status") == "error":
            logger.warning("Indexing failed for %s: %s", url, result.get("message"))
            return None
        return doc_id
    except Exception:
        logger.warning("Indexing failed for %s", url, exc_info=True)
        return None


def _map_raw_results(
    raw_results: List[Dict], requested_urls: List[str]
) -> List[Dict[str, Any]]:
    """Map the service's raw results to site rows, and add a failed
    row for any requested URL the service never reported on."""
    rows: List[Dict[str, Any]] = []
    seen_urls = set()
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        envelope, details, _text = map_batch_result(raw)
        url = envelope.get("url") or ""
        seen_urls.add(url)
        rows.append(
            {
                "url": url,
                "success": envelope["success"],
                "status": "done" if envelope["success"] else "error",
                "error": envelope.get("error"),
                "details": details.model_dump() if details else None,
                "doc_id": None,
                "indexed": False,
                "timingsMs": envelope.get("timingsMs"),
                "startTime": envelope.get("startTime"),
                "endTime": envelope.get("endTime"),
                "_doc_text": _text,
            }
        )
    for url in requested_urls:
        if url not in seen_urls:
            rows.append(
                {
                    "url": url,
                    "success": False,
                    "status": "error",
                    "error": "The scraper service returned no result for this URL.",
                    "details": None,
                    "doc_id": None,
                    "indexed": False,
                    "timingsMs": None,
                    "startTime": None,
                    "endTime": None,
                    "_doc_text": "",
                }
            )
    return rows


async def _index_rows(
    batch_id: str,
    status: Dict[str, Any],
    rows: List[Dict[str, Any]],
    public: List[Dict[str, Any]],
) -> int:
    """Index every successful row as a DocuMind document
    (source_type "website", hash dedupe) and sync doc_id/indexed
    into the public copies. Returns the number indexed. A row
    whose indexing fails stays a success — indexing is secondary.
    Used by the normal path AND the timeout path, so a slow batch
    never discards the sites it did finish."""
    indexed = 0
    for i, row in enumerate(rows):
        if not row.get("success"):
            continue
        from app.schemas import WebsiteDetails as _Details

        details = _Details(**(row.get("details") or {}))
        doc_id = await _index_website(
            row["url"], details, row.get("_doc_text") or ""
        )
        if doc_id:
            row["doc_id"] = doc_id
            row["indexed"] = True
            indexed += 1
            for pub in public:
                if pub.get("url") == row["url"]:
                    pub["doc_id"] = doc_id
                    pub["indexed"] = True
                    break
        status["stage"] = f"Indexing documents {i + 1}/{len(rows)}…"
        status["progress"] = min(99, 90 + int(9 * (i + 1) / max(len(rows), 1)))
        _save_state(batch_id, status)
    return indexed


async def run_scraper_batch(
    batch_id: str,
    urls: List[str],
    pre_failed: List[Dict[str, Any]],
    workers: int,
    pre_cached: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Drive one batch in the background. Never raises: every
    failure is recorded on the run as status=error.

    ``urls`` are the FRESH urls only — already-scraped ones arrive
    as ``pre_cached`` rows and never touch the service. When every
    URL was already scraped, the batch finishes instantly without
    starting a service run at all."""
    started = time.monotonic()
    pre_cached = list(pre_cached or [])
    base_results = list(pre_failed) + pre_cached
    status = _empty_status(batch_id, len(urls) + len(base_results), workers)
    status["results"] = list(base_results)
    status["failed"] = len(pre_failed)
    status["succeeded"] = len(pre_cached)
    status["completed"] = len(base_results)
    status["status"] = "running"
    status["stage"] = "Starting the scraper service…"
    status["progress"] = 5
    _save_state(batch_id, status)
    # Rows collected during polling. Kept outside the try so the
    # TimeoutError handler can index what already scraped.
    latest_rows: List[Dict[str, Any]] = []
    try:
        if not urls:
            # Every URL was already scraped — done instantly, no
            # service call (inside the try so the finally still
            # frees the queue for the next waiting batch).
            summary = _summarize_results(base_results)
            status["status"] = "done"
            status["stage"] = "Done"
            status["progress"] = 100
            status["completed"] = status["total"]
            status["succeeded"] = summary["succeeded"]
            status["failed"] = summary["failed"]
            status["emailsFound"] = summary["emailsFound"]
            status["phonesFound"] = summary["phonesFound"]
            status["domainStats"] = summary["domainStats"]
            status["elapsedSeconds"] = int(time.monotonic() - started)
            status["endedAt"] = _now_iso()
            try:
                store.update_run(
                    batch_id,
                    status="done",
                    stage="Done",
                    progress=100,
                    result=status,
                    result_summary=(
                        f"{status['succeeded']}/{status['total']} sites scraped — "
                        f"{len(pre_cached)} loaded instantly from earlier scrapes"
                    ),
                )
            except Exception:
                logger.debug(
                    "Batch finalize save failed for %s", batch_id, exc_info=True
                )
            return
        # 1. Start the tool's batch run.
        try:
            start_info = await start_batch_on_service(urls, workers)
        except ScraperBusyError as exc:
            raise RuntimeError(str(exc)) from exc
        except ScraperNotConfiguredError as exc:
            raise RuntimeError(str(exc)) from exc
        except ScraperServiceError as exc:
            raise RuntimeError(str(exc)) from exc
        total = start_info.get("total") or len(urls)
        status["total"] = total + len(base_results)
        status["workers"] = start_info.get("workers") or workers
        status["stage"] = f"Scraping 0/{len(urls)} sites…"

        # 2. Poll the tool's /status (and /results for live rows,
        #    exactly like its own UI) until it stops.
        deadline = started + BATCH_SCRAPE_TIMEOUT_SECONDS
        status_failures = 0
        while True:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Scraping took too long (over {BATCH_SCRAPE_TIMEOUT_SECONDS} seconds). "
                    "The batch was stopped; sites already scraped are listed below."
                )
            await asyncio.sleep(BATCH_POLL_SECONDS)
            try:
                svc = await get_batch_status_on_service()
                status_failures = 0
            except (ScraperServiceError, ScraperNotConfiguredError) as exc:
                status_failures += 1
                if status_failures >= BATCH_STATUS_MAX_FAILURES:
                    raise RuntimeError(
                        f"Lost contact with the scraper service while polling: {exc}"
                    ) from exc
                continue
            elapsed = int(time.monotonic() - started)
            completed = int(svc.get("completedUrls") or 0)
            total_svc = int(svc.get("totalUrls") or len(urls))
            status["elapsedSeconds"] = elapsed
            status["avgSecondsPerUrl"] = int(svc.get("avgTimePerUrl") or 0)
            status["estimatedSecondsRemaining"] = int(
                svc.get("estimatedTimeRemaining") or 0
            )
            status["completed"] = completed + len(base_results)
            status["successRate"] = int(svc.get("successRate") or 0)
            status["stage"] = f"Scraping {completed}/{total_svc} sites…"
            status["progress"] = min(
                85, 5 + int(80 * completed / max(total_svc, 1))
            )
            # Live rows, like the tool's own UI fetches /results.
            try:
                raw = await get_batch_results_on_service()
                latest_rows = _map_raw_results(raw, urls)
                live = [dict(r) for r in latest_rows]
                for r in live:
                    r.pop("_doc_text", None)
                summary = _summarize_results(live)
                status["results"] = base_results + live
                status["succeeded"] = summary["succeeded"] + len(pre_cached)
                status["failed"] = len(pre_failed) + summary["failed"]
                status["emailsFound"] = summary["emailsFound"]
                status["phonesFound"] = summary["phonesFound"]
                status["domainStats"] = summary["domainStats"]
            except (ScraperServiceError, ScraperNotConfiguredError):
                pass  # Keep the previous rows; the next tick retries.
            _save_state(batch_id, status)
            if not svc.get("isScrapingInProgress"):
                break

        # 3. Final results + index every successful site.
        raw = await get_batch_results_on_service()
        rows = _map_raw_results(raw, urls)
        # `rows` carry the private _doc_text used for indexing;
        # the stored status keeps stripped copies, synced below.
        public = [
            {k: v for k, v in r.items() if k != "_doc_text"} for r in rows
        ]
        status["results"] = base_results + public
        summary = _summarize_results(status["results"])
        status["completed"] = status["total"]
        status["succeeded"] = summary["succeeded"]
        # summary already counts the pre-failed rows in results —
        # do NOT add len(pre_failed) again (that double-counted).
        status["failed"] = summary["failed"]
        status["emailsFound"] = summary["emailsFound"]
        status["phonesFound"] = summary["phonesFound"]
        status["domainStats"] = summary["domainStats"]
        status["elapsedSeconds"] = int(time.monotonic() - started)
        status["estimatedSecondsRemaining"] = 0
        status["stage"] = "Indexing scraped sites as documents…"
        status["progress"] = 90
        _save_state(batch_id, status)

        indexed = await _index_rows(batch_id, status, rows, public)

        status["status"] = "done"
        status["stage"] = "Done"
        status["progress"] = 100
        status["endedAt"] = _now_iso()
        try:
            store.update_run(
                batch_id,
                status="done",
                stage="Done",
                progress=100,
                result=status,
                result_summary=(
                    f"{status['succeeded']}/{status['total']} sites scraped — "
                    f"{status['emailsFound']} emails, {status['phonesFound']} phones, "
                    f"{indexed} indexed as documents"
                ),
            )
        except Exception:
            logger.debug("Batch finalize save failed for %s", batch_id, exc_info=True)
    except TimeoutError as exc:
        # Index whatever already scraped before failing: a batch
        # that hit the deadline must not discard the sites it did
        # finish — those become documents, failed rows stay failed.
        if latest_rows:
            public = [
                {k: v for k, v in r.items() if k != "_doc_text"}
                for r in latest_rows
            ]
            status["results"] = base_results + public
            summary = _summarize_results(status["results"])
            status["completed"] = len(status["results"])
            status["succeeded"] = summary["succeeded"]
            status["failed"] = summary["failed"]
            status["emailsFound"] = summary["emailsFound"]
            status["phonesFound"] = summary["phonesFound"]
            status["domainStats"] = summary["domainStats"]
            status["stage"] = "Indexing scraped sites as documents…"
            status["progress"] = 90
            _save_state(batch_id, status)
            await _index_rows(batch_id, status, latest_rows, public)
        _fail_batch(batch_id, status, str(exc), started)
    except RuntimeError as exc:
        _fail_batch(batch_id, status, str(exc), started)
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Batch %s failed: %s", batch_id, exc, exc_info=True)
        _fail_batch(
            batch_id,
            status,
            "The batch scrape failed unexpectedly. Please try again.",
            started,
        )
    finally:
        _active_batches.discard(batch_id)
        # Free the service for the next waiting batch, if any.
        _drain_batch_queue()


def _fail_batch(batch_id: str, status: Dict[str, Any], message: str, started: float) -> None:
    """Mark a batch failed, keeping whatever rows were collected."""
    status["status"] = "error"
    status["stage"] = "Failed"
    status["error"] = message
    status["endedAt"] = _now_iso()
    status["elapsedSeconds"] = int(time.monotonic() - started)
    status["estimatedSecondsRemaining"] = 0
    for row in status.get("results", []):
        row.pop("_doc_text", None)
    try:
        store.update_run(
            batch_id,
            status="error",
            stage="Failed",
            error=message,
            result=status,
        )
    except Exception:
        logger.debug("Batch fail save failed for %s", batch_id, exc_info=True)


# --- Exports ------------------------------------------------------------
# Same columns as the tool's convertToCSV (server.js), in its order,
# so a DocuMind export is interchangeable with the tool's own.

def _row_for_export(result: Dict[str, Any]) -> Dict[str, str]:
    details = result.get("details") or {}
    social = details.get("socialMedia") or {}
    person_names = details.get("personNames") or []
    names = []
    for p in person_names:
        if isinstance(p, dict):
            names.append(p.get("fullName") or "")
        elif p:
            names.append(str(p))
    return {
        "url": result.get("url") or "",
        "domain": _domain_of(result.get("url") or ""),
        "title": details.get("name") or "",
        "metaDescription": details.get("description") or "",
        "personalNumber": details.get("personalNumber") or "",
        "primaryEmail": details.get("primaryEmail") or "",
        "primaryPhone": details.get("primaryPhone") or "",
        "address": details.get("address") or "",
        "businessHours": details.get("businessHours") or "",
        "facebook": (social.get("facebook") or [""])[0],
        "twitter": (social.get("twitter") or [""])[0],
        "linkedin": (social.get("linkedin") or [""])[0],
        "instagram": (social.get("instagram") or [""])[0],
        "youtube": (social.get("youtube") or [""])[0],
        "whatsapp": (social.get("whatsapp") or [""])[0],
        "telegram": (social.get("telegram") or [""])[0],
        "allEmails": "; ".join(details.get("emails") or []),
        "allPhones": "; ".join(details.get("phones") or []),
        "allPersonNames": "; ".join(n for n in names if n),
        "success": "true" if result.get("success") else "false",
        "error": result.get("error") or "",
        "processingTime": (
            f"{(result.get('timingsMs') or 0) / 1000:.2f}s"
            if result.get("timingsMs")
            else ""
        ),
    }


def batch_to_csv(results: List[Dict[str, Any]]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for result in results:
        writer.writerow(_row_for_export(result))
    return out.getvalue()


def batch_to_json(results: List[Dict[str, Any]]) -> str:
    return json.dumps(results, indent=2, ensure_ascii=False)


def batch_to_excel(results: List[Dict[str, Any]]) -> bytes:
    """Same columns as the CSV, as a .xlsx. The tool's own
    /export route only serves JSON/CSV, so DocuMind generates
    the Excel file itself (openpyxl)."""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Results"
    ws.append(CSV_COLUMNS)
    for result in results:
        row = _row_for_export(result)
        ws.append([row.get(col, "") for col in CSV_COLUMNS])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
