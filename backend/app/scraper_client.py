"""Client for Saad's website-scraper service (Node + Puppeteer).

DocuMind does NOT scrape pages itself: the "Add from URL" feature
calls the scraper service — Saad's own tool, running as its own
Render web service from SAADALIHAMID/scrapax_tool — over HTTP.
This module only validates the user's URL, calls the service's
single-URL endpoint (POST /test-url), and maps its extracted
details into a DocuMind document that the existing ingestion +
Doc Q&A pipeline can use.

The batch Scraper section (PR #20) uses the same service's batch
endpoints instead: POST /start-scrape starts the tool's own
multi-worker run, GET /status polls it, GET /results returns one
result per URL. Every field the tool returns is carried through —
see map_scraper_data / map_batch_result.

The service's /test-url contract (server.js):
  POST {url} -> { result: { success, data, error? } }
  data: { title, url, metaDescription, websiteInfo, logoUrl,
          emails[], primaryEmail, phones[], primaryPhone,
          personNames[], personalNumber, socialMedia,
          businessHours, address, description, socialLinks, ... }
Only the error *message* is ever surfaced — the service also
returns an error stack, which must never reach the UI.

KNOWN TOOL QUIRK (verified live 10 Dec 2026, tkxel.com):
on the single-URL /test-url path the tool passes its
config.scrapeSelectors into extractPageData, and the custom-
selector step overwrites data.emails / data.phones with null
(the "emails"/"phones" selectors are regexes, not CSS selectors,
so querySelector throws and the value becomes null). The real
values still survive as primaryEmail / primaryPhone, and the
BATCH path (workers) never passes selectors, so batch results
carry real emails[] / phones[] lists. DocuMind maps whatever
the service returned, verbatim — it does not invent the lists
back from the primary values.
"""

import ipaddress
import re
import socket
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from app.config import settings
from app.schemas import ScraperPerson, ScraperSocialMedia, WebsiteDetails

# The scraper launches a fresh headless browser per URL and retries
# internally (up to 3x, 60 s navigation timeout), so give it room —
# but stay under Render's ~100 s proxy limit for the DocuMind call.
SCRAPER_TIMEOUT_SECONDS = 70.0
# Batch control calls are quick (start/status/results are all small
# JSON); the long wait happens between polls, not inside one call.
SCRAPER_BATCH_CALL_TIMEOUT_SECONDS = 30.0
MAX_DOCUMENT_CHARS = 50_000

# The tool's social platforms, in the order its UI lists them.
SOCIAL_PLATFORMS = (
    "facebook",
    "twitter",
    "linkedin",
    "instagram",
    "youtube",
    "pinterest",
    "whatsapp",
    "telegram",
    "tiktok",
    "snapchat",
    "reddit",
    "medium",
    "github",
    "tumblr",
    "vimeo",
)


class WebsiteScrapeError(ValueError):
    """The URL itself is invalid or not allowed (400)."""


class ScraperNotConfiguredError(RuntimeError):
    """SCRAPER_SERVICE_URL is not set (503)."""


class ScraperServiceError(RuntimeError):
    """The scraper service failed or could not be reached (502)."""


class ScraperBusyError(RuntimeError):
    """The scraper service is already running a batch (409)."""


def validate_url(raw_url: str) -> str:
    """Normalize and vet a user-supplied URL.

    A bare domain is fine — "tkxel.com", "tkxel.com/about" and
    "example.com:8080" all become https:// URLs. The UI placeholder
    used to show full https:// URLs, so users assumed the scheme
    was required; it never was, but the port case really was broken
    (urlparse read "example.com" as the scheme and rejected it).
    Returns the normalized URL. Raises WebsiteScrapeError for
    anything that is not a public http(s) address.
    """
    if not raw_url or not raw_url.strip():
        raise WebsiteScrapeError("Please paste a website URL.")
    url = raw_url.strip()
    if any(ch.isspace() for ch in url):
        raise WebsiteScrapeError(
            "That address has spaces in it — paste one website per line."
        )
    # Add the scheme FIRST when none is present: urlparse would
    # otherwise read the host of "example.com:8080" as the scheme
    # ("example.com") and reject a perfectly good bare domain.
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise WebsiteScrapeError("Only http:// and https:// URLs are supported.")
    if parsed.username or parsed.password:
        raise WebsiteScrapeError("URLs with embedded credentials are not allowed.")
    host = parsed.hostname
    if not host:
        raise WebsiteScrapeError("That URL has no hostname.")
    try:
        is_ip = ipaddress.ip_address(host) is not None
    except ValueError:
        is_ip = False
    if "." not in host and not is_ip:
        raise WebsiteScrapeError(
            "That doesn't look like a website address — "
            "try the full domain, e.g. tkxel.com."
        )
    if host.lower() == "localhost":
        raise WebsiteScrapeError("Local addresses are not allowed.")
    try:
        port = parsed.port or 443
    except ValueError:
        raise WebsiteScrapeError("That URL has an invalid port.")

    # SSRF guard: resolve the host and refuse non-public addresses.
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise WebsiteScrapeError(f"Could not resolve the host '{host}'.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise WebsiteScrapeError("That address is not a public website.")
    # Canonical form: lowercase host (paths stay as typed), so
    # "TKXEL.COM" and "tkxel.com" dedupe to the same URL.
    netloc = host.lower()
    if ":" in netloc:
        netloc = f"[{netloc}]"
    if parsed.port:
        netloc += f":{parsed.port}"
    return parsed._replace(netloc=netloc).geturl()


def find_website_doc(url: str) -> Optional[Dict[str, Any]]:
    """Already-indexed website document for ``url`` — or None.

    URL-based dedupe (PR #26): the URL is normalized with
    ``validate_url`` first, then matched against the ``source_url``
    recorded when a site was indexed. A site scraped once returns
    the same doc instantly — no Puppeteer run, no re-embedding.
    Content-hash dedupe alone misses when a site's text differs
    slightly run to run (the known duplicate-docs issue); the URL
    is stable across runs, so this is the check that actually
    stops re-scraping. Returns the get_all_documents() dict
    (doc_id, filename, source_url, ...). Never raises: an
    unresolvable URL or a store error is a miss, not a failure.
    """
    try:
        normalized = validate_url(url)
    except WebsiteScrapeError:
        return None
    # Local import: vectorstore must never import scraper_client.
    from app.vectorstore import vector_store

    try:
        docs = vector_store.get_all_documents()
    except Exception:
        return None
    for doc in docs or []:
        if doc.get("source_type") == "website" and (
            doc.get("source_url") or ""
        ) == normalized:
            return doc
    return None


def _clean_str_list(values, limit: int = 10) -> List[str]:
    cleaned: List[str] = []
    for value in values or []:
        text = str(value).strip()
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def _clean_person(value) -> Optional[ScraperPerson]:
    """Normalize one person entry. The tool returns objects
    {fullName, firstName, middleName, lastName, title, source,
    imageUrl}; older fixtures pass plain strings, treated as a
    full name."""
    if isinstance(value, dict):
        full = str(value.get("fullName") or "").strip()
        if not full:
            return None
        return ScraperPerson(
            fullName=full,
            firstName=str(value.get("firstName") or "").strip(),
            middleName=str(value.get("middleName") or "").strip(),
            lastName=str(value.get("lastName") or "").strip(),
            title=str(value.get("title") or "").strip(),
            source=str(value.get("source") or "").strip(),
            imageUrl=str(value.get("imageUrl") or "").strip(),
        )
    text = str(value or "").strip()
    if not text:
        return None
    parts = text.split()
    return ScraperPerson(
        fullName=text,
        firstName=parts[0] if parts else "",
        lastName=parts[-1] if len(parts) > 1 else "",
    )


def _clean_people(values, limit: int = 20) -> List[ScraperPerson]:
    people: List[ScraperPerson] = []
    for value in values or []:
        person = _clean_person(value)
        if person is not None:
            people.append(person)
        if len(people) >= limit:
            break
    return people


def _clean_social_media(value) -> ScraperSocialMedia:
    """Normalize the tool's socialMedia object: a list of URLs per
    platform plus allSocial [{platform, url}]. Tolerates a single
    string per platform (older fixtures)."""
    social = ScraperSocialMedia()
    if not isinstance(value, dict):
        return social
    for platform in SOCIAL_PLATFORMS:
        raw = value.get(platform)
        if isinstance(raw, list):
            links = _clean_str_list(raw, limit=20)
        elif raw:
            links = [str(raw).strip()]
        else:
            links = []
        setattr(social, platform, links)
    all_social = []
    for entry in value.get("allSocial") or []:
        if isinstance(entry, dict):
            platform = str(entry.get("platform") or "").strip()
            link = str(entry.get("url") or "").strip()
            if platform and link:
                all_social.append({"platform": platform, "url": link})
        elif entry:
            all_social.append({"platform": "", "url": str(entry).strip()})
    social.allSocial = all_social[:50]
    return social


def _error_message_only(error) -> str:
    """The service's error carries a stack too — surface the message
    only, capped, so no trace ever reaches the UI."""
    if isinstance(error, dict):
        message = error.get("message", "") or ""
    else:
        message = str(error or "")
    return message.strip()[:300]


def map_scraper_data(data: dict, url: str) -> Tuple[WebsiteDetails, str]:
    """Map the scraper service's `data` object to details + doc text.

    Every field the tool returns is carried through — title, meta
    description, websiteInfo/about, logo, emails + primary email,
    phones + primary phone, person names, personal number, social
    media (all platforms), business hours, address, the custom-
    selector description/socialLinks, and timings. Nothing is
    silently dropped; a field the service returned as null/empty
    stays empty in the details (see the module docstring for why
    emails/phones are null on the single-URL path).

    Raises ScraperServiceError when the service returned an error
    payload instead of page data.
    """
    if not isinstance(data, dict):
        raise ScraperServiceError("The scraper returned an unexpected response.")
    if data.get("error"):
        # Never forward the service's stack trace — message only.
        raise ScraperServiceError(_error_message_only(data["error"]) or "The scraper returned an error.")

    name = (data.get("title") or "").strip() or (urlparse(url).hostname or url)
    description = (data.get("metaDescription") or "").strip()
    emails = _clean_str_list(data.get("emails"))
    phones = _clean_str_list(data.get("phones"))
    about = (data.get("websiteInfo") or "").strip()
    address = (data.get("address") or "").strip()
    hours = (data.get("businessHours") or "").strip()
    people = _clean_people(data.get("personNames"))
    social = _clean_social_media(data.get("socialMedia"))

    timings = data.get("timings") or {}
    timings_ms = None
    if isinstance(timings, dict) and timings.get("total") is not None:
        try:
            timings_ms = int(timings["total"])
        except (TypeError, ValueError):
            timings_ms = None

    details = WebsiteDetails(
        url=url,
        name=name,
        description=description,
        emails=emails,
        phones=phones,
        headings=[],
        primaryEmail=(data.get("primaryEmail") or "").strip(),
        primaryPhone=(data.get("primaryPhone") or "").strip(),
        logoUrl=(data.get("logoUrl") or None),
        websiteInfo=about,
        address=address,
        businessHours=hours,
        personalNumber=(data.get("personalNumber") or "").strip(),
        personNames=people,
        socialMedia=social,
        selectorDescription=(data.get("description") or "").strip()
        if isinstance(data.get("description"), str)
        else "",
        socialLinks=(data.get("socialLinks") or "").strip()
        if isinstance(data.get("socialLinks"), str)
        else "",
        successfulUrl=(data.get("url") or "").strip(),
        timingsMs=timings_ms,
    )

    lines = [
        f"Website: {url}",
        f"Site name: {name}",
    ]
    if description:
        lines.append(f"Description: {description}")
    if emails:
        lines.append("Email addresses: " + ", ".join(emails))
    if details.primaryEmail and details.primaryEmail not in emails:
        lines.append(f"Primary email: {details.primaryEmail}")
    if phones:
        lines.append("Phone numbers: " + ", ".join(phones))
    if details.primaryPhone and details.primaryPhone not in phones:
        lines.append(f"Primary phone: {details.primaryPhone}")
    if details.personalNumber:
        lines.append(f"Personal numbers: {details.personalNumber}")
    if address:
        lines.append(f"Address: {address}")
    if hours:
        lines.append(f"Business hours: {hours}")
    if people:
        lines.append(
            "People: "
            + "; ".join(
                f"{p.fullName}" + (f" ({p.title})" if p.title else "")
                for p in people
            )
        )
    social_lines = []
    for platform in SOCIAL_PLATFORMS:
        links = getattr(social, platform)
        if links:
            social_lines.append(f"{platform}: {', '.join(links)}")
    if social_lines:
        lines.append("Social media: " + "; ".join(social_lines))
    if about:
        lines.append("")
        lines.append(about)
    text = "\n".join(lines).strip()[:MAX_DOCUMENT_CHARS]
    return details, text


def map_batch_result(result: dict) -> Tuple[dict, Optional[WebsiteDetails], str]:
    """Map one raw batch result from the service's GET /results into
    (envelope, details, doc_text).

    The envelope keeps the tool's own shape: url, success,
    successfulUrl, timings, startTime/endTime, and the error
    message only (never the stack). A failed result has details
    None and an empty doc text; a successful one maps through
    map_scraper_data so every field is carried through.
    """
    url = str(result.get("url") or "")
    success = bool(result.get("success"))
    envelope = {
        "url": url,
        "success": success,
        "successfulUrl": str(result.get("successfulUrl") or ""),
        "startTime": result.get("startTime"),
        "endTime": result.get("endTime"),
    }
    timings = result.get("timings") or {}
    if isinstance(timings, dict) and timings.get("total") is not None:
        try:
            envelope["timingsMs"] = int(timings["total"])
        except (TypeError, ValueError):
            envelope["timingsMs"] = None
    else:
        envelope["timingsMs"] = None
    if not success:
        envelope["error"] = _error_message_only(
            result.get("error")
        ) or "The scraper could not read that website."
        return envelope, None, ""
    data = result.get("data") or {}
    try:
        details, text = map_scraper_data(data, url)
    except ScraperServiceError as exc:
        envelope["success"] = False
        envelope["error"] = str(exc)[:300]
        return envelope, None, ""
    details.timingsMs = envelope["timingsMs"]
    return envelope, details, text


async def scrape_website(url: str) -> Tuple[WebsiteDetails, str]:
    """Scrape one public URL through the scraper service.

    Returns (details, document_text). Raises:
    - ScraperNotConfiguredError when SCRAPER_SERVICE_URL is unset.
    - ScraperServiceError when the service fails, times out, or the
      page yielded no usable content.
    """
    base = (settings.SCRAPER_SERVICE_URL or "").strip().rstrip("/")
    if not base:
        raise ScraperNotConfiguredError(
            "The website scraper service is not connected yet. "
            "Set SCRAPER_SERVICE_URL on the backend to the scraper "
            "service's URL."
        )
    try:
        async with httpx.AsyncClient(timeout=SCRAPER_TIMEOUT_SECONDS) as client:
            response = await client.post(f"{base}/test-url", json={"url": url})
    except httpx.TimeoutException:
        raise ScraperServiceError(
            "The scraper service took too long to read that website. "
            "Please try again."
        ) from None
    except httpx.HTTPError:
        raise ScraperServiceError(
            "Could not reach the website scraper service. "
            "It may be starting up — please try again in a minute."
        ) from None
    if response.status_code != 200:
        raise ScraperServiceError(
            f"The scraper service returned HTTP {response.status_code}."
        )
    try:
        payload = response.json()
    except ValueError:
        raise ScraperServiceError(
            "The scraper service returned an unreadable response."
        ) from None
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict):
        raise ScraperServiceError(
            "The scraper service returned an unexpected response."
        )
    if not result.get("success"):
        err = result.get("error") or {}
        message = err.get("message", "") if isinstance(err, dict) else str(err)
        raise ScraperServiceError(
            (message.strip() or "The scraper could not read that website.")[:300]
        )
    details, text = map_scraper_data(result.get("data") or {}, url)
    if not text.strip():
        raise ScraperServiceError(
            "The scraper could not extract readable content from that page."
        )
    return details, text


# --- Batch endpoints (Scraper Agents section) ---------------------------
# The tool's own batch flow (server.js): POST /start-scrape starts
# its multi-worker run and returns immediately; GET /status polls
# it; GET /results returns one result per URL. The service keeps a
# single global batch — a second /start-scrape while one runs
# answers 400 "Scraping is already in progress".

def _scraper_base_url() -> str:
    base = (settings.SCRAPER_SERVICE_URL or "").strip().rstrip("/")
    if not base:
        raise ScraperNotConfiguredError(
            "The website scraper service is not connected yet. "
            "Set SCRAPER_SERVICE_URL on the backend to the scraper "
            "service's URL."
        )
    return base


async def _scraper_json(method: str, path: str, payload: Optional[Dict] = None) -> Dict:
    """One JSON call to the scraper service. Maps transport errors
    to ScraperServiceError; leaves HTTP status handling to the
    caller for the endpoints that distinguish statuses."""
    base = _scraper_base_url()
    try:
        async with httpx.AsyncClient(timeout=SCRAPER_BATCH_CALL_TIMEOUT_SECONDS) as client:
            if method == "POST":
                response = await client.post(f"{base}{path}", json=payload or {})
            else:
                response = await client.get(f"{base}{path}")
    except httpx.TimeoutException:
        raise ScraperServiceError(
            "The scraper service took too long to respond. "
            "It may be starting up — please try again in a minute."
        ) from None
    except httpx.HTTPError:
        raise ScraperServiceError(
            "Could not reach the website scraper service. "
            "It may be starting up — please try again in a minute."
        ) from None
    try:
        data = response.json()
    except ValueError:
        raise ScraperServiceError(
            "The scraper service returned an unreadable response."
        ) from None
    if not isinstance(data, dict):
        raise ScraperServiceError(
            "The scraper service returned an unexpected response."
        )
    return {"status_code": response.status_code, "data": data}


async def start_batch_on_service(urls: List[str], worker_count: int) -> Dict:
    """Start the tool's batch run. Returns its start reply
    {status, total, workers, estimatedTime}. Raises ScraperBusyError
    when the service is already running a batch."""
    reply = await _scraper_json(
        "POST", "/start-scrape", {"urls": urls, "workerCount": worker_count}
    )
    if reply["status_code"] == 400:
        message = str(reply["data"].get("error") or "")
        if "already in progress" in message.lower():
            raise ScraperBusyError(
                "Another scrape is already running on the scraper "
                "service. Please wait for it to finish, then try again."
            )
        raise ScraperServiceError(message[:300] or "The scraper service refused the batch.")
    if reply["status_code"] != 200:
        raise ScraperServiceError(
            f"The scraper service returned HTTP {reply['status_code']}."
        )
    return reply["data"]


async def get_batch_status_on_service() -> Dict:
    """GET /status — the tool's live batch state."""
    reply = await _scraper_json("GET", "/status")
    if reply["status_code"] != 200:
        raise ScraperServiceError(
            f"The scraper service returned HTTP {reply['status_code']}."
        )
    return reply["data"]


async def get_batch_results_on_service() -> List[Dict]:
    """GET /results — one raw result per URL of the last batch."""
    reply = await _scraper_json("GET", "/results")
    if reply["status_code"] != 200:
        raise ScraperServiceError(
            f"The scraper service returned HTTP {reply['status_code']}."
        )
    results = reply["data"].get("results")
    if not isinstance(results, list):
        raise ScraperServiceError(
            "The scraper service returned an unexpected response."
        )
    return results


async def get_system_info_on_service() -> Dict:
    """GET /system-info — cpuCount/platform/arch/totalMemory, used
    by the UI to size the worker-count input like the tool does."""
    reply = await _scraper_json("GET", "/system-info")
    if reply["status_code"] != 200:
        raise ScraperServiceError(
            f"The scraper service returned HTTP {reply['status_code']}."
        )
    return reply["data"]
