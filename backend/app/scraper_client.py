"""Client for Saad's website-scraper service (Node + Puppeteer).

DocuMind does NOT scrape pages itself: the "Add from URL" feature
calls the scraper service — Saad's own tool, running as its own
Render web service from SAADALIHAMID/website-scraper — over HTTP.
This module only validates the user's URL, calls the service's
single-URL endpoint (POST /test-url), and maps its extracted
details (name, description, emails, phones, about text) into a
DocuMind document that the existing ingestion + Doc Q&A pipeline
can use.

The service's /test-url contract (server.js):
  POST {url} -> { result: { success, data, error? } }
  data: { title, url, metaDescription, websiteInfo, logoUrl,
          emails[], primaryEmail, phones[], primaryPhone,
          personNames[], personalNumber, socialMedia,
          businessHours, address, ... }
Only the error *message* is ever surfaced — the service also
returns an error stack, which must never reach the UI.
"""

import ipaddress
import re
import socket
from typing import List, Tuple
from urllib.parse import urlparse

import httpx

from app.config import settings
from app.schemas import WebsiteDetails

# The scraper launches a fresh headless browser per URL and retries
# internally (up to 3x, 60 s navigation timeout), so give it room —
# but stay under Render's ~100 s proxy limit for the DocuMind call.
SCRAPER_TIMEOUT_SECONDS = 70.0
MAX_DOCUMENT_CHARS = 50_000


class WebsiteScrapeError(ValueError):
    """The URL itself is invalid or not allowed (400)."""


class ScraperNotConfiguredError(RuntimeError):
    """SCRAPER_SERVICE_URL is not set (503)."""


class ScraperServiceError(RuntimeError):
    """The scraper service failed or could not be reached (502)."""


def validate_url(raw_url: str) -> str:
    """Normalize and vet a user-supplied URL.

    Returns the normalized URL. Raises WebsiteScrapeError for anything
    that is not a public http(s) address.
    """
    if not raw_url or not raw_url.strip():
        raise WebsiteScrapeError("Please paste a website URL.")
    url = raw_url.strip()
    first = urlparse(url)
    if first.scheme and first.scheme not in ("http", "https"):
        raise WebsiteScrapeError("Only http:// and https:// URLs are supported.")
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
    return url


def _clean_str_list(values, limit: int = 10) -> List[str]:
    cleaned: List[str] = []
    for value in values or []:
        text = str(value).strip()
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def map_scraper_data(data: dict, url: str) -> Tuple[WebsiteDetails, str]:
    """Map the scraper service's `data` object to details + doc text.

    Raises ScraperServiceError when the service returned an error
    payload instead of page data.
    """
    if not isinstance(data, dict):
        raise ScraperServiceError("The scraper returned an unexpected response.")
    if data.get("error"):
        # Never forward the service's stack trace — message only.
        raise ScraperServiceError(str(data["error"])[:300])

    name = (data.get("title") or "").strip() or (urlparse(url).hostname or url)
    description = (data.get("metaDescription") or "").strip()
    emails = _clean_str_list(data.get("emails"))
    phones = _clean_str_list(data.get("phones"))
    about = (data.get("websiteInfo") or "").strip()
    address = (data.get("address") or "").strip()
    hours = (data.get("businessHours") or "").strip()
    people = _clean_str_list(data.get("personNames"), limit=10)

    details = WebsiteDetails(
        url=url,
        name=name,
        description=description,
        emails=emails,
        phones=phones,
        headings=[],
    )

    lines = [
        f"Website: {url}",
        f"Site name: {name}",
    ]
    if description:
        lines.append(f"Description: {description}")
    if emails:
        lines.append("Email addresses: " + ", ".join(emails))
    if phones:
        lines.append("Phone numbers: " + ", ".join(phones))
    if address:
        lines.append(f"Address: {address}")
    if hours:
        lines.append(f"Business hours: {hours}")
    if people:
        lines.append("People: " + "; ".join(people))
    if about:
        lines.append("")
        lines.append(about)
    text = "\n".join(lines).strip()[:MAX_DOCUMENT_CHARS]
    return details, text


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
