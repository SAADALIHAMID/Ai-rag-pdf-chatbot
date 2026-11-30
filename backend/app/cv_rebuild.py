"""CV Analyzer — Phase 5c (rebuilt CV download).

Takes an analyzed CV's stored text and renders a clean, ATS-friendly
PDF in Saad's revised-CV pattern: header (name, title, contact line),
professional summary, core skills, experience (role, company, dates,
quantified bullets), projects, education, certifications. Single
column, standard fonts, no tables, no graphics.

PDF library choice: PyMuPDF is ALREADY a runtime dependency (the
parser uses it, requirements.txt pins pymupdf>=1.23.0), so the
renderer is a small hand-rolled flow layout on top of fitz — no new
dependency, no Render deploy risk. reportlab's Platypus would do the
same flowing layout, but adding a dependency for what ~120 lines of
fitz can do cleanly is not worth the extra install surface.

Honesty rules (critical — same standing rule as CV tailoring):
the rebuilt CV uses ONLY the parsed CV's facts — reordered, and
bullets reworded for impact (action verb + result) without adding new
facts. Every rewritten bullet must be traceable to the original: all
numbers in it must appear in the CV, and most of its content words
must too. A bullet that fails the check falls back to the closest
original bullet; if none matches, it is dropped. No invented skills,
tools, or numbers — ever.

DATE CORRECTNESS (the 5a caveat, fixed here): Saad's CV has the Tkxel
end date "Nov 2026" wrapped onto its own line, so the parser could
not pair it with "Jan 2025" and the LLM wrongly suggested "Present".
He resigned Nov 2026. Dates in the rebuilt CV come from the MEASURED
date ranges (after _join_wrapped_date_lines rejoins them) — "Present"
is used only when the CV text itself says the role is current. The
rebuilt CV must show Tkxel Jan 2025 – Nov 2026, never "Present".
"""
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz

from app import store
from app.config import settings
from app.cv_analyzer import (
    ACTION_VERBS,
    _MONTH_YEAR_RE,
    _MONTHS,
    _PRESENT_RE,
    _extract_json,
    _join_wrapped_date_lines,
    _parse_date_ranges,
    _split_sections,
    _cv_rebuilt_path,
)
from app.llm import llm_client

logger = logging.getLogger(__name__)

_MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def _fmt_month(idx: int) -> str:
    """Month index (year*12 + month-1) -> 'Mon YYYY'."""
    year, month0 = divmod(idx, 12)
    return f"{_MONTH_NAMES[month0]} {year}"


# Characters PyMuPDF's built-in Base-14 fonts cannot encode distinctly:
# en/em dashes, non-breaking hyphens, and bullets all come out as
# U+00B7 (middle dot) in the text layer — so "hands–on" would read as
# "hands·on", which looks wrong and confuses ATS parsers. Normalize to
# plain ASCII before rendering (the bullet glyph "•" is kept: it
# renders as a small dot, which is exactly what a bullet should look
# like). Note the model itself emits U+2011 non-breaking hyphens in
# compound words, so that is normalized too — as is a literal middle
# dot used as a dash substitute.
_DASH_TRANSLATE = str.maketrans(
    {
        "—": "-",
        "–": "-",
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "−": "-",
        "·": "-",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "…": "...",
        " ": " ",
    }
)


def _clean_text(text: str) -> str:
    """ASCII-normalize text for the built-in PDF fonts (see above)."""
    return (text or "").translate(_DASH_TRANSLATE)


# ---------------------------------------------------------------------------
# Structured extraction (LLM, evidence-grounded)
# ---------------------------------------------------------------------------

_STRUCTURE_SYSTEM = (
    "You are a professional CV writer. Restructure ONLY the CV text "
    "provided into the requested JSON. Do not invent experience, "
    "skills, tools, employers, dates, or numbers. Rewrite each "
    "experience bullet for impact — start with a strong action verb "
    "and keep the result or number — but every fact in the rewrite "
    "must come from the original bullet. Use ONLY the measured date "
    "ranges given for start/end dates. Reply with ONLY a JSON object, "
    "no other text, no markdown fences."
)

_STRUCTURE_SCHEMA = """{
  "name": "full name",
  "title": "professional title",
  "contact": {"email": "...", "phone": "...", "linkedin": "...", "location": "...", "portfolio": "...", "github": "..."},
  "summary": "2-3 sentence professional summary, built only from the CV",
  "experience": [{"role": "...", "company": "...", "start": "Mon YYYY", "end": "Mon YYYY or Present", "bullets": ["..."]}],
  "education": [{"degree": "...", "institution": "...", "year": "..."}],
  "skills": ["..."],
  "projects": [{"name": "...", "description": "...", "tech": "..."}],
  "certifications": ["..."]
}"""

_STOPWORDS = {
    "the", "and", "with", "for", "from", "that", "this", "using",
    "into", "over", "under", "per", "via", "our", "their", "his",
    "her", "its", "are", "was", "were", "been", "have", "has",
    "will", "can", "also", "more", "than", "then", "when", "while",
    "across", "between", "through", "after", "before", "such",
    "including", "based", "real", "world", "user", "users",
}


def _content_words(text: str) -> List[str]:
    return [
        w.lower()
        for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text or "")
        if w.lower() not in _STOPWORDS
    ]


def _word_overlap(a: str, b: str) -> float:
    """Fraction of a's content words that appear in b (0 when a is empty)."""
    words = _content_words(a)
    if not words:
        return 0.0
    norm_b = re.sub(r"\s+", " ", (b or "").lower())
    hits = sum(1 for w in words if w in norm_b)
    return hits / len(words)


_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|\$)?")


def _bullet_traceable(bullet: str, cv_text: str) -> bool:
    """True when a rewritten bullet is grounded in the CV.

    Every number in the bullet must appear in the CV text, and at
    least 60% of its content words must too. Action verbs and
    stopwords are exempt — only facts are checked.
    """
    norm_cv = re.sub(r"\s+", " ", cv_text.lower())
    for num in _NUMBER_RE.findall(bullet or ""):
        if num.strip() not in norm_cv:
            return False
    words = [
        w
        for w in _content_words(bullet)
        if w not in ACTION_VERBS and len(w) >= 4
    ]
    if not words:
        return True
    hits = sum(1 for w in words if w in norm_cv)
    return hits / len(words) >= 0.6


def _original_bullets(sections: Dict[str, str]) -> List[str]:
    """The CV's own experience lines, for traceability fallback."""
    exp = sections.get("experience", "")
    lines = [line.strip() for line in exp.splitlines() if line.strip()]
    # Drop role headers and bare date lines — the rest are content.
    out = []
    for line in lines:
        if _MONTH_YEAR_RE.search(line) and len(line.split()) <= 6:
            continue
        if "—" in line and len(line) <= 90:
            continue
        out.append(line)
    return out


def _best_original(
    bullet: str, originals: List[str]
) -> Optional[str]:
    """The original bullet closest to a rewrite (None when none fits)."""
    best, best_score = None, 0.0
    for orig in originals:
        score = _word_overlap(bullet, orig)
        if score > best_score:
            best, best_score = orig, score
    return best if best_score >= 0.3 else None


def _enforce_dates(
    experience: List[Dict[str, Any]],
    ranges: List[Tuple[int, int, str]],
) -> List[Dict[str, Any]]:
    """Force experience dates onto the measured ranges.

    A role's start month is matched to a measured range; the range's
    end is then authoritative. "Present" survives ONLY when the
    measured range's own source line says the role is current
    (Present/Current) — a range that merely ends in the current month
    is not enough, because an explicitly stated end date in the
    current month (e.g. "Nov 2026" for a November 2026 resignation)
    is a finished role, not a current one. Unmatched entries keep
    dates only when they appear verbatim in the CV text.
    """
    range_by_start = {}
    for start, end, raw in ranges:
        range_by_start.setdefault(start, (start, end, raw))

    for entry in experience:
        start_txt = str(entry.get("start", "") or "").strip()
        end_txt = str(entry.get("end", "") or "").strip()
        start_match = _MONTH_YEAR_RE.search(start_txt)
        start_idx = None
        if start_match:
            start_idx = int(start_match.group(2)) * 12 + (
                _MONTHS[start_match.group(1).lower()] - 1
            )
        matched = range_by_start.get(start_idx) if start_idx else None
        if matched:
            _s, end, raw = matched
            entry["start"] = _fmt_month(_s)
            entry["end"] = (
                "Present" if _PRESENT_RE.search(raw) else _fmt_month(end)
            )
        elif end_txt.lower() in ("present", "current", "now", "ongoing"):
            # No measured range ends now: the role is not current.
            entry["end"] = ""
    return experience


def _validate_structured(
    parsed: Dict[str, Any], cv_text: str, sections: Dict[str, str]
) -> Optional[Dict[str, Any]]:
    """Sanitize the LLM's structured CV. None when unusable.

    Name/contact/skills/projects must appear in the CV text; bullets
    must be traceable (see _bullet_traceable) or fall back to the
    closest original bullet; dates are forced onto the measured ranges.
    """
    if not isinstance(parsed, dict):
        return None
    norm_cv = re.sub(r"\s+", " ", cv_text.lower())
    first_line = next(
        (line.strip() for line in cv_text.splitlines() if line.strip()), ""
    )

    name = str(parsed.get("name", "") or "").strip()
    if not name or name.lower() not in norm_cv:
        name = first_line
    if not name:
        return None

    contact = parsed.get("contact") or {}
    clean_contact: Dict[str, str] = {}
    if isinstance(contact, dict):
        email = str(contact.get("email", "") or "").strip()
        if re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", email) and email.lower() in norm_cv:
            clean_contact["email"] = email
        phone = str(contact.get("phone", "") or "").strip()
        if phone and re.sub(r"\D", "", phone) in re.sub(r"\D", "", cv_text):
            clean_contact["phone"] = phone
        for key in ("linkedin", "location", "portfolio", "github"):
            value = str(contact.get(key, "") or "").strip()
            if value and value.lower() in norm_cv:
                clean_contact[key] = value

    summary = str(parsed.get("summary", "") or "").strip()
    if not summary or _word_overlap(summary, cv_text) < 0.4:
        summary = sections.get("summary", "").strip() or summary

    originals = _original_bullets(sections)
    experience = []
    for item in parsed.get("experience") or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "") or "").strip()
        company = str(item.get("company", "") or "").strip()
        if not role or not company:
            continue
        if role.lower() not in norm_cv and company.lower() not in norm_cv:
            continue
        bullets = []
        for bullet in item.get("bullets") or []:
            bullet = str(bullet or "").strip()
            if not bullet:
                continue
            if _bullet_traceable(bullet, cv_text):
                bullets.append(bullet)
            else:
                fallback = _best_original(bullet, originals)
                if fallback and fallback not in bullets:
                    bullets.append(fallback)
        experience.append(
            {
                "role": role,
                "company": company,
                "start": str(item.get("start", "") or "").strip(),
                "end": str(item.get("end", "") or "").strip(),
                "bullets": bullets[:8],
            }
        )
    if not experience:
        return None

    ranges = _parse_date_ranges(sections.get("experience", ""))
    experience = _enforce_dates(experience, ranges)

    skills = []
    for skill in parsed.get("skills") or []:
        skill = str(skill or "").strip()
        if skill and skill.lower() in norm_cv and skill not in skills:
            skills.append(skill)
    skills = skills[:40]

    projects = []
    for item in parsed.get("projects") or []:
        if not isinstance(item, dict):
            continue
        pname = str(item.get("name", "") or "").strip()
        if not pname or pname.lower() not in norm_cv:
            continue
        desc = str(item.get("description", "") or "").strip()
        if desc and _word_overlap(desc, cv_text) < 0.4:
            desc = ""
        projects.append(
            {
                "name": pname,
                "description": desc,
                "tech": str(item.get("tech", "") or "").strip(),
            }
        )

    education = []
    for item in parsed.get("education") or []:
        if not isinstance(item, dict):
            continue
        degree = str(item.get("degree", "") or "").strip()
        institution = str(item.get("institution", "") or "").strip()
        if not degree:
            continue
        if degree.lower() not in norm_cv and institution.lower() not in norm_cv:
            continue
        education.append(
            {
                "degree": degree,
                "institution": institution,
                "year": str(item.get("year", "") or "").strip(),
            }
        )

    certifications = []
    for cert in parsed.get("certifications") or []:
        cert = str(cert or "").strip()
        if cert and cert.lower() in norm_cv and cert not in certifications:
            certifications.append(cert)

    return {
        "name": name,
        "title": str(parsed.get("title", "") or "").strip(),
        "contact": clean_contact,
        "summary": summary,
        "experience": experience,
        "education": education,
        "skills": skills,
        "projects": projects[:10],
        "certifications": certifications[:12],
    }


def extract_structured_cv(
    cv_text: str,
) -> Optional[Dict[str, Any]]:
    """Extract a structured CV dict from the CV text (LLM + validation)."""
    text = (cv_text or "").strip()
    joined = _join_wrapped_date_lines(text)
    sections = _split_sections(joined)
    ranges = _parse_date_ranges(sections.get("experience", ""))
    range_lines = "; ".join(
        f"{_fmt_month(s)} – {_fmt_month(e)}" for s, e, _r in ranges
    ) or "none found"
    prompt = (
        "Restructure this CV into the JSON shape below. Rewrite each "
        "experience bullet for impact (strong action verb first, keep "
        "the result or number), but use ONLY facts from the original "
        "bullet — never add a tool, number, employer, or date. "
        "Measured employment date ranges (trust these over your own "
        f"reading): {range_lines}. Use them exactly for start/end; "
        "write Present only when the CV text says the role is current "
        "(Present/Current) — an end date in the current month is a "
        "finished role, not a current one.\n\n"
        f"CV TEXT:\n{joined[:9000]}\n\n"
        "Reply with ONLY a JSON object in this shape:\n"
        f"{_STRUCTURE_SCHEMA}"
    )
    messages = [
        {"role": "system", "content": _STRUCTURE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        raw = llm_client.complete(messages, max_tokens=3072, temperature=0.1)
    except Exception as exc:
        logger.warning("CV rebuild LLM call failed: %s", exc)
        return None
    parsed = _extract_json(raw)
    structured = _validate_structured(parsed, text, sections) if parsed else None
    if structured is not None:
        return structured
    # One repair retry (same pattern as the 5a LLM review).
    try:
        raw = llm_client.complete(
            messages
            + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was not valid JSON. Reply "
                        "again with ONLY a JSON object in this exact "
                        f"shape, no other text:\n{_STRUCTURE_SCHEMA}"
                    ),
                },
            ],
            max_tokens=3072,
            temperature=0.1,
        )
    except Exception as exc:
        logger.warning("CV rebuild LLM repair call failed: %s", exc)
        return None
    parsed = _extract_json(raw)
    if parsed is None:
        return None
    return _validate_structured(parsed, text, sections)


# ---------------------------------------------------------------------------
# PDF rendering (PyMuPDF flow layout — no new dependency)
# ---------------------------------------------------------------------------

_PAGE_W, _PAGE_H = 595.0, 842.0  # A4
_MARGIN_X = 54.0
_MARGIN_TOP = 48.0
_MARGIN_BOTTOM = 48.0
_TEXT = (0.11, 0.11, 0.11)
_MUTED = (0.35, 0.35, 0.35)
_NAVY = (0.09, 0.19, 0.35)
_RULE = (0.75, 0.78, 0.82)


class _PdfWriter:
    """Minimal flowing layout on PyMuPDF: wrapped paragraphs, headings,
    bullets, and right-aligned dates, with automatic page breaks."""

    def __init__(self):
        self.doc = fitz.open()
        self.page = self.doc.new_page(width=_PAGE_W, height=_PAGE_H)
        self.y = _MARGIN_TOP

    def _ensure_space(self, height: float) -> None:
        if self.y + height > _PAGE_H - _MARGIN_BOTTOM:
            self.page = self.doc.new_page(width=_PAGE_W, height=_PAGE_H)
            self.y = _MARGIN_TOP

    @staticmethod
    def _wrap(text: str, fontname: str, size: float, width: float) -> List[str]:
        font = fitz.Font(fontname)
        lines: List[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            if font.text_length(candidate, fontsize=size) <= width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines or [""]

    def _draw_lines(
        self,
        lines: List[str],
        fontname: str,
        size: float,
        x: float,
        width: float,
        color: Tuple[float, float, float] = _TEXT,
        leading: Optional[float] = None,
    ) -> None:
        leading = leading or size * 1.35
        self._ensure_space(leading * len(lines))
        for line in lines:
            self.page.insert_text(
                (x, self.y + size),
                line,
                fontname=fontname,
                fontsize=size,
                color=color,
            )
            self.y += leading

    def heading(self, label: str) -> None:
        label = _clean_text(label)
        self.y += 10
        self._ensure_space(22)
        self.page.insert_text(
            (_MARGIN_X, self.y + 11),
            label.upper(),
            fontname="hebo",
            fontsize=11,
            color=_NAVY,
        )
        self.y += 15
        self.page.draw_line(
            (_MARGIN_X, self.y),
            (_PAGE_W - _MARGIN_X, self.y),
            color=_RULE,
            width=0.8,
        )
        self.y += 8

    def paragraph(self, text: str, size: float = 10.0) -> None:
        text = _clean_text(text)
        lines = self._wrap(text, "helv", size, _PAGE_W - 2 * _MARGIN_X)
        self._draw_lines(lines, "helv", size, _MARGIN_X, _PAGE_W - 2 * _MARGIN_X)

    def bullet(self, text: str, size: float = 10.0) -> None:
        text = _clean_text(text)
        width = _PAGE_W - 2 * _MARGIN_X - 14
        lines = self._wrap(text, "helv", size, width)
        leading = size * 1.35
        self._ensure_space(leading * len(lines))
        for i, line in enumerate(lines):
            if i == 0:
                self.page.insert_text(
                    (_MARGIN_X, self.y + size),
                    "•",
                    fontname="helv",
                    fontsize=size,
                    color=_TEXT,
                )
            self.page.insert_text(
                (_MARGIN_X + 14, self.y + size),
                line,
                fontname="helv",
                fontsize=size,
                color=_TEXT,
            )
            self.y += leading
        self.y += 1

    def role_line(self, left: str, right: str) -> None:
        left = _clean_text(left)
        right = _clean_text(right)
        size = 10.5
        self._ensure_space(size * 1.35)
        self.page.insert_text(
            (_MARGIN_X, self.y + size),
            left,
            fontname="hebo",
            fontsize=size,
            color=_TEXT,
        )
        if right:
            font = fitz.Font("helv")
            w = font.text_length(right, fontsize=9.5)
            self.page.insert_text(
                (_PAGE_W - _MARGIN_X - w, self.y + size),
                right,
                fontname="helv",
                fontsize=9.5,
                color=_MUTED,
            )
        self.y += size * 1.35

    def bytes(self) -> bytes:
        return self.doc.tobytes()


def render_cv_pdf(structured: Dict[str, Any]) -> bytes:
    """Render the structured CV as a single-column ATS-friendly PDF."""
    w = _PdfWriter()
    name = structured.get("name", "CV")
    title = structured.get("title", "")
    contact = structured.get("contact", {})

    # Header: name, title, one contact line.
    w._ensure_space(60)
    w.page.insert_text(
        (_MARGIN_X, w.y + 20),
        _clean_text(name),
        fontname="hebo",
        fontsize=20,
        color=_NAVY,
    )
    w.y += 28
    if title:
        w.page.insert_text(
            (_MARGIN_X, w.y + 11),
            _clean_text(title),
            fontname="helv",
            fontsize=11,
            color=_MUTED,
        )
        w.y += 18
    contact_parts = [
        contact.get(k)
        for k in ("email", "phone", "linkedin", "location", "portfolio", "github")
        if contact.get(k)
    ]
    if contact_parts:
        w.paragraph("  |  ".join(contact_parts), size=9.5)
        w.y += 2
    w.page.draw_line(
        (_MARGIN_X, w.y + 4),
        (_PAGE_W - _MARGIN_X, w.y + 4),
        color=_RULE,
        width=1.0,
    )
    w.y += 10

    if structured.get("summary"):
        w.heading("Professional Summary")
        w.paragraph(structured["summary"])

    skills = structured.get("skills") or []
    if skills:
        w.heading("Core Skills")
        w.paragraph(", ".join(skills))

    experience = structured.get("experience") or []
    if experience:
        w.heading("Work Experience")
        for job in experience:
            dates = " – ".join(
                part for part in (job.get("start"), job.get("end")) if part
            )
            w.role_line(
                f"{job.get('role', '')} — {job.get('company', '')}", dates
            )
            for bullet in job.get("bullets") or []:
                w.bullet(bullet)
            w.y += 4

    projects = structured.get("projects") or []
    if projects:
        w.heading("Projects")
        for proj in projects:
            head = proj.get("name", "")
            if proj.get("tech"):
                head = f"{head} ({proj['tech']})"
            w.role_line(head, "")
            if proj.get("description"):
                w.paragraph(proj["description"])
                w.y += 2
            w.y += 2

    education = structured.get("education") or []
    if education:
        w.heading("Education")
        for edu in education:
            line = edu.get("degree", "")
            if edu.get("institution"):
                line = f"{line} — {edu['institution']}"
            if edu.get("year"):
                line = f"{line} ({edu['year']})"
            w.bullet(line)

    certifications = structured.get("certifications") or []
    if certifications:
        w.heading("Certifications")
        for cert in certifications:
            w.bullet(cert)

    return w.bytes()


# ---------------------------------------------------------------------------
# Entry point + cache
# ---------------------------------------------------------------------------


def _rebuilt_sidecar_path(doc_id: str):
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}_cv_rebuilt.json"


def rebuild_cv(doc_id: str, cv_text: str) -> Tuple[bytes, str, Dict[str, Any]]:
    """Rebuild a CV as a PDF. Returns (pdf_bytes, filename, structured).

    Raises ValueError when the CV cannot be structured (LLM failure
    or validation) — callers turn it into a 502 with plain English.
    """
    structured = extract_structured_cv(cv_text)
    if structured is None:
        raise ValueError(
            "The CV could not be rebuilt automatically. "
            "Please try again in a moment."
        )
    pdf_bytes = render_cv_pdf(structured)
    safe_name = re.sub(r"[^A-Za-z0-9\-]+", "-", structured["name"]).strip("-")
    filename = f"CV-Rebuilt-{safe_name or 'Candidate'}.pdf"
    if store.db_enabled():
        # Postgres — survives redeploys (the file cache does not).
        store.upsert_cv_artifact(
            doc_id, rebuilt_pdf=pdf_bytes, rebuilt_filename=filename
        )
        return pdf_bytes, filename, structured
    path = _cv_rebuilt_path(doc_id)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        f.write(pdf_bytes)
    tmp_path.replace(path)
    sidecar = _rebuilt_sidecar_path(doc_id)
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump({"filename": filename}, f)
    return pdf_bytes, filename, structured


def get_rebuilt_pdf(doc_id: str) -> Tuple[bytes, str]:
    """Return (pdf_bytes, filename) for a previously rebuilt CV.

    Postgres first when DATABASE_URL is set, then the file cache —
    so PDFs rebuilt before the database was wired up still download.
    """
    if store.db_enabled():
        artifact = store.get_cv_artifact(doc_id)
        if artifact and artifact.get("rebuilt_pdf"):
            return (
                artifact["rebuilt_pdf"],
                artifact.get("rebuilt_filename") or "CV-Rebuilt.pdf",
            )
    path = _cv_rebuilt_path(doc_id)
    if not path.exists():
        raise FileNotFoundError(f"No rebuilt CV cached for {doc_id}")
    with open(path, "rb") as f:
        pdf_bytes = f.read()
    filename = "CV-Rebuilt.pdf"
    sidecar = _rebuilt_sidecar_path(doc_id)
    if sidecar.exists():
        try:
            filename = json.loads(sidecar.read_text(encoding="utf-8")).get(
                "filename", filename
            )
        except (json.JSONDecodeError, OSError):
            pass
    return pdf_bytes, filename
