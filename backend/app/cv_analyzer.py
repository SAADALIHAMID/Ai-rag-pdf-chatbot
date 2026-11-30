"""CV Analyzer — Phase 5a (analysis report only).

Analyzes a CV's text (parsed from an uploaded PDF) and returns a
structured, professional report:

  * Deterministic checks (no LLM): section detection, contact
    completeness, word/page count, bullet quantification, date
    gaps/overlaps in experience, skills count, action-verb use.
  * An LLM review (Groq, JSON-only) for what cannot be measured:
    category scores, strengths with verbatim evidence, specific
    issues with suggestions, and the 3 highest-priority fixes.

Scoring formula (documented here so the number is never magic):

    deterministic_score  = weighted sum of the measured checks (0-100)
    llm_score            = mean of the 5 LLM category scores (0-100)
    overall_score        = round(0.4 * deterministic + 0.6 * llm)

The blend trusts measurement for what can be counted and the model
for judgement (clarity, impact, keyword fit) — but the LLM can never
outvote the measurements by more than its 60% share.

Honesty rules (same standing rule as CV tailoring elsewhere):
every strength and issue must quote the user's own CV text. Evidence
quotes are verified against the CV before they are kept — a quote
that does not appear in the CV is dropped, never repaired by
invention. No experience, tool, employer, or number is ever added.

If the LLM call fails or returns unusable JSON (after one repair
retry), the report falls back to deterministic-only: overall_score
and llm_score are null, llm_available is False, and a plain-English
note says so. The measured checks are still returned.

Scope: 5a is the analysis report. Job-description matching (5b) lives
in app/cv_jd_match.py and a rebuilt CV document (5c) in app/cv_rebuild.py.
This module also hosts the helpers they share: wrapped-date-line
joining (a date range split across lines must still parse), the stored
CV text, and total-experience-months from the parsed date ranges.
"""
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app import store
from app.config import settings
from app.llm import llm_client

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Section detection
# ---------------------------------------------------------------------------

# Canonical section -> heading spellings that may introduce it. A line is
# treated as a heading only if it is short and matches one of these
# (see _split_sections); body text that merely mentions "experience"
# is never mistaken for a heading.
SECTION_HEADINGS: Dict[str, List[str]] = {
    "contact": ["contact", "contact information", "contact details"],
    "summary": [
        "summary",
        "profile",
        "professional summary",
        "professional profile",
        "objective",
        "career objective",
        "about",
        "about me",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "work history",
        "career history",
        "professional background",
    ],
    "education": [
        "education",
        "academic background",
        "academic qualifications",
        "qualifications",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core skills",
        "key skills",
        "technologies",
        "tech stack",
        "tools & technologies",
        "tools and technologies",
    ],
    "projects": [
        "projects",
        "personal projects",
        "key projects",
        "selected projects",
        "portfolio",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "courses",
        "training",
        "certifications & courses",
        "certifications and courses",
    ],
}

_HEADING_LOOKUP = {
    alias: section for section, aliases in SECTION_HEADINGS.items() for alias in aliases
}

# Lines before the first heading belong to the header block (name,
# title, contact details at the top of the CV).
_HEADER_SECTION = "contact"


def _normalize_heading(line: str) -> str:
    """Lowercase a heading candidate, stripping trailing punctuation."""
    return re.sub(r"[:\-–—|•\s]+$", "", line.strip().lower()).strip()


def _split_sections(text: str) -> Dict[str, str]:
    """Split CV text into sections by heading lines.

    A line counts as a heading when it is short (<= 5 words, <= 40
    chars) and its normalized form is a known section heading. Lines
    before the first heading are the header/contact block. Unknown
    headings start a new "other" bucket so their text is not lost.
    """
    sections: Dict[str, List[str]] = {}
    current = _HEADER_SECTION
    sections[current] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        words = line.split()
        normalized = _normalize_heading(line)
        if len(words) <= 5 and len(line) <= 40 and normalized in _HEADING_LOOKUP:
            current = _HEADING_LOOKUP[normalized]
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)

    return {name: "\n".join(lines) for name, lines in sections.items() if lines}


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Phone-like substrings: a leading digit, 6-18 digits/separators, a
# trailing digit. The digit-count check (7-15) is what separates a
# real number ("0324-7104413", "+92 324 7104413") from a year range
# ("2023 - 2026" has only 8 digits but is checked only in the header
# block, where dates do not appear).
_PHONE_CANDIDATE_RE = re.compile(r"\+?[\d][\d\s\-.()]{6,18}\d")
_LINKEDIN_RE = re.compile(r"linkedin\.com/(?:in|company)/[A-Za-z0-9._\-/]+", re.IGNORECASE)


def _has_phone(header_text: str) -> bool:
    for match in _PHONE_CANDIDATE_RE.finditer(header_text):
        digits = re.sub(r"\D", "", match.group(0))
        if 7 <= len(digits) <= 15:
            return True
    return False

_BULLET_RE = re.compile(r"^\s*(?:[•·▪►\-–—*]|\d+[.)])\s+")
_NUMBER_RE = re.compile(r"\d|%|\$|£|€|PKR|Rs\.?")

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_YEAR_RE = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\s+(\d{4})\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_RANGE_SEP_RE = re.compile(r"\s*(?:–|—|-|to)\s*", re.IGNORECASE)
_PRESENT_RE = re.compile(r"\b(present|current|now|ongoing)\b", re.IGNORECASE)

ACTION_VERBS = {
    "built", "led", "developed", "designed", "created", "delivered",
    "launched", "improved", "increased", "reduced", "automated",
    "implemented", "managed", "architected", "optimized", "engineered",
    "established", "drove", "owned", "shipped", "scaled", "mentored",
    "streamlined", "integrated", "deployed", "migrated", "refactored",
    "analyzed", "generated", "achieved", "grew", "cut", "saved",
    "spearheaded", "coordinated", "presented", "published", "won",
    "founded", "initiated", "transformed", "accelerated", "resolved",
    "wrote",
}


def _month_index(year: int, month: int) -> int:
    return year * 12 + (month - 1)


# ---------------------------------------------------------------------------
# Wrapped date lines (5c fix for the 5a caveat)
# ---------------------------------------------------------------------------
#
# PDF text extraction often splits one date range across lines. Two
# shapes are seen in the wild:
#   A. "Jan 2025 –" on one line, "Nov 2026" on the next (range
#      separator at the end of the line).
#   B. "Jan 2025" alone on a line, and "- Nov 2026" dangling much
#      later (a right-aligned end date that extraction moved to the
#      end of the section — Saad's own CV does exactly this).
# Both must be rejoined before date ranges are parsed, or the end
# date is lost and a later step assumes the role is still "Present".
# A dangling end only ever attaches to the nearest preceding bare
# month-year line that has no end yet, and only when the end is after
# the start — anything else is left alone, never guessed.

_RANGE_END_SEP_RE = re.compile(r"(?:–|—|-|to)\s*$", re.IGNORECASE)
_BARE_MONTH_YEAR_RE = re.compile(
    r"^(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\s+(\d{4})$",
    re.IGNORECASE,
)
_DANGLING_END_RE = re.compile(
    r"^[-–—]\s*((?:"
    + "|".join(sorted(_MONTHS, key=len, reverse=True))
    + r")\s+\d{4}|(?:19|20)\d{2}|present|current|now|ongoing)\b",
    re.IGNORECASE,
)


def _join_wrapped_date_lines(text: str) -> str:
    """Rejoin date ranges split across lines (see above)."""
    lines = [line for line in text.splitlines()]
    # Pass A: a line ending in a range separator joins its next line.
    merged: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        # Only a line that itself carries a date can be the first half
        # of a wrapped range — a bullet ending in "to" must not join.
        if (
            _RANGE_END_SEP_RE.search(stripped)
            and (_MONTH_YEAR_RE.search(stripped) or _YEAR_RE.search(stripped))
            and i + 1 < len(lines)
        ):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and _MONTH_YEAR_RE.search(lines[j]) or (
                j < len(lines) and _PRESENT_RE.search(lines[j])
            ):
                merged.append(f"{stripped} {lines[j].strip()}")
                i = j + 1
                continue
        merged.append(line)
        i += 1

    # Pass B: a dangling end-date line ("- Nov 2026") attaches to the
    # nearest preceding bare month-year line with no end yet.
    out: List[str] = []
    for line in merged:
        stripped = line.strip()
        dangling = _DANGLING_END_RE.match(stripped)
        if dangling:
            end_text = stripped.lstrip("-–—").strip()
            end_idx = None
            end_match = _MONTH_YEAR_RE.search(end_text)
            if end_match:
                end_idx = _month_index(
                    int(end_match.group(2)), _MONTHS[end_match.group(1).lower()]
                )
            elif _PRESENT_RE.search(end_text):
                today = date.today()
                end_idx = _month_index(today.year, today.month)
            if end_idx is not None:
                for k in range(len(out) - 1, -1, -1):
                    bare = _BARE_MONTH_YEAR_RE.match(out[k].strip())
                    if bare:
                        start_idx = _month_index(
                            int(bare.group(2)), _MONTHS[bare.group(1).lower()]
                        )
                        if end_idx > start_idx:
                            out[k] = f"{out[k].strip()} – {end_text}"
                            break
                else:
                    out.append(line)
                    continue
                continue  # dangling line consumed into the start line
        out.append(line)
    return "\n".join(out)


def total_experience_months(ranges: List[Tuple[int, int, str]]) -> float:
    """Total months covered by (start, end) month ranges, unioned.

    Overlapping roles count once (e.g. Jan 2025 appears in two roles);
    a range covers end - start + 1 months. Returns years as a float
    rounded to one decimal by the caller.
    """
    covered: set = set()
    for start, end, _raw in ranges:
        if end < start:
            start, end = end, start
        covered.update(range(start, end + 1))
    return len(covered) / 12.0


def _parse_date_ranges(experience_text: str) -> List[Tuple[int, int, str]]:
    """Extract (start, end, raw) month ranges from experience text.

    Handles "Jan 2025 – Nov 2026", "2023 - Present" and year-only
    ranges. End is the current month for Present/Current. Ranges are
    sorted by start date; unparseable lines are ignored (never guessed).
    Wrapped date lines are rejoined first (see
    _join_wrapped_date_lines), so a range split across lines still
    parses — otherwise the end date is lost and the role looks
    "Present".
    """
    experience_text = _join_wrapped_date_lines(experience_text)
    ranges: List[Tuple[int, int, str]] = []
    today = date.today()
    now_idx = _month_index(today.year, today.month)

    for line in experience_text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Month-year tokens first (most precise). A bare year that is
        # part of a month-year token ("Oct 2022" contains "2022") must
        # not be counted a second time, or the range start/end swap.
        my_matches = list(_MONTH_YEAR_RE.finditer(line))
        my_spans = [(m.start(), m.end()) for m in my_matches]
        tokens = [
            (m.start(), _month_index(int(m.group(2)), _MONTHS[m.group(1).lower()]))
            for m in my_matches
        ]
        for m in _YEAR_RE.finditer(line):
            if any(s <= m.start() < e for s, e in my_spans):
                continue
            tokens.append((m.start(), _month_index(int(m.group(0)), 1)))
        tokens.sort(key=lambda t: t[0])
        if len(tokens) < 2 and not _PRESENT_RE.search(line):
            continue
        if len(tokens) < 1:
            continue
        start = tokens[0][1]
        if len(tokens) >= 2:
            end = tokens[1][1]
        elif _PRESENT_RE.search(line):
            end = now_idx
        else:
            continue
        if end < start:
            start, end = end, start
        # Same line, same range twice (e.g. repeated header) — keep one.
        if not any(s == start and e == end for s, e, _ in ranges):
            ranges.append((start, end, line))

    ranges.sort(key=lambda r: r[0])
    return ranges


def _bullets(section_text: str) -> List[str]:
    """Lines that look like bullet points in a section."""
    return [
        _BULLET_RE.sub("", line).strip()
        for line in section_text.splitlines()
        if _BULLET_RE.match(line.strip())
    ]


def _all_bullets(sections: Dict[str, str]) -> List[str]:
    bullets = _bullets(sections.get("experience", ""))
    if not bullets:
        for name, text in sections.items():
            if name != "contact":
                bullets.extend(_bullets(text))
    return bullets


def deterministic_checks(
    text: str, sections: Dict[str, str], page_count: int
) -> Dict[str, Any]:
    """Run every measurement that needs no LLM. Returns checks + score."""
    words = text.split()
    word_count = len(words)
    header = sections.get("contact", "")
    full_lower = text.lower()

    email = bool(_EMAIL_RE.search(text))
    # Phone is checked in the header/contact block only: a date range
    # in the body ("2023 - 2026") looks phone-like to a digit counter.
    phone = _has_phone(header)
    linkedin = bool(_LINKEDIN_RE.search(text))

    present = {name: name in sections for name in SECTION_HEADINGS}

    exp_bullets = _bullets(sections.get("experience", ""))
    bullets = exp_bullets or _all_bullets(sections)
    quantified = sum(1 for b in bullets if _NUMBER_RE.search(b))
    quantified_pct = round(100 * quantified / len(bullets)) if bullets else 0

    verb_hits = 0
    for b in bullets:
        first = re.split(r"[^A-Za-z]", b.strip(), maxsplit=1)[0].lower()
        if first in ACTION_VERBS:
            verb_hits += 1
    action_verb_pct = round(100 * verb_hits / len(bullets)) if bullets else 0

    skills_text = sections.get("skills", "")
    skill_items = [
        item.strip()
        for item in re.split(r"[,•|\n;/]", skills_text)
        if item.strip() and len(item.strip()) <= 40
    ]
    # A skills section written as prose ("Python, FastAPI and Docker")
    # still counts; a one-word section does not inflate the count.
    skills_count = len(skill_items)

    ranges = _parse_date_ranges(sections.get("experience", ""))
    gaps: List[Dict[str, Any]] = []
    overlaps: List[Dict[str, Any]] = []
    for prev, nxt in zip(ranges, ranges[1:]):
        if nxt[0] > prev[1] + 1:
            gap_months = nxt[0] - prev[1] - 1
            gaps.append(
                {
                    "months": gap_months,
                    "after": prev[2][:80],
                    "before": nxt[2][:80],
                }
            )
        elif nxt[0] < prev[1]:
            # A new role starting in the same month the previous one
            # ends is a normal handover, not an overlap — only a start
            # strictly before the previous end counts as overlapping.
            overlaps.append({"first": prev[2][:80], "second": nxt[2][:80]})
    big_gap = any(g["months"] > 6 for g in gaps)

    # --- deterministic score (0-100), weights sum to 100 ---
    score = 0
    score += 6 if email else 0
    score += 5 if phone else 0
    score += 4 if linkedin else 0
    score += 5 if present.get("summary") else 0
    score += 8 if present.get("experience") else 0
    score += 5 if present.get("education") else 0
    score += 5 if present.get("skills") else 0
    score += 2 if present.get("projects") else 0
    # Bullet percentages are only meaningful with enough bullets: a
    # CV written in prose (or a single wrapped date line that looks
    # like a bullet) would otherwise score 0% or 100% on one line.
    bullet_stats_reliable = len(bullets) >= 3
    if bullet_stats_reliable:
        score += round(20 * quantified_pct / 100)
        score += round(15 * action_verb_pct / 100)
    else:
        score += 10  # neutral midpoint — too few bullets to judge
        score += 7
    if 300 <= word_count <= 1000:
        score += 10
    elif 200 <= word_count < 300 or 1000 < word_count <= 1500:
        score += 6
    else:
        score += 3
    if not ranges:
        score += 10  # no dates to judge — neutral, not a penalty
    elif big_gap or overlaps:
        score += 8 if not (big_gap and overlaps) else 5
    else:
        score += 15

    checks = {
        "word_count": word_count,
        "page_count": page_count,
        "words_per_page": round(word_count / max(page_count, 1)),
        "contact": {"email": email, "phone": phone, "linkedin": linkedin},
        "sections_present": [name for name, ok in present.items() if ok],
        "sections_missing": [name for name, ok in present.items() if not ok],
        "bullet_count": len(bullets),
        "bullet_stats_reliable": bullet_stats_reliable,
        "quantified_bullets_pct": quantified_pct,
        "action_verb_pct": action_verb_pct,
        "skills_count": skills_count,
        "experience_date_ranges": [r[2] for r in ranges],
        "date_gaps": gaps,
        "date_overlaps": overlaps,
        "experience_roles_found": len(ranges),
    }
    return {"checks": checks, "deterministic_score": min(100, max(0, score))}


# ---------------------------------------------------------------------------
# LLM review (JSON-only, evidence-grounded)
# ---------------------------------------------------------------------------

_LLM_SYSTEM = (
    "You are a professional CV reviewer and hiring manager. "
    "Analyze ONLY the CV text provided. Do not invent experience, "
    "skills, tools, employers, dates, or numbers. Every strength and "
    "issue must quote the CV verbatim in its evidence field — if you "
    "cannot support a point with a quote from the CV, leave it out. "
    "Be specific and constructive, never generic. "
    "Reply with ONLY a JSON object, no other text, no markdown fences."
)

_LLM_SCHEMA = """{
  "category_scores": {
    "ats_readability": 0-100,
    "content_strength": 0-100,
    "structure": 0-100,
    "keywords": 0-100,
    "grammar": 0-100
  },
  "strengths": [{"title": "...", "evidence": "exact quote from the CV"}],
  "issues": [{"severity": "high|medium|low", "section": "contact|summary|experience|education|skills|projects|other", "evidence": "exact quote from the CV", "suggestion": "specific fix"}],
  "top_fixes": ["most important fix", "second fix", "third fix"]
}"""


def _build_llm_prompt(cv_text: str, checks: Dict[str, Any]) -> str:
    ranges = checks.get("experience_date_ranges") or []
    dates_note = (
        "Employment date ranges found: " + "; ".join(ranges)
        if ranges
        else "No employment date ranges found in the experience section"
    )
    measured = (
        f"Measured facts about this CV (trust these over your own "
        f"counting): {checks['word_count']} words, "
        f"{checks['bullet_count']} bullet points, "
        f"{checks['quantified_bullets_pct']}% of bullets contain a "
        f"number or result, {checks['action_verb_pct']}% start with a "
        f"strong action verb, {checks['skills_count']} skills listed, "
        f"sections present: {', '.join(checks['sections_present']) or 'none'}, "
        f"sections missing: {', '.join(checks['sections_missing']) or 'none'}. "
        f"{dates_note}."
    )
    cv = cv_text if len(cv_text) <= 9000 else cv_text[:9000] + "\n[CV truncated]"
    return (
        f"{measured}\n\nCV TEXT:\n{cv}\n\n"
        f"Score each category 0-100 (ats_readability: can an ATS parse "
        f"it cleanly; content_strength: achievements and impact; "
        f"structure: section order and flow; keywords: industry terms a "
        f"recruiter searches for; grammar: language quality). List up to "
        f"5 strengths and up to 8 issues, each with a verbatim evidence "
        f"quote from the CV. Then the 3 highest-priority fixes, most "
        f"important first. Reply with ONLY a JSON object in this shape:\n"
        f"{_LLM_SCHEMA}"
    )


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    """Parse an LLM reply as JSON, tolerating fences and extra text."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _quote_in_cv(evidence: str, cv_text: str) -> bool:
    """True when the evidence quote actually appears in the CV.

    Whitespace-normalized containment of the first 60 characters is
    enough: quotes may span line breaks in the extracted text.
    """
    norm_cv = re.sub(r"\s+", " ", cv_text).lower()
    norm_ev = re.sub(r"\s+", " ", evidence or "").strip().lower()
    if len(norm_ev) < 8:
        return False
    return norm_ev[:60] in norm_cv


_CATEGORIES = ["ats_readability", "content_strength", "structure", "keywords", "grammar"]
_SECTIONS = set(SECTION_HEADINGS) | {"other"}


def _validate_llm_review(parsed: Dict[str, Any], cv_text: str) -> Optional[Dict[str, Any]]:
    """Validate + sanitize the LLM review. None when unusable.

    Scores are clamped to 0-100, severities and sections are
    allowlisted, and any strength/issue whose evidence quote is not
    found in the CV is dropped (never repaired by invention).
    """
    raw_scores = parsed.get("category_scores")
    if not isinstance(raw_scores, dict):
        return None
    scores = {}
    for cat in _CATEGORIES:
        try:
            value = float(raw_scores.get(cat))
        except (TypeError, ValueError):
            return None
        scores[cat] = min(100, max(0, round(value)))

    strengths = []
    for item in parsed.get("strengths") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", "") or "").strip()
        evidence = str(item.get("evidence", "") or "").strip()
        if title and _quote_in_cv(evidence, cv_text):
            strengths.append({"title": title, "evidence": evidence})
        if len(strengths) >= 5:
            break

    issues = []
    for item in parsed.get("issues") or []:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity", "") or "").strip().lower()
        section = str(item.get("section", "") or "").strip().lower()
        evidence = str(item.get("evidence", "") or "").strip()
        suggestion = str(item.get("suggestion", "") or "").strip()
        if severity not in ("high", "medium", "low"):
            continue
        if section not in _SECTIONS:
            section = "other"
        if not suggestion:
            continue
        # An issue with no verifiable quote is dropped — the fix must
        # still be grounded in the CV (e.g. a missing section is
        # evidenced by the section name itself).
        if evidence and not _quote_in_cv(evidence, cv_text):
            continue
        issues.append(
            {
                "severity": severity,
                "section": section,
                "evidence": evidence,
                "suggestion": suggestion,
            }
        )
        if len(issues) >= 8:
            break

    top_fixes = [
        str(f).strip()
        for f in (parsed.get("top_fixes") or [])
        if str(f).strip()
    ][:3]

    return {
        "category_scores": scores,
        "strengths": strengths,
        "issues": issues,
        "top_fixes": top_fixes,
    }


def _llm_review(cv_text: str, checks: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Call the LLM for the review, retrying once with a repair prompt.

    Returns the validated review dict, or None when the model reply
    cannot be used (callers fall back to deterministic-only).
    """
    prompt = _build_llm_prompt(cv_text, checks)
    messages = [
        {"role": "system", "content": _LLM_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    try:
        raw = llm_client.complete(messages, max_tokens=2048, temperature=0.1)
    except Exception as exc:  # missing key, rate limit, network
        logger.warning("CV Analyzer LLM call failed: %s", exc)
        return None

    parsed = _extract_json(raw)
    if parsed is not None:
        review = _validate_llm_review(parsed, cv_text)
        if review is not None:
            return review

    # One repair retry: the model usually just needs to be told the
    # reply was not valid JSON.
    repair = (
        "Your previous reply was not valid JSON. Reply again with ONLY "
        f"a JSON object in this exact shape, no other text:\n{_LLM_SCHEMA}"
    )
    try:
        raw = llm_client.complete(
            messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": repair},
            ],
            max_tokens=2048,
            temperature=0.1,
        )
    except Exception as exc:
        logger.warning("CV Analyzer LLM repair call failed: %s", exc)
        return None
    parsed = _extract_json(raw)
    if parsed is None:
        return None
    return _validate_llm_review(parsed, cv_text)


# ---------------------------------------------------------------------------
# Cache (next to the summary cache, same atomic-write pattern)
# ---------------------------------------------------------------------------


def _cache_path(doc_id: str) -> Path:
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}_cv_analysis.json"


def _write_cache(doc_id: str, payload: Dict[str, Any]) -> None:
    """Cache an analysis report — Postgres when DATABASE_URL is set,
    files otherwise (see app/store.py)."""
    if store.db_enabled():
        store.upsert_cv_artifact(doc_id, analysis=payload)
        return
    path = _cache_path(doc_id)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def get_cached_cv_analysis(doc_id: str) -> Dict[str, Any]:
    """Return a previously generated CV analysis, or raise FileNotFoundError.

    Postgres first when DATABASE_URL is set, then the file cache —
    so reports analyzed before the database was wired up still load.
    """
    if store.db_enabled():
        artifact = store.get_cv_artifact(doc_id)
        if artifact and artifact.get("analysis"):
            data = dict(artifact["analysis"])
            data["cached"] = True
            return data
    path = _cache_path(doc_id)
    if not path.exists():
        raise FileNotFoundError(f"No CV analysis cached for {doc_id}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["cached"] = True
    return data


def delete_cached_cv_analysis(doc_id: str) -> None:
    if store.db_enabled():
        try:
            store.upsert_cv_artifact(doc_id, analysis=None)
        except RuntimeError:
            pass
    try:
        _cache_path(doc_id).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("Could not delete cached CV analysis for %s", doc_id)


# ---------------------------------------------------------------------------
# Stored CV text + artifact cleanup (shared by 5b/5c)
# ---------------------------------------------------------------------------
#
# The analysis report alone is not enough for JD matching or a
# rebuild — both need the parsed CV text again. It is stored next to
# the report when a CV is analyzed, so neither step needs a re-upload.


def _cv_text_path(doc_id: str) -> Path:
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}_cv_text.txt"


def _cv_match_path(doc_id: str) -> Path:
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}_cv_match.json"


def _cv_rebuilt_path(doc_id: str) -> Path:
    safe_doc = re.sub(r"[^A-Za-z0-9_-]", "_", doc_id)
    return settings.SUMMARY_CACHE_DIR / f"{safe_doc}_cv_rebuilt.pdf"


def store_cv_text(doc_id: str, text: str) -> None:
    """Store the parsed CV text for later JD matching / rebuild.

    Postgres when DATABASE_URL is set (survives redeploys), files
    otherwise.
    """
    if store.db_enabled():
        store.upsert_cv_artifact(doc_id, cv_text=text)
        return
    path = _cv_text_path(doc_id)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)
    tmp_path.replace(path)


def get_cv_text(doc_id: str) -> str:
    """Return the stored CV text, or raise FileNotFoundError.

    Postgres first when DATABASE_URL is set, then the file cache —
    so CVs analyzed before the database was wired up still work.
    """
    if store.db_enabled():
        artifact = store.get_cv_artifact(doc_id)
        if artifact and artifact.get("cv_text"):
            return artifact["cv_text"]
    path = _cv_text_path(doc_id)
    if not path.exists():
        raise FileNotFoundError(f"No CV text stored for {doc_id}")
    return path.read_text(encoding="utf-8")


def delete_cv_artifacts(doc_id: str) -> None:
    """Remove every cached artifact for a CV (analysis, text, JD
    match, rebuilt PDF). Used by the document DELETE endpoint.
    Cleans both the database row and any files (mixed state from
    before the database was wired up)."""
    if store.db_enabled():
        store.delete_cv_artifact(doc_id)
    for path in (
        _cache_path(doc_id),
        _cv_text_path(doc_id),
        _cv_match_path(doc_id),
        _cv_rebuilt_path(doc_id),
    ):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not delete %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def analyze_cv_text(
    cv_text: str, doc_id: str, filename: str, page_count: int = 1
) -> Dict[str, Any]:
    """Analyze CV text and return the full report dict.

    Runs the deterministic checks, then the LLM review. On any LLM
    failure the report is deterministic-only with overall_score null.
    The report is cached; callers may serve it later via
    get_cached_cv_analysis.
    """
    text = (cv_text or "").strip()
    sections = _split_sections(text)
    measured = deterministic_checks(text, sections, page_count)
    checks = measured["checks"]
    det_score = measured["deterministic_score"]

    report: Dict[str, Any] = {
        "doc_id": doc_id,
        "filename": filename,
        "overall_score": None,
        "deterministic_score": det_score,
        "llm_score": None,
        "category_scores": None,
        "checks": checks,
        "strengths": [],
        "issues": [],
        "top_fixes": [],
        "llm_available": False,
        "note": None,
        "cached": False,
    }

    review = _llm_review(text, checks)
    if review is None:
        report["note"] = (
            "AI review is unavailable right now, so this report shows "
            "only the measured checks. Try analyzing again in a moment."
        )
        _write_cache(doc_id, report)
        return report

    llm_score = round(sum(review["category_scores"].values()) / len(_CATEGORIES))
    # Blend: 40% measured, 60% LLM judgement (see module docstring).
    report["overall_score"] = round(0.4 * det_score + 0.6 * llm_score)
    report["llm_score"] = llm_score
    report["category_scores"] = review["category_scores"]
    report["strengths"] = review["strengths"]
    report["issues"] = review["issues"]
    report["top_fixes"] = review["top_fixes"]
    report["llm_available"] = True

    _write_cache(doc_id, report)
    return report
