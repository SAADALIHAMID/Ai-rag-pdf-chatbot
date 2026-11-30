"""CV Analyzer — Phase 5b (job-description match).

Given an analyzed CV (its stored text) and a job description, extract
what the job actually asks for and measure the fit:

  * The JD is parsed with the LLM (strict JSON): role title,
    must-have skills, nice-to-have skills, keywords, minimum years of
    experience. If the LLM is unavailable, a deterministic fallback
    scans the JD against a curated tech vocabulary.
  * Each JD term is matched against the CV with normalized matching
    (case-insensitive; "React.js" matches "React", "Node.js" matches
    "Node", "K8s" matches "Kubernetes").

Match-score formula (documented here so the number is never magic):

    weighted_total   = 3 * len(must_haves)
                     + 1 * len(nice_to_haves)
                     + 1 * len(keywords)
    weighted_matched = 3 * matched_must_haves
                     + 1 * matched_nice_to_haves
                     + 1 * matched_keywords
    match_score      = round(100 * weighted_matched / weighted_total)

A must-have counts triple: a missing must-have is the difference
between an interview and a rejection, while a missing keyword is a
smaller gap. Keywords already listed as must/nice are not counted
twice. Experience fit compares total CV years (union of the parsed
date ranges) against the JD minimum.

Honesty rule (standing CV-tailoring rule): a missing skill is NEVER
presented as something to add to the CV. It is reported as a gap —
learn it, or highlight adjacent experience — and the suggestion says
so plainly. Tailored suggestions only ever reorder or highlight
experience the user ALREADY has.
"""
import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.cv_analyzer import (
    _cv_match_path,
    _extract_json,
    _parse_date_ranges,
    _split_sections,
    total_experience_months,
)
from app.llm import llm_client

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Term normalization (so "React.js" matches "React")
# ---------------------------------------------------------------------------

# Canonical form -> aliases that also mean it. Both the JD term and the
# CV text go through the same normalization, so only genuinely different
# spellings need an entry here.
_TERM_ALIASES: Dict[str, str] = {
    "reactjs": "react",
    "nodejs": "node",
    "nextjs": "next",
    "vuejs": "vue",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "sklearn": "scikitlearn",
    "js": "javascript",
    "ts": "typescript",
    "ml": "machine learning",
    "llm": "large language model",
    "rag": "retrieval augmented generation",
    "gcp": "google cloud",
}

_PUNCT_RE = re.compile(r"[.\-/]")


def _normalize_term(term: str) -> str:
    """Canonical form of one skill/keyword for comparison."""
    t = (term or "").strip().lower()
    t = t.replace("c++", "cplusplus").replace("c#", "csharp")
    t = _PUNCT_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return _TERM_ALIASES.get(t, t)


def _normalize_text(text: str) -> str:
    """Canonical form of a whole document for term matching.

    Punctuation between word characters is dropped ("React.js" ->
    "reactjs" -> alias -> "react"); everything else becomes a space,
    so matching is word-boundary safe ("java" never matches
    "javascript").
    """
    t = (text or "").lower()
    t = t.replace("c++", "cplusplus").replace("c#", "csharp")
    t = re.sub(r"[^a-z0-9+ ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Aliases must apply inside the text too, not just to terms.
    words = t.split(" ")
    return " ".join(_TERM_ALIASES.get(w, w) for w in words)


def _term_in_text(norm_term: str, norm_text: str) -> bool:
    """True when a normalized term appears in normalized text.

    Multi-word terms match as a phrase; single words match on word
    boundaries (the padding stops "java" matching "javascript").
    """
    if not norm_term or not norm_text:
        return False
    return f" {norm_term} " in f" {norm_text} "


# ---------------------------------------------------------------------------
# JD extraction (LLM, with deterministic fallback)
# ---------------------------------------------------------------------------

_JD_SYSTEM = (
    "You are a hiring-manager assistant reading a job description. "
    "Extract ONLY what the posting actually asks for. Do not invent "
    "requirements the posting does not state. Reply with ONLY a JSON "
    "object, no other text, no markdown fences."
)

_JD_SCHEMA = """{
  "role_title": "job title as written in the posting, or null",
  "must_have_skills": ["skills the posting says are required"],
  "nice_to_have_skills": ["skills the posting calls preferred / nice to have"],
  "keywords": ["other important terms, tools, or concepts in the posting"],
  "min_years_experience": 2 (number) or null
}"""

# Deterministic fallback vocabulary: well-known tech terms a JD may
# name. Only used when the LLM is unavailable — the LLM path is
# primary because it understands must-have vs nice-to-have.
_FALLBACK_VOCABULARY = [
    "Python", "JavaScript", "TypeScript", "Java", "Go", "Rust", "C++", "C#",
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "DuckDB",
    "FastAPI", "Django", "Flask", "Node.js", "React", "Next.js", "Vue.js",
    "Angular", "HTML", "CSS", "Tailwind",
    "LangChain", "LangGraph", "RAG", "LLM", "OpenAI", "Groq", "Ollama",
    "prompt engineering", "embeddings", "vector database", "Qdrant",
    "Pinecone", "pgvector", "ChromaDB", "fine-tuning",
    "machine learning", "deep learning", "NLP", "computer vision",
    "Scikit-Learn", "TensorFlow", "PyTorch", "Pandas", "NumPy",
    "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Terraform",
    "CI/CD", "Git", "GitHub", "Linux",
    "REST API", "GraphQL", "WebSocket", "microservices",
    "Playwright", "Selenium", "Scrapy", "BeautifulSoup",
    "Streamlit", "Power BI", "Tableau", "Excel",
    "Agile", "Scrum", "Jira", "Figma",
    "n8n", "Make", "Zapier", "Power Automate",
    "data engineering", "ETL", "data pipeline", "Spark", "Kafka",
    "chatbot", "AI agent", "automation", "web scraping",
    "SEO", "digital marketing", "Google Analytics",
]

_MIN_YEARS_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)


def _clean_term_list(items: Any, limit: int) -> List[str]:
    """Dedupe + sanitize a list of skill strings from the LLM."""
    seen: set = set()
    out: List[str] = []
    for item in items or []:
        if not isinstance(item, str):
            continue
        term = item.strip()
        if not term or len(term) > 40:
            continue
        key = _normalize_term(term)
        if key in seen:
            continue
        seen.add(key)
        out.append(term)
        if len(out) >= limit:
            break
    return out


def _validate_jd_requirements(
    parsed: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Validate + sanitize the LLM's JD extraction. None when unusable."""
    if not isinstance(parsed, dict):
        return None
    role_title = parsed.get("role_title")
    role_title = str(role_title).strip() if isinstance(role_title, str) else None
    if role_title and len(role_title) > 120:
        role_title = role_title[:120]
    min_years = parsed.get("min_years_experience")
    try:
        min_years = float(min_years) if min_years is not None else None
    except (TypeError, ValueError):
        min_years = None
    if min_years is not None and not (0 <= min_years <= 40):
        min_years = None
    return {
        "role_title": role_title or None,
        "must_have_skills": _clean_term_list(
            parsed.get("must_have_skills"), 15
        ),
        "nice_to_have_skills": _clean_term_list(
            parsed.get("nice_to_have_skills"), 15
        ),
        "keywords": _clean_term_list(parsed.get("keywords"), 20),
        "min_years_experience": min_years,
    }


def _fallback_requirements(jd_text: str) -> Dict[str, Any]:
    """Deterministic JD extraction when the LLM is unavailable.

    Scans the JD against a curated tech vocabulary; everything found
    is a keyword (no must/nice split without the model). Minimum
    years comes from the first "N+ years" phrase.
    """
    norm_jd = _normalize_text(jd_text)
    keywords = [
        term
        for term in _FALLBACK_VOCABULARY
        if _term_in_text(_normalize_term(term), norm_jd)
    ]
    min_years = None
    match = _MIN_YEARS_RE.search(jd_text)
    if match:
        try:
            min_years = float(match.group(1))
        except ValueError:
            min_years = None
    return {
        "role_title": None,
        "must_have_skills": [],
        "nice_to_have_skills": [],
        "keywords": keywords,
        "min_years_experience": min_years,
    }


def extract_jd_requirements(jd_text: str) -> Dict[str, Any]:
    """Parse a job description into requirements.

    Returns the requirements dict plus "llm_available" (False when
    the deterministic fallback was used).
    """
    jd = (jd_text or "").strip()
    prompt = (
        "Read this job description and extract what it asks for. "
        "Put a skill in must_have_skills only when the posting says it "
        "is required; preferred or 'nice to have' goes in "
        "nice_to_have_skills. Keywords are other important terms, "
        "tools, or concepts. min_years_experience is the minimum years "
        "the posting asks for, or null when it does not state one.\n\n"
        f"JOB DESCRIPTION:\n{jd[:12000]}\n\n"
        "Reply with ONLY a JSON object in this shape:\n"
        f"{_JD_SCHEMA}"
    )
    messages = [
        {"role": "system", "content": _JD_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    parsed = None
    raw = None
    call_failed = False
    try:
        raw = llm_client.complete(messages, max_tokens=1024, temperature=0.1)
        parsed = _extract_json(raw)
        if parsed is not None:
            parsed = _validate_jd_requirements(parsed)
    except Exception as exc:  # missing key, rate limit, network
        logger.warning("JD extraction LLM call failed: %s", exc)
        call_failed = True
        parsed = None

    if parsed is None and not call_failed:
        # One repair retry, same pattern as the 5a LLM review: the
        # model usually just needs to be told the reply was not valid
        # JSON. (A failed call is not retried — it would fail again.)
        try:
            raw = llm_client.complete(
                messages
                + [
                    {"role": "assistant", "content": raw or ""},
                    {
                        "role": "user",
                        "content": (
                            "Your previous reply was not valid JSON. Reply "
                            "again with ONLY a JSON object in this exact "
                            f"shape, no other text:\n{_JD_SCHEMA}"
                        ),
                    },
                ],
                max_tokens=1024,
                temperature=0.1,
            )
            parsed = _extract_json(raw)
            if parsed is not None:
                parsed = _validate_jd_requirements(parsed)
        except Exception as exc:
            logger.warning("JD extraction LLM repair call failed: %s", exc)
            parsed = None

    if parsed is None:
        logger.info("JD extraction fell back to the vocabulary scan.")
        fallback = _fallback_requirements(jd)
        fallback["llm_available"] = False
        return fallback

    parsed["llm_available"] = True
    return parsed


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _find_evidence(
    norm_term: str, sections: Dict[str, str]
) -> Tuple[str, str]:
    """Where a matched term appears: (section, snippet line).

    Experience first (a skill used in a real role is the strongest
    evidence), then projects, skills, summary.
    """
    for section in ("experience", "projects", "skills", "summary", "education"):
        text = sections.get(section, "")
        norm = _normalize_text(text)
        if _term_in_text(norm_term, norm):
            for line in text.splitlines():
                line = line.strip()
                if line and _term_in_text(
                    norm_term, _normalize_text(line)
                ):
                    return section, line[:120]
            return section, ""
    return "other", ""


def match_jd_against_cv(
    cv_text: str, jd_text: str, doc_id: str
) -> Dict[str, Any]:
    """Match a CV against a job description; returns the match report.

    The report is cached next to the analysis report so a repeat view
    does not re-run the LLM.
    """
    text = (cv_text or "").strip()
    jd = (jd_text or "").strip()
    sections = _split_sections(text)
    reqs = extract_jd_requirements(jd)
    norm_cv = _normalize_text(text)

    must = reqs["must_have_skills"]
    nice = reqs["nice_to_have_skills"]
    # Keywords already listed as must/nice must not count twice.
    seen = {_normalize_term(t) for t in must + nice}
    keywords = [t for t in reqs["keywords"] if _normalize_term(t) not in seen]

    def _match_bucket(terms: List[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
        matched: List[Dict[str, Any]] = []
        missing: List[str] = []
        for term in terms:
            norm = _normalize_term(term)
            if _term_in_text(norm, norm_cv):
                section, snippet = _find_evidence(norm, sections)
                matched.append(
                    {"skill": term, "section": section, "evidence": snippet}
                )
            else:
                missing.append(term)
        return matched, missing

    must_matched, must_missing = _match_bucket(must)
    nice_matched, nice_missing = _match_bucket(nice)
    kw_matched, kw_missing = _match_bucket(keywords)

    # Weighted score (see module docstring): must-haves count triple.
    weighted_total = 3 * len(must) + len(nice) + len(keywords)
    weighted_matched = (
        3 * len(must_matched) + len(nice_matched) + len(kw_matched)
    )
    match_score = (
        round(100 * weighted_matched / weighted_total)
        if weighted_total
        else 0
    )
    keyword_coverage = (
        round(100 * len(kw_matched) / len(keywords)) if keywords else None
    )

    # Experience fit: total CV years (union of parsed ranges) vs the
    # JD minimum.
    ranges = _parse_date_ranges(sections.get("experience", ""))
    cv_years = round(total_experience_months(ranges), 1)
    required_years = reqs["min_years_experience"]
    if required_years is None:
        experience_fit = {
            "cv_years": cv_years,
            "required_years": None,
            "fit": "not_specified",
            "detail": "The posting does not state a minimum experience.",
        }
    elif cv_years >= required_years:
        experience_fit = {
            "cv_years": cv_years,
            "required_years": required_years,
            "fit": "meets",
            "detail": (
                f"Your {cv_years} years meet the required "
                f"{required_years} years."
            ),
        }
    else:
        experience_fit = {
            "cv_years": cv_years,
            "required_years": required_years,
            "fit": "short_by",
            "short_by_years": round(required_years - cv_years, 1),
            "detail": (
                f"Your {cv_years} years are "
                f"{round(required_years - cv_years, 1)} years short of the "
                f"required {required_years} years."
            ),
        }

    # Suggestions: highlight what already exists; gaps stay gaps.
    suggestions: List[Dict[str, str]] = []
    for item in must_matched[:5]:
        suggestions.append(
            {
                "type": "highlight",
                "skill": item["skill"],
                "detail": (
                    f"Already in your {item['section']}"
                    + (f" — “{item['evidence']}”" if item["evidence"] else "")
                    + ". Move it into your summary and lead with it in "
                    "that role's bullets, so the recruiter sees it first."
                ),
            }
        )
    for skill in must_missing + nice_missing + kw_missing:
        suggestions.append(
            {
                "type": "gap",
                "skill": skill,
                "detail": (
                    "Gap — this is not in your CV. Learn it, or highlight "
                    "adjacent experience you do have. Do not add it to "
                    "your CV until you have actually used it."
                ),
            }
        )

    report: Dict[str, Any] = {
        "doc_id": doc_id,
        "role_title": reqs["role_title"],
        "match_score": match_score,
        "keyword_coverage_pct": keyword_coverage,
        "must_have": {
            "total": len(must),
            "matched": must_matched,
            "missing": must_missing,
        },
        "nice_to_have": {
            "total": len(nice),
            "matched": nice_matched,
            "missing": nice_missing,
        },
        "keywords": {
            "total": len(keywords),
            "matched": kw_matched,
            "missing": kw_missing,
        },
        "experience_fit": experience_fit,
        "suggestions": suggestions,
        "llm_available": reqs["llm_available"],
        "jd_excerpt": jd[:200],
        "cached": False,
    }

    path = _match_cache_path(doc_id)
    payload = dict(report)
    payload["jd_hash"] = hashlib.md5(jd.encode("utf-8")).hexdigest()
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)
    return report


def _match_cache_path(doc_id: str):
    return _cv_match_path(doc_id)


def get_cached_match(doc_id: str) -> Dict[str, Any]:
    """Return a previously generated JD match, or raise FileNotFoundError."""
    path = _match_cache_path(doc_id)
    if not path.exists():
        raise FileNotFoundError(f"No JD match cached for {doc_id}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["cached"] = True
    return data
