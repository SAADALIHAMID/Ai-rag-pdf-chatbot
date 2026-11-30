"""Tests for CV Analyzer Phase 5c (rebuilt CV download).

Covers the wrapped-date fix (5a caveat), date enforcement (never
"Present" for a role that ended), bullet traceability (no invented
numbers/tools), and the rebuild endpoints. No real network, no real
Groq: the LLM is mocked.
Run:  .venv/bin/python -m pytest tests/test_cv_rebuild.py -v
"""
import json

import fitz
import pytest
from fastapi.testclient import TestClient

from app import cv_analyzer, cv_rebuild
from app.llm import llm_client
from app.main import app

client = TestClient(app)

# Saad-style wrapped dates: the start sits alone on a line, the end
# dangles much later ("- Nov 2026") after the bullets.
WRAPPED_CV = """Saad Ali Hamid
AI Developer & Automation Engineer
saadalihamid348@gmail.com | +92 324 710 4413

WORK EXPERIENCE
AI Automation Developer — Tkxel, Lahore
Jan 2025
Built a RAG chatbot with LangChain serving internal users.
Built a DuckDB search engine over millions of records.
Data Science Intern — JTech Solution & Academy, Remote
May 2024 – Jan 2025
Built ETL pipelines with Python and Pandas.
Formerly
- Nov 2026

EDUCATION
BSc Computer Science, MNS-UET, 2026

SKILLS
Python, FastAPI, LangChain, RAG, DuckDB, Docker
"""

STRUCTURED_JSON = {
    "name": "Saad Ali Hamid",
    "title": "AI Developer & Automation Engineer",
    "contact": {
        "email": "saadalihamid348@gmail.com",
        "phone": "+92 324 710 4413",
        "linkedin": "",
        "location": "Lahore, Punjab, Pakistan",
        "portfolio": "",
        "github": "github.com/saadalihamid",
    },
    "summary": "AI and Automation engineer with 2+ years of hands-on experience building production-grade AI applications.",
    "experience": [
        {
            "role": "AI Automation Developer",
            "company": "Tkxel",
            "start": "Jan 2025",
            "end": "Present",
            "bullets": [
                "Built a local-first RAG chatbot with LangChain serving internal users.",
                "Built a DuckDB-powered search engine querying millions of records in seconds.",
                "Increased revenue by 500% using Kubernetes.",
            ],
        },
        {
            "role": "Data Science Intern",
            "company": "JTech Solution & Academy",
            "start": "May 2024",
            "end": "Jan 2025",
            "bullets": ["Built ETL pipelines with Python and Pandas."],
        },
    ],
    "education": [
        {
            "degree": "BSc Computer Science",
            "institution": "MNS-UET",
            "year": "2026",
        }
    ],
    "skills": ["Python", "FastAPI", "LangChain", "RAG", "DuckDB", "Docker"],
    "projects": [
        {
            "name": "DocSearch",
            "description": "RAG system using Qdrant and FastAPI.",
            "tech": "LangChain, FastAPI",
        }
    ],
    "certifications": ["Machine Learning with Python — freeCodeCamp, March 2026"],
}

ANALYSIS_JSON = {
    "category_scores": {
        "ats_readability": 80,
        "content_strength": 80,
        "structure": 80,
        "keywords": 80,
        "grammar": 80,
    },
    "strengths": [{"title": "Strong RAG experience", "evidence": "Built a RAG chatbot with LangChain serving internal users."}],
    "issues": [],
    "top_fixes": ["Quantify one more bullet."],
}


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(40, 40, 560, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _mock_llm_for_both(monkeypatch):
    """One fake LLM: structured CV for rebuild prompts, 5a review otherwise."""

    def fake_complete(messages, max_tokens=2048, temperature=0.1):
        user_text = messages[-1]["content"]
        if "Restructure this CV" in user_text:
            return json.dumps(STRUCTURED_JSON)
        return json.dumps(ANALYSIS_JSON)

    monkeypatch.setattr(llm_client, "complete", fake_complete)


def _pdf_text(pdf_bytes: bytes) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


# ---------------------------------------------------------------------------
# Wrapped-date fix (the 5a caveat)
# ---------------------------------------------------------------------------


def test_parse_date_ranges_joins_separator_wrapped_range():
    """Pattern A: 'Jan 2025 –' on one line, 'Nov 2026' on the next."""
    text = "AI Automation Developer — Tkxel, Lahore\nJan 2025 –\nNov 2026\nBuilt a chatbot."
    ranges = cv_analyzer._parse_date_ranges(text)
    assert len(ranges) == 1, ranges
    assert ranges[0][0] == 2025 * 12 + 0  # Jan 2025
    assert ranges[0][1] == 2026 * 12 + 10  # Nov 2026


def test_parse_date_ranges_joins_dangling_end_date():
    """Pattern B: Saad's CV — 'Jan 2025' alone, '- Nov 2026' dangling later."""
    sections = cv_analyzer._split_sections(WRAPPED_CV)
    ranges = cv_analyzer._parse_date_ranges(sections["experience"])
    # Tkxel Jan 2025 – Nov 2026 and JTech May 2024 – Jan 2025.
    assert (2025 * 12 + 0, 2026 * 12 + 10) in [(s, e) for s, e, _ in ranges], ranges
    assert (2024 * 12 + 4, 2025 * 12 + 0) in [(s, e) for s, e, _ in ranges], ranges


def test_join_does_not_merge_end_before_start():
    """A dangling date earlier than the bare start is left alone."""
    text = "Role — Old Corp\nJan 2025\nSome work.\n- Mar 2023"
    ranges = cv_analyzer._parse_date_ranges(text)
    # No complete range: the bare start has no end, the dangling end
    # predates it, so nothing is invented.
    assert ranges == [], ranges


# ---------------------------------------------------------------------------
# Dates + traceability in the rebuild
# ---------------------------------------------------------------------------


def test_enforce_dates_replaces_present_with_measured_end():
    experience = [
        {"role": "AI Automation Developer", "company": "Tkxel",
         "start": "Jan 2025", "end": "Present", "bullets": []}
    ]
    ranges = [(2025 * 12 + 0, 2026 * 12 + 10, "Jan 2025 – Nov 2026")]
    fixed = cv_rebuild._enforce_dates(experience, ranges)
    assert fixed[0]["start"] == "Jan 2025"
    assert fixed[0]["end"] == "Nov 2026"


def test_bullet_traceable_rejects_invented_numbers():
    cv = "Built a RAG chatbot with LangChain serving internal users. Built a search engine with DuckDB."
    assert cv_rebuild._bullet_traceable(
        "Built a RAG chatbot with LangChain serving internal users.", cv
    )
    assert not cv_rebuild._bullet_traceable(
        "Increased revenue by 500% using Kubernetes.", cv
    )


def test_pdf_renderer_normalizes_dashes():
    """PyMuPDF's built-in fonts turn en/em dashes (and the U+2011
    non-breaking hyphens the model emits) into U+00B7 ('hands–on'
    reads as 'hands·on'), so the renderer must normalize them to
    plain hyphens before drawing."""
    structured = {
        "name": "Test Person",
        "title": "AI Engineer",
        "contact": {"email": "test@example.com"},
        "summary": "Hands–on production—grade AI engineer.",
        "experience": [
            {
                "role": "AI Engineer",
                "company": "Acme",
                "start": "Jan 2025",
                "end": "Nov 2026",
                "bullets": ["Built a local‑first RAG chatbot."],
            }
        ],
        "education": [],
        "skills": ["Python"],
        "projects": [],
        "certifications": [],
    }
    text = _pdf_text(cv_rebuild.render_cv_pdf(structured))
    assert "Hands-on" in text
    assert "production-grade" in text
    assert "local-first" in text
    assert "Jan 2025 - Nov 2026" in text
    assert "–" not in text and "—" not in text and "‑" not in text


def test_rebuild_pdf_roundtrip(monkeypatch):
    """Rebuilt PDF parses back: name, skills, Tkxel dates, no Present,
    no invented '500%' or 'Kubernetes'."""
    monkeypatch.setattr(llm_client, "complete", lambda *a, **k: json.dumps(STRUCTURED_JSON))
    pdf_bytes, filename, structured = cv_rebuild.rebuild_cv("cv_rebuild1", WRAPPED_CV)
    assert filename == "CV-Rebuilt-Saad-Ali-Hamid.pdf"
    text = _pdf_text(pdf_bytes)
    assert "Saad Ali Hamid" in text
    assert "Jan 2025" in text
    assert "Nov 2026" in text
    assert "Present" not in text
    assert "500%" not in text
    assert "Kubernetes" not in text
    assert "Python" in text and "FastAPI" in text
    # The Tkxel role keeps its real bullets.
    assert "RAG chatbot" in text
    assert "DuckDB" in text


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _analyze(monkeypatch):
    _mock_llm_for_both(monkeypatch)
    resp = client.post(
        "/api/cv/analyze",
        files={"file": ("cv.pdf", _make_pdf_bytes(WRAPPED_CV), "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["doc_id"]


def test_endpoint_rebuild_returns_pdf(monkeypatch):
    try:
        doc_id = _analyze(monkeypatch)
        resp = client.post(f"/api/cv/analyze/{doc_id}/rebuild")
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("application/pdf")
        assert "CV-Rebuilt-Saad-Ali-Hamid.pdf" in resp.headers["content-disposition"]
        text = _pdf_text(resp.content)
        assert "Saad Ali Hamid" in text
        assert "Nov 2026" in text
        assert "Present" not in text
        # GET serves the same stored PDF again.
        again = client.get(f"/api/cv/analyze/{doc_id}/rebuild")
        assert again.status_code == 200
        assert again.content == resp.content
    finally:
        client.delete(f"/api/documents/{doc_id}")


def test_endpoint_rebuild_unknown_doc_returns_404(monkeypatch):
    assert client.post("/api/cv/analyze/cv_nope999/rebuild").status_code == 404
    assert client.get("/api/cv/analyze/cv_nope999/rebuild").status_code == 404


def test_endpoint_rebuild_llm_failure_returns_502(monkeypatch):
    def _raise(*a, **k):
        raise RuntimeError("Groq unavailable")

    try:
        doc_id = _analyze(monkeypatch)
        monkeypatch.setattr(llm_client, "complete", _raise)
        resp = client.post(f"/api/cv/analyze/{doc_id}/rebuild")
        assert resp.status_code == 502
    finally:
        client.delete(f"/api/documents/{doc_id}")
