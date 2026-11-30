"""Tests for CV Analyzer Phase 5b (JD match).

Matching is deterministic (normalized terms, weighted score) except
for the JD extraction itself, which uses the LLM with a vocabulary
fallback. No real network, no real Groq: the LLM is mocked.
Run:  .venv/bin/python -m pytest tests/test_cv_jd_match.py -v
"""
import json

import pytest
from fastapi.testclient import TestClient

from app import cv_jd_match as jd_match
from app.llm import llm_client
from app.main import app

client = TestClient(app)

CV_TEXT = """Jane Doe
AI Engineer
jane@example.com | +1 555 123 4567 | linkedin.com/in/janedoe

SUMMARY
AI engineer with 3 years of experience building RAG applications with LangChain and FastAPI.

SKILLS
Python, FastAPI, LangChain, LangGraph, RAG, Docker, PostgreSQL, Qdrant

WORK EXPERIENCE
AI Engineer — Acme Corp, Remote
Jan 2023 – Nov 2025
- Built a RAG chatbot with LangChain serving 10,000 users.
- Developed FastAPI services handling 1M requests per day.
- Automated reporting pipelines with Python and Docker.

EDUCATION
BSc Computer Science, State University, 2022

PROJECTS
DocSearch: RAG system using Qdrant and FastAPI.
"""

JD_TEXT = """AI Engineer
We are hiring an AI Engineer to build production RAG applications.
Requirements (must have): Python, FastAPI, LangChain, RAG, Kubernetes.
Nice to have: Docker, PostgreSQL.
You should have at least 2 years of experience building LLM applications.
Keywords: vector databases, prompt engineering, agentic workflows.
"""

JD_JSON = {
    "role_title": "AI Engineer",
    "must_have_skills": ["Python", "FastAPI", "LangChain", "RAG", "Kubernetes"],
    "nice_to_have_skills": ["Docker", "PostgreSQL"],
    "keywords": ["vector databases", "prompt engineering", "agentic workflows"],
    "min_years_experience": 2,
}

ANALYSIS_JSON = {
    "category_scores": {
        "ats_readability": 80,
        "content_strength": 80,
        "structure": 80,
        "keywords": 80,
        "grammar": 80,
    },
    "strengths": [{"title": "Strong RAG experience", "evidence": "Built a RAG chatbot with LangChain serving 10,000 users."}],
    "issues": [],
    "top_fixes": ["Quantify one more bullet."],
}


def _make_pdf_bytes(text: str) -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(40, 40, 560, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _mock_llm_for_both(monkeypatch):
    """One fake LLM that answers CV analysis AND JD extraction."""

    def fake_complete(messages, max_tokens=2048, temperature=0.1):
        user_text = messages[-1]["content"]
        if "job description" in user_text.lower():
            return json.dumps(JD_JSON)
        return json.dumps(ANALYSIS_JSON)

    monkeypatch.setattr(llm_client, "complete", fake_complete)


def _analyze(monkeypatch, doc_id="cv_jdtest1"):
    _mock_llm_for_both(monkeypatch)
    resp = client.post(
        "/api/cv/analyze",
        files={"file": ("cv.pdf", _make_pdf_bytes(CV_TEXT), "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["doc_id"]


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def test_normalize_term_variants():
    assert jd_match._normalize_term("React.js") == "react"
    assert jd_match._normalize_term("Node.js") == "node"
    assert jd_match._normalize_term("K8s") == "kubernetes"
    assert jd_match._normalize_term("C++") == "cplusplus"
    assert jd_match._normalize_term("C#") == "csharp"
    assert jd_match._normalize_term("scikit-learn") == jd_match._normalize_term("sklearn")


def test_term_in_text_word_boundaries():
    norm = jd_match._normalize_text("JavaScript and Python developer")
    assert jd_match._term_in_text("javascript", norm)
    assert not jd_match._term_in_text("java", norm)
    assert jd_match._term_in_text("python", norm)
    assert not jd_match._term_in_text("ruby", norm)


def test_term_in_text_multiword_phrase():
    norm = jd_match._normalize_text("Built machine learning pipelines")
    assert jd_match._term_in_text("machine learning", norm)
    assert not jd_match._term_in_text("learning machine", norm)


# ---------------------------------------------------------------------------
# Scoring + honesty (no LLM needed — pure matching on canned JD JSON)
# ---------------------------------------------------------------------------


def test_match_scores_must_haves_weighted(monkeypatch):
    """Must-haves count triple: 4/5 must, 2/2 nice, 0/3 keywords.

    weighted total = 3*5 + 2 + 3 = 20; matched = 3*4 + 2 + 0 = 14.
    Score must be exactly round(100*14/20) = 70.
    """
    monkeypatch.setattr(
        jd_match, "extract_jd_requirements",
        lambda jd: {**JD_JSON, "llm_available": True},
    )
    report = jd_match.match_jd_against_cv(CV_TEXT, JD_TEXT, "cv_score1")
    assert report["match_score"] == 70, report
    assert report["keyword_coverage_pct"] == 0
    assert [m["skill"] for m in report["must_have"]["matched"]] == [
        "Python", "FastAPI", "LangChain", "RAG",
    ]
    assert report["must_have"]["missing"] == ["Kubernetes"]
    assert report["nice_to_have"]["missing"] == []
    # Evidence points at the real CV section, not invented text.
    python_hit = report["must_have"]["matched"][0]
    assert python_hit["section"] in ("experience", "skills", "summary")
    assert python_hit["evidence"]


def test_missing_skill_never_recommends_adding(monkeypatch):
    """A missing skill is a gap, never 'add it to your CV'."""
    monkeypatch.setattr(
        jd_match, "extract_jd_requirements",
        lambda jd: {**JD_JSON, "llm_available": True},
    )
    report = jd_match.match_jd_against_cv(CV_TEXT, JD_TEXT, "cv_honest1")
    gap = next(
        s for s in report["suggestions"]
        if s["type"] == "gap" and s["skill"] == "Kubernetes"
    )
    assert "gap" in gap["detail"].lower()
    assert "add kubernetes to your cv" not in gap["detail"].lower()
    assert "do not add it to your cv" in gap["detail"].lower()
    # No suggestion anywhere tells the user to add a missing skill.
    for s in report["suggestions"]:
        if s["type"] == "gap":
            assert "add " not in s["detail"].lower().split("do not add")[0]


def test_experience_fit_meets_and_short(monkeypatch):
    """CV spans Jan 2023 – Nov 2025 = 35 months ≈ 2.9 years."""
    monkeypatch.setattr(
        jd_match, "extract_jd_requirements",
        lambda jd: {**JD_JSON, "llm_available": True},
    )
    report = jd_match.match_jd_against_cv(CV_TEXT, JD_TEXT, "cv_fit1")
    assert report["experience_fit"]["fit"] == "meets"
    assert report["experience_fit"]["cv_years"] == 2.9
    assert report["experience_fit"]["required_years"] == 2

    jd5 = {**JD_JSON, "min_years_experience": 5}
    monkeypatch.setattr(
        jd_match, "extract_jd_requirements",
        lambda jd: {**jd5, "llm_available": True},
    )
    report5 = jd_match.match_jd_against_cv(CV_TEXT, JD_TEXT, "cv_fit2")
    assert report5["experience_fit"]["fit"] == "short_by"
    assert report5["experience_fit"]["short_by_years"] == 2.1


def test_jd_extraction_fallback_when_llm_fails(monkeypatch):
    """LLM down: vocabulary scan still finds skills + min years."""
    def _raise(*a, **k):
        raise RuntimeError("Groq unavailable")

    monkeypatch.setattr(llm_client, "complete", _raise)
    reqs = jd_match.extract_jd_requirements(
        "We need Python and FastAPI developers with 3+ years of experience."
    )
    assert reqs["llm_available"] is False
    assert "Python" in reqs["keywords"]
    assert "FastAPI" in reqs["keywords"]
    assert reqs["min_years_experience"] == 3.0
    assert reqs["must_have_skills"] == []


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def test_endpoint_match_returns_report(monkeypatch):
    try:
        doc_id = _analyze(monkeypatch)
        resp = client.post(
            f"/api/cv/analyze/{doc_id}/match",
            json={"job_description": JD_TEXT},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["match_score"] == 70
        assert body["role_title"] == "AI Engineer"
        assert body["experience_fit"]["fit"] == "meets"
        assert body["doc_id"] == doc_id
        # Cached: a second read serves the same report.
        cached = jd_match.get_cached_match(doc_id)
        assert cached["match_score"] == 70
        assert cached["cached"] is True
    finally:
        client.delete(f"/api/documents/{doc_id}")


def test_endpoint_match_validates_jd(monkeypatch):
    try:
        doc_id = _analyze(monkeypatch)
        short = client.post(
            f"/api/cv/analyze/{doc_id}/match",
            json={"job_description": "AI job"},
        )
        assert short.status_code == 422
        empty = client.post(
            f"/api/cv/analyze/{doc_id}/match",
            json={"job_description": "   "},
        )
        assert empty.status_code == 422
    finally:
        client.delete(f"/api/documents/{doc_id}")


def test_endpoint_match_unknown_doc_returns_404(monkeypatch):
    resp = client.post(
        "/api/cv/analyze/cv_nope999/match",
        json={"job_description": JD_TEXT},
    )
    assert resp.status_code == 404
