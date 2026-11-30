"""Tests for the CV Analyzer (Phase 5a).

Deterministic checks run on sample CV texts (a strong one scores
high, a weak one scores low and flags the right gaps); the LLM
review is mocked (no network, no Groq). The endpoint is tested
with a real in-memory PDF built with PyMuPDF — no new dependency.
Run:  .venv/bin/python -m pytest tests/test_cv_analyzer.py -v
"""
import json

import fitz  # PyMuPDF — already a backend dependency
import pytest
from fastapi.testclient import TestClient

from app import cv_analyzer
from app.llm import llm_client
from app.main import app

client = TestClient(app)

STRONG_CV = """Saad Ali Hamid
AI Automation Developer
saadalihamid348@gmail.com | 0324-7104413 | linkedin.com/in/saadalihamid | Rawalpindi, Pakistan

Summary
AI Automation Developer with 2 years of experience building production RAG and LLM applications with LangChain, LangGraph, and FastAPI. Delivered high-performance search over millions of documents using DuckDB. I focus on measurable outcomes: faster retrieval, fewer manual hours, and systems the team can actually run.

Experience
AI Automation Developer | Tkxel, Lahore | Jan 2025 – Nov 2026
- Built a production RAG chatbot serving 500+ users with LangChain and FastAPI, reducing support tickets by 40%.
- Led the migration of the document search pipeline to DuckDB, cutting query latency from 12 seconds to 0.8 seconds.
- Developed 3 LangGraph agents that automated client onboarding, saving 20 hours per week.
- Improved retrieval accuracy by 25% by adding a hybrid BM25 and dense retrieval reranker.
- Automated the weekly client reporting workflow with Python and n8n, delivering 12 reports every Monday without manual work.
- Wrote 40 automated tests for the RAG pipeline, catching 3 regressions before release.

Junior Developer | CodeHub, Rawalpindi | Jun 2023 – Dec 2024
- Created internal automation scripts in Python that processed 10,000 records daily.
- Reduced manual reporting time by 60% with a FastAPI dashboard used by 15 team members.
- Built a Slack alert bot that flagged 30 failing jobs per month before customers noticed.

Education
BS Computer Science | MNS University of Engineering and Technology | 2022 - 2026
GPA 3.4 out of 4.0
Relevant coursework: Data Structures, Databases, Machine Learning, Operating Systems.

Skills
Python, FastAPI, LangChain, LangGraph, DuckDB, RAG, LLMs, Qdrant, PostgreSQL, Docker, Git, Web Scraping

Projects
Multi-Format Document RAG System — LangChain, Qdrant, pgvector. Ingests PDF, DOCX and TXT and answers with page citations.
RAG Chatbot with Ollama — local-first, pgvector, Qdrant, Ollama. Runs fully offline for privacy-sensitive documents.
"""

WEAK_CV = """Ali Raza
Junior Developer
Rawalpindi | 0300-1234567

Experience
Junior Developer | XYZ Software | 2020 - 2021
- Worked on website tasks and helped the team with daily work.
- Did data entry and fixed small bugs when asked.
- Attended meetings and wrote some reports.

Education
BSc Computer Science | Punjab University | 2016 - 2020
"""

FAKE_LLM_REVIEW = {
    "category_scores": {
        "ats_readability": 80,
        "content_strength": 90,
        "structure": 85,
        "keywords": 75,
        "grammar": 90,
    },
    "strengths": [
        {
            "title": "Quantified achievements",
            "evidence": "reducing support tickets by 40%.",
        },
        {
            "title": "Relevant modern stack",
            "evidence": "LangChain, LangGraph, and FastAPI",
        },
    ],
    "issues": [
        {
            "severity": "medium",
            "section": "summary",
            "evidence": "AI Automation Developer with 2 years of experience",
            "suggestion": "Open the summary with the strongest result, e.g. the 500+ user RAG chatbot, instead of years of experience.",
        },
        {
            "severity": "low",
            "section": "skills",
            "evidence": "Python, FastAPI, LangChain, LangGraph, DuckDB",
            "suggestion": "Group the skills by area (AI, backend, data) so a recruiter scans them in seconds.",
        },
    ],
    "top_fixes": [
        "Lead the summary with your biggest measurable result.",
        "Group skills by area for faster scanning.",
        "Add one more quantified bullet to the CodeHub role.",
    ],
}


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(40, 40, 560, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _mock_llm(monkeypatch, payload):
    calls = []

    def fake_complete(messages, max_tokens=2048, temperature=0.1):
        calls.append(messages)
        return json.dumps(payload)

    monkeypatch.setattr(llm_client, "complete", fake_complete)
    return calls


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------


def test_split_sections_detects_all_sections():
    sections = cv_analyzer._split_sections(STRONG_CV)
    for name in ("contact", "summary", "experience", "education", "skills", "projects"):
        assert name in sections, name
    assert "saadalihamid348@gmail.com" in sections["contact"]
    assert "Tkxel" in sections["experience"]


def test_split_sections_tolerates_missing_sections():
    sections = cv_analyzer._split_sections(WEAK_CV)
    assert "experience" in sections
    assert "education" in sections
    assert "summary" not in sections
    assert "skills" not in sections


def test_strong_cv_deterministic_checks():
    sections = cv_analyzer._split_sections(STRONG_CV)
    measured = cv_analyzer.deterministic_checks(STRONG_CV, sections, page_count=1)
    checks = measured["checks"]
    assert checks["contact"] == {"email": True, "phone": True, "linkedin": True}
    assert checks["sections_missing"] == ["certifications"]
    assert checks["bullet_count"] == 9
    assert checks["quantified_bullets_pct"] == 100
    assert checks["action_verb_pct"] == 100
    assert checks["skills_count"] >= 10
    assert checks["date_gaps"] == []
    assert checks["date_overlaps"] == []
    assert checks["experience_roles_found"] == 2
    assert 300 <= checks["word_count"] <= 1000
    assert measured["deterministic_score"] >= 80


def test_weak_cv_deterministic_checks_flag_the_gaps():
    sections = cv_analyzer._split_sections(WEAK_CV)
    measured = cv_analyzer.deterministic_checks(WEAK_CV, sections, page_count=1)
    checks = measured["checks"]
    assert checks["contact"]["email"] is False
    assert checks["contact"]["phone"] is True
    assert checks["contact"]["linkedin"] is False
    assert "summary" in checks["sections_missing"]
    assert "skills" in checks["sections_missing"]
    assert checks["quantified_bullets_pct"] == 0
    assert checks["action_verb_pct"] == 0
    assert measured["deterministic_score"] <= 55


def test_strong_scores_well_above_weak():
    strong = cv_analyzer.deterministic_checks(
        STRONG_CV, cv_analyzer._split_sections(STRONG_CV), 1
    )["deterministic_score"]
    weak = cv_analyzer.deterministic_checks(
        WEAK_CV, cv_analyzer._split_sections(WEAK_CV), 1
    )["deterministic_score"]
    assert strong - weak >= 25


def test_date_gap_detected():
    text = """Jane Doe
jane@example.com

Experience
Developer | A Corp | Jan 2020 – Dec 2021
- Built tools.

Developer | B Corp | Oct 2022 – Present
- Led a team.
"""
    sections = cv_analyzer._split_sections(text)
    checks = cv_analyzer.deterministic_checks(text, sections, 1)["checks"]
    assert len(checks["date_gaps"]) == 1
    assert checks["date_gaps"][0]["months"] == 9  # Jan–Sep 2022


def test_same_month_handover_is_not_an_overlap():
    """Back-to-back roles sharing one boundary month (left in Jan,
    started the next job in Jan) are a normal handover, not an
    overlap — Saad's own CV does exactly this (JTech ends Jan 2025,
    Tkxel starts Jan 2025)."""
    text = """Jane Doe
jane@example.com

Experience
Developer | A Corp | May 2024 – Jan 2025
- Built tools.

Developer | B Corp | Jan 2025 – Nov 2026
- Led a team.
"""
    sections = cv_analyzer._split_sections(text)
    checks = cv_analyzer.deterministic_checks(text, sections, 1)["checks"]
    assert checks["date_gaps"] == []
    assert checks["date_overlaps"] == []


def test_real_overlap_still_flagged():
    """A role starting two months before the previous one ends IS an
    overlap (the boundary-month exception only covers one month)."""
    text = """Jane Doe
jane@example.com

Experience
Developer | A Corp | May 2024 – Jan 2025
- Built tools.

Developer | B Corp | Nov 2024 – Nov 2026
- Led a team.
"""
    sections = cv_analyzer._split_sections(text)
    checks = cv_analyzer.deterministic_checks(text, sections, 1)["checks"]
    assert len(checks["date_overlaps"]) == 1


def test_prose_cv_bullet_stats_not_judged_on_one_line():
    """A CV written in prose (one wrapped date line looks like a
    bullet) must not score 0% action verbs or 100% quantified on
    a single line — bullet stats are neutral until n >= 3."""
    text = """Jane Doe
jane@example.com | 0300-1112233

Summary
Developer with 5 years of experience building web applications.

Experience
Developer | A Corp | Jan 2020 – Nov 2026
- Nov 2026
Built a customer portal used by 2000 clients and reduced onboarding time by 30 percent.
"""
    sections = cv_analyzer._split_sections(text)
    measured = cv_analyzer.deterministic_checks(text, sections, 1)
    checks = measured["checks"]
    assert checks["bullet_count"] == 1
    assert checks["bullet_stats_reliable"] is False
    # Neutral midpoints (10 + 7) instead of 20 + 0 for a single line.
    assert measured["deterministic_score"] >= 50


# ---------------------------------------------------------------------------
# LLM review
# ---------------------------------------------------------------------------


def test_llm_review_blends_with_deterministic(monkeypatch):
    calls = _mock_llm(monkeypatch, FAKE_LLM_REVIEW)
    report = cv_analyzer.analyze_cv_text(STRONG_CV, "cv_test_1", "strong.pdf", 1)
    assert calls, "LLM must be called"
    assert report["llm_available"] is True
    assert report["category_scores"]["content_strength"] == 90
    assert report["llm_score"] == 84  # mean of 80, 90, 85, 75, 90
    expected = round(0.4 * report["deterministic_score"] + 0.6 * 84)
    assert report["overall_score"] == expected
    assert report["overall_score"] >= 80
    assert len(report["strengths"]) == 2
    assert len(report["issues"]) == 2
    assert len(report["top_fixes"]) == 3
    assert report["top_fixes"][0].startswith("Lead the summary")
    try:
        cv_analyzer.get_cached_cv_analysis("cv_test_1")
    finally:
        client.delete("/api/documents/cv_test_1")


def test_llm_evidence_not_in_cv_is_dropped(monkeypatch):
    payload = json.loads(json.dumps(FAKE_LLM_REVIEW))
    payload["strengths"].append(
        {"title": "Invented win", "evidence": "won the Nobel Prize in 2023"}
    )
    payload["issues"].append(
        {
            "severity": "high",
            "section": "experience",
            "evidence": "managed a team of 200 engineers",
            "suggestion": "Say less.",
        }
    )
    _mock_llm(monkeypatch, payload)
    report = cv_analyzer.analyze_cv_text(STRONG_CV, "cv_test_2", "strong.pdf", 1)
    titles = [s["title"] for s in report["strengths"]]
    assert "Invented win" not in titles
    assert all(i["suggestion"] != "Say less." for i in report["issues"])
    try:
        cv_analyzer.get_cached_cv_analysis("cv_test_2")
    finally:
        client.delete("/api/documents/cv_test_2")


def test_llm_failure_falls_back_to_deterministic_only(monkeypatch):
    calls = []

    def garbage_complete(messages, max_tokens=2048, temperature=0.1):
        calls.append(messages)
        return "this is not JSON at all, just prose"

    monkeypatch.setattr(llm_client, "complete", garbage_complete)
    report = cv_analyzer.analyze_cv_text(WEAK_CV, "cv_test_3", "weak.pdf", 1)
    assert len(calls) == 2, "one attempt + one repair retry"
    assert report["llm_available"] is False
    assert report["overall_score"] is None
    assert report["llm_score"] is None
    assert report["category_scores"] is None
    assert report["deterministic_score"] <= 55
    assert report["checks"]["quantified_bullets_pct"] == 0
    assert report["note"], "fallback must explain itself"
    try:
        cv_analyzer.get_cached_cv_analysis("cv_test_3")
    finally:
        client.delete("/api/documents/cv_test_3")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def test_endpoint_analyzes_uploaded_pdf(monkeypatch):
    _mock_llm(monkeypatch, FAKE_LLM_REVIEW)
    pdf = _make_pdf_bytes(STRONG_CV)
    resp = client.post(
        "/api/cv/analyze", files={"file": ("cv.pdf", pdf, "application/pdf")}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["doc_id"].startswith("cv_")
    assert body["overall_score"] >= 70
    assert body["checks"]["contact"]["email"] is True
    assert body["top_fixes"]

    # GET serves the cached report without re-running the LLM.
    cached = client.get(f"/api/cv/analyze/{body['doc_id']}")
    assert cached.status_code == 200
    assert cached.json()["cached"] is True
    assert cached.json()["overall_score"] == body["overall_score"]
    client.delete(f"/api/documents/{body['doc_id']}")


def test_endpoint_rejects_non_pdf(monkeypatch):
    resp = client.post(
        "/api/cv/analyze",
        files={"file": ("cv.txt", b"not a pdf", "text/plain")},
    )
    assert resp.status_code == 400


def test_endpoint_rejects_scanned_pdf(monkeypatch):
    # A PDF with no extractable text (image-only scan).
    doc = fitz.open()
    doc.new_page()
    pdf = doc.tobytes()
    doc.close()
    resp = client.post(
        "/api/cv/analyze", files={"file": ("scan.pdf", pdf, "application/pdf")}
    )
    assert resp.status_code == 422
    assert "scanned" in resp.json()["detail"].lower()


def test_endpoint_get_unknown_doc_returns_404():
    assert client.get("/api/cv/analyze/cv_nope123").status_code == 404
