"""Tests for the minor fixes (PR #2): /health on the backend root, the
English absence refusal, and the Detailed-tab close guard (frontend,
covered by the build + a live click test after deploy).
"""
import asyncio

from fastapi.testclient import TestClient

from app.config import settings
from app.llm import llm_client
from app.main import app

client = TestClient(app, raise_server_exceptions=False)

ENGLISH_REFUSAL = "I couldn't find the answer in the uploaded document."


def test_health_endpoint_on_root():
    """GET /health must answer on the backend itself (the public URL
    serves the FastAPI backend, not the gateway where /health was
    added in PR #1)."""
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_api_health_still_works():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_absence_rule_is_english():
    """The strict prompt must order an English refusal, never Roman Urdu."""
    template = settings.STRICT_PROMPT_TEMPLATE
    assert "Mujhe is ka jawab" not in template
    assert ENGLISH_REFUSAL in template


def test_no_chunks_refusal_is_english():
    """When no chunks are retrieved at all, the streamed refusal must
    be the same English sentence as the prompt's absence rule."""

    async def collect():
        parts = []
        async for token in llm_client.stream_answer(
            "What is the secret recipe for chocolate pizza?", []
        ):
            parts.append(token)
        return "".join(parts).strip()

    assert asyncio.run(collect()) == ENGLISH_REFUSAL
