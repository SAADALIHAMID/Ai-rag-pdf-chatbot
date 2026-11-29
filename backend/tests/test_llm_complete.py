"""Tests for GroqLLMClient.complete — reasoning-token budget retry.

gpt-oss-120b spends a large share of the token budget on reasoning tokens
(measured ~500 on a summary call). A small max_tokens can therefore end
with finish_reason "length" and empty content; complete() must retry once
with double the budget instead of returning "".
"""
from types import SimpleNamespace

import pytest

from app.config import settings
from app.llm import llm_client


def _resp(content, finish):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content), finish_reason=finish
            )
        ]
    )


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def test_complete_retries_when_reasoning_eats_budget(monkeypatch):
    fake = _FakeClient([_resp("", "length"), _resp("Hello summary.", "stop")])
    monkeypatch.setattr(llm_client, "_client", fake)
    out = llm_client.complete([{"role": "user", "content": "hi"}], max_tokens=512)
    assert out == "Hello summary."
    assert len(fake.chat.completions.calls) == 2
    assert fake.chat.completions.calls[0]["max_tokens"] == 512
    assert fake.chat.completions.calls[1]["max_tokens"] == 1024


def test_complete_raises_on_empty_without_length(monkeypatch):
    fake = _FakeClient([_resp("", "stop")])
    monkeypatch.setattr(llm_client, "_client", fake)
    with pytest.raises(RuntimeError, match="empty response"):
        llm_client.complete([{"role": "user", "content": "hi"}])


def test_complete_raises_when_no_key(monkeypatch):
    monkeypatch.setattr(llm_client, "_client", None)
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        llm_client.complete([{"role": "user", "content": "hi"}])
