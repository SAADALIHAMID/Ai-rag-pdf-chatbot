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


class _RateLimitError(Exception):
    """Mimics a Groq 429 (status_code + 'try again in Xs' message)."""

    status_code = 429

    def __init__(self):
        super().__init__(
            "Rate limit reached for model `openai/gpt-oss-120b` (TPM): "
            "Limit 8000. Please try again in 6.7275s."
        )


class _FlakyCompletions:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise _RateLimitError()
        return _resp("Recovered after rate limit.", "stop")


def test_complete_retries_on_rate_limit(monkeypatch):
    fake = SimpleNamespace(chat=SimpleNamespace(completions=_FlakyCompletions()))
    monkeypatch.setattr(llm_client, "_client", fake)
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)  # no real wait
    out = llm_client.complete([{"role": "user", "content": "hi"}])
    assert out == "Recovered after rate limit."
    assert fake.chat.completions.calls == 2


def test_complete_gives_up_after_rate_limit_retries(monkeypatch):
    class _AlwaysLimited:
        def create(self, **kwargs):
            raise _RateLimitError()

    fake = SimpleNamespace(chat=SimpleNamespace(completions=_AlwaysLimited()))
    monkeypatch.setattr(llm_client, "_client", fake)
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    with pytest.raises(_RateLimitError):
        llm_client.complete([{"role": "user", "content": "hi"}])
