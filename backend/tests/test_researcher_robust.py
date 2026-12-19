"""Robustness tests for the Web Research agent (tool-call JSON crash).

The 30 Nov 2026 bug: Groq 400 'Failed to parse tool call arguments as
JSON' killed the whole research run on a plain query, and the raw Groq
dump reached the UI. The researcher now searches deterministically
first, repairs malformed tool-call arguments, retries once with a
strict-JSON hint, and falls back to the direct-search evidence instead
of crashing. No real network for search/page/LLM in these tests.
Run:  .venv/bin/python -m pytest tests/test_researcher_robust.py -v
"""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.agents import researcher
from app.llm import llm_client, parse_tool_call_arguments
from app.main import app
from app.main import _public_research_error

client = TestClient(app)

# The EXACT malformed arguments from the 30 Nov screenshot (Groq's
# failed_generation): the model emitted \" where a string should open.
SCREENSHOT_ARGS = '{"query": \\"popular restaurant websites\\"}'

FAKE_RESULTS = [
    {
        "title": "Best Restaurant Websites",
        "link": "https://example.com/best-restaurant-websites",
        "snippet": "A roundup of the best restaurant websites.",
    },
    {
        "title": "Restaurant Web Design",
        "link": "https://example.com/restaurant-web-design",
        "snippet": "How restaurants build their websites.",
    },
]

FAKE_REPORT_JSON = json.dumps(
    {
        "overview": "There are many restaurant websites with online menus.",
        "reviews_good": ["Great design examples."],
        "reviews_bad": [],
        "menu_prices": "Not found",
        "competitors": [],
        "ai_opportunity": "No AI chatbot found; an ordering assistant would help.",
        "sources": [
            {"title": "Best Restaurant Websites", "link": "https://example.com/best-restaurant-websites"},
        ],
    }
)


class _ToolCallJsonError(Exception):
    """Stands in for Groq's 400 'Failed to parse tool call arguments'."""

    status_code = 400

    def __init__(self):
        super().__init__(
            "Error code: 400 - Failed to parse tool call arguments as JSON"
        )


# ---------------------------------------------------------------------------
# parse_tool_call_arguments repairs
# ---------------------------------------------------------------------------


def test_parse_screenshot_payload():
    assert parse_tool_call_arguments(SCREENSHOT_ARGS) == {
        "query": "popular restaurant websites"
    }


def test_parse_variants():
    # Markdown fences.
    assert parse_tool_call_arguments(
        '```json\n{"query": "restaurants"}\n```'
    ) == {"query": "restaurants"}
    # Trailing text after the object.
    assert parse_tool_call_arguments('{"query": "x"} done') == {"query": "x"}
    # Leading text before the object.
    assert parse_tool_call_arguments('here you go: {"query": "x"}') == {
        "query": "x"
    }
    # Valid JSON with a legitimately escaped quote inside the value
    # must pass through untouched — the repair must not mangle it.
    assert parse_tool_call_arguments('{"query": "say \\"hi\\""}') == {
        "query": 'say "hi"'
    }
    # Garbage / empty / non-dict -> {}.
    assert parse_tool_call_arguments("not json at all") == {}
    assert parse_tool_call_arguments("") == {}
    assert parse_tool_call_arguments(None) == {}
    assert parse_tool_call_arguments('["a", "b"]') == {}
    assert parse_tool_call_arguments({"query": "already a dict"}) == {
        "query": "already a dict"
    }


# ---------------------------------------------------------------------------
# Researcher fallbacks (tool loop mocked)
# ---------------------------------------------------------------------------


async def _collect(query="restaurants", context=None):
    out = []
    async for event in researcher.run_research(query, context=context):
        out.append(event)
    return out


def _mock_search(monkeypatch, results=FAKE_RESULTS):
    monkeypatch.setattr(researcher, "search_web", lambda q: results)
    monkeypatch.setattr(researcher, "fetch_page", lambda url: "Some page text.")
    monkeypatch.setattr(
        llm_client,
        "complete",
        lambda messages, max_tokens=2048, temperature=0.1, **kw: FAKE_REPORT_JSON,
    )


def test_researcher_completes_when_tool_loop_fails(monkeypatch):
    """The tool loop raises Groq's 400 on the first call; the report
    still comes from the deterministic first search + synthesis."""
    _mock_search(monkeypatch)
    monkeypatch.setattr(
        llm_client,
        "complete_with_tools",
        lambda messages, tools, max_tokens=2048, temperature=0.1: (_ for _ in ()).throw(
            _ToolCallJsonError()
        ),
    )
    events = list(asyncio.run(_collect("restaurants", "give me 10 website related to restaurants")))
    report = next(e["report"] for e in events if e["type"] == "report")
    assert "restaurant websites" in report["overview"].lower()
    assert report["searches"] == 1  # deterministic search only
    assert any(
        s["link"] == "https://example.com/best-restaurant-websites"
        for s in report["sources"]
    )


def test_researcher_plain_error_when_direct_search_empty(monkeypatch):
    """Tool loop fails AND the direct search found nothing: a plain
    English error, never the raw Groq dump."""
    _mock_search(monkeypatch, results=[])
    monkeypatch.setattr(
        llm_client,
        "complete_with_tools",
        lambda messages, tools, max_tokens=2048, temperature=0.1: (_ for _ in ()).throw(
            _ToolCallJsonError()
        ),
    )
    with pytest.raises(RuntimeError) as excinfo:
        asyncio.run(_collect("restaurants"))
    assert str(excinfo.value) == (
        "The web search returned no results and the research agent "
        "could not continue. Please try a different topic."
    )
    assert "failed_generation" not in str(excinfo.value)
    assert "Error code" not in str(excinfo.value)


def test_researcher_report_from_evidence_when_synthesis_fails(monkeypatch):
    """Tool loop stops cleanly but the synthesis call fails: the user
    still gets a report built from the evidence, not an error."""
    _mock_search(monkeypatch)
    monkeypatch.setattr(
        llm_client,
        "complete_with_tools",
        lambda messages, tools, max_tokens=2048, temperature=0.1: {
            "content": "done",
            "tool_calls": [],
        },
    )
    monkeypatch.setattr(
        llm_client,
        "complete",
        lambda messages, max_tokens=2048, temperature=0.1, **kw: (_ for _ in ()).throw(
            RuntimeError("Groq returned an empty response.")
        ),
    )
    events = list(asyncio.run(_collect("restaurants")))
    report = next(e["report"] for e in events if e["type"] == "report")
    assert "Best Restaurant Websites" in report["overview"]
    assert report["sources"]


# ---------------------------------------------------------------------------
# complete_with_tools: retry + repair against a fake Groq client
# ---------------------------------------------------------------------------


class _FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _FakeChoice:
    def __init__(self, message):
        self.message = message
        self.finish_reason = "tool_calls" if message.tool_calls else "stop"


class _FakeCompletion:
    def __init__(self, message):
        self.choices = [_FakeChoice(message)]


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeChat:
    def __init__(self, script):
        self.completions = _FakeCompletions(script)


class _FakeGroqClient:
    def __init__(self, script):
        self.chat = _FakeChat(script)


def test_complete_with_tools_retries_json_error_once(monkeypatch):
    """Groq 400s the first tool call, then accepts the retry: the call
    returns the tool call, and the retry carried the strict-JSON hint."""
    fake = _FakeGroqClient(
        [
            _ToolCallJsonError(),
            _FakeCompletion(
                _FakeMessage(
                    tool_calls=[
                        _FakeToolCall("c1", "web_search", '{"query": "restaurants"}')
                    ]
                )
            ),
        ]
    )
    monkeypatch.setattr(llm_client, "get_client", lambda: fake)
    result = llm_client.complete_with_tools(
        messages=[{"role": "user", "content": "research restaurants"}],
        tools=[{"type": "function", "function": {"name": "web_search"}}],
    )
    assert result["tool_calls"] == [
        {"id": "c1", "name": "web_search", "arguments": {"query": "restaurants"}}
    ]
    assert len(fake.chat.completions.calls) == 2
    retry_messages = fake.chat.completions.calls[1]["messages"]
    assert any(
        "not valid JSON" in str(m.get("content", ""))
        for m in retry_messages
    )


def test_complete_with_tools_repairs_malformed_arguments(monkeypatch):
    """Groq returns the call (HTTP 200) but the arguments string is the
    malformed screenshot payload — the repair pipeline salvages it."""
    fake = _FakeGroqClient(
        [
            _FakeCompletion(
                _FakeMessage(
                    tool_calls=[
                        _FakeToolCall("c1", "web_search", SCREENSHOT_ARGS)
                    ]
                )
            )
        ]
    )
    monkeypatch.setattr(llm_client, "get_client", lambda: fake)
    result = llm_client.complete_with_tools(
        messages=[{"role": "user", "content": "research restaurants"}],
        tools=[{"type": "function", "function": {"name": "web_search"}}],
    )
    assert result["tool_calls"] == [
        {
            "id": "c1",
            "name": "web_search",
            "arguments": {"query": "popular restaurant websites"},
        }
    ]


# ---------------------------------------------------------------------------
# Endpoint: a raw provider error never reaches the UI
# ---------------------------------------------------------------------------


def test_public_research_error_sanitizes_groq_dump():
    raw = (
        "Error code: 400 - {'error': {'message': 'Failed to parse tool "
        "call arguments as JSON', 'failed_generation': '{\"name\": "
        "\"web_search\"}}'}"
    )
    assert _public_research_error(Exception(raw)) == (
        "The research agent hit an error while searching. Please try again."
    )
    assert _public_research_error(Exception("something else broke")) == (
        "Research failed: something else broke"
    )
    assert "rate limit" in _public_research_error(
        Exception("Error code: 429 - rate limit exceeded")
    ).lower()


def test_research_endpoint_never_leaks_groq_dump(monkeypatch):
    """The SSE error event for a raw Groq failure carries plain English
    only — no 'failed_generation', no 'Error code'."""

    async def _failing_research(query, context=None):
        yield {"type": "step", "step": "Searching…"}
        raise Exception(
            "Error code: 400 - {'error': {'message': 'Failed to parse "
            "tool call arguments as JSON', 'failed_generation': '{\"name\": "
            "\"web_search\"}}'}"
        )

    # The SSE endpoint drives run_research through the shared driver in
    # app.jobs (which lazily imports it from app.agents.researcher),
    # so the fake goes on the researcher module, not app.main.
    monkeypatch.setattr("app.agents.researcher.run_research", _failing_research)
    resp = client.post("/api/research", json={"query": "restaurants"})
    assert resp.status_code == 200
    assert "event: error" in resp.text
    assert "The research agent hit an error while searching. Please try again." in resp.text
    assert "failed_generation" not in resp.text
    assert "Error code" not in resp.text


class _ToolUseFailedError(Exception):
    """Groq 400 tool_use_failed — no 'json' in the text, so the old
    JSON-only fallback re-raised it and killed the run (19 Dec 2026:
    'dentist / give me top 5 pakistan restaurant' died after several
    successful searches with the generic UI error)."""

    status_code = 400

    def __init__(self):
        super().__init__(
            "Error code: 400 - {'error': {'message': 'Failed to call a "
            "function. Please adjust your prompt.', 'code': "
            "'tool_use_failed', 'failed_generation': '...'}}"
        )


def test_researcher_completes_when_tool_use_failed(monkeypatch):
    """A non-JSON provider tool-call rejection still yields a report
    from the evidence gathered so far, never the generic error."""
    _mock_search(monkeypatch)
    monkeypatch.setattr(
        llm_client,
        "complete_with_tools",
        lambda messages, tools, max_tokens=1024, temperature=0.1: (_ for _ in ()).throw(
            _ToolUseFailedError()
        ),
    )
    events = list(
        asyncio.run(_collect("dentist", "give me top 5 pakistan restaurant"))
    )
    report = next(e["report"] for e in events if e["type"] == "report")
    assert report["sources"]
    assert events[-1]["type"] == "done"
