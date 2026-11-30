"""Background jobs: long agent work that must not block the caller.

Multi-agent parallel sessions: a research job or YouTube summary is
started with one HTTP call (202 + job id) and runs on its own
asyncio task, so the user can start another agent while one is
still working. The job's live state (stage, progress, steps) and
its final result live in the same ``agent_runs`` row that History
reopens later — one record, two views (``GET /api/jobs/{id}`` for
polling, ``GET /api/runs/{id}`` for the saved result).

The YouTube job runner lives in ``app.youtube`` (its job state is
mirrored into runs from ``_set_job``); this module owns the
research runner and the shared task tracking.
"""
import asyncio
import logging
from typing import Any, Dict, Optional, Set

from app import store

logger = logging.getLogger(__name__)

# asyncio.Task objects are garbage-collected if nothing holds a
# reference — finished tasks are dropped from this set in _done.
_background_tasks: Set[asyncio.Task] = set()


def start_background(coro) -> asyncio.Task:
    """Schedule ``coro`` on the running loop and keep a reference
    until it finishes. Returns the task (tests await it)."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


def public_research_error(error: Exception) -> str:
    """Map provider/internal errors to plain English for the UI.

    The ResearchPanel shows the error text verbatim, so a raw Groq
    dump (e.g. 'Error code: 400 ... failed_generation ...') must never
    reach it. Anything that smells like a provider/tool-call failure
    becomes one plain sentence.
    """
    text = str(error)
    lowered = text.lower()
    if any(
        marker in lowered
        for marker in (
            "failed_generation",
            "invalid_request_error",
            "tool call",
            "error code:",
            "groq",
        )
    ):
        return "The web search failed. Please try again."
    return f"Research failed: {text}"


def research_summary(report: Dict[str, Any]) -> str:
    """One line for the History list: source count + first overview
    words, so a past run is recognizable without reopening it."""
    sources = report.get("sources") or []
    overview = (report.get("overview") or "").strip().replace("\n", " ")
    if len(overview) > 120:
        overview = overview[:120].rsplit(" ", 1)[0] + "…"
    return f"{len(sources)} sources — {overview}" if overview else f"{len(sources)} sources"


async def run_research_job(
    run_id: str, query: str, context: Optional[str] = None
) -> None:
    """Run a research job in the background and record it.

    Iterates the same ``run_research`` generator the SSE endpoint
    uses, so the report format is identical — only the delivery
    differs (saved run instead of a live stream). Step events update
    the run's live stage; the final report completes it. Never
    raises: a failure is recorded on the run as status=error.
    """
    # Imported here (not at module level) so this module never pulls
    # the researcher chain in at import time.
    from app.agents.researcher import run_research

    steps_seen = 0
    try:
        store.update_run(run_id, status="processing", stage="Searching the web", progress=10)
        async for event in run_research(query, context=context):
            etype = event.get("type")
            if etype == "step":
                steps_seen += 1
                store.update_run(
                    run_id,
                    stage=event.get("step", "Working"),
                    step=event.get("step", ""),
                    progress=min(90, 10 + 15 * steps_seen),
                )
            elif etype == "report":
                report = event.get("report") or {}
                store.update_run(
                    run_id,
                    status="done",
                    stage="Report ready",
                    progress=100,
                    result=report,
                    result_summary=research_summary(report),
                )
                return
            elif etype == "done":
                # The generator ends with {"type": "done"} after the
                # report; if no report arrived, that is a failure.
                current = store.get_run(run_id) or {}
                if current.get("status") != "done":
                    store.update_run(
                        run_id,
                        status="error",
                        stage="Failed",
                        error="The research stream ended before the report arrived. Please try again.",
                    )
                return
    except RuntimeError as e:
        # GROQ_API_KEY missing (llm_client raises RuntimeError).
        logger.error("Background research job %s failed: %s", run_id, e)
        store.update_run(run_id, status="error", stage="Failed", error=str(e))
    except Exception as e:
        logger.error("Background research job %s failed: %s", run_id, e, exc_info=True)
        store.update_run(
            run_id, status="error", stage="Failed", error=public_research_error(e)
        )
