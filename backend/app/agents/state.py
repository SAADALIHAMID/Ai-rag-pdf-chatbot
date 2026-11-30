"""
Shared agent state (Phase 4 — Agentic Roadmap).

Every agent in the LangGraph reads and updates this one state dict, so
agents can see each other's work: the router writes ``intent``, each
agent node writes its ``draft`` answer plus the evidence it used
(``chunks`` for documents, ``web_results`` for web research), the
fact-checker writes ``verification``, and the synthesizer writes the
final ``answer`` and ``sources``. ``steps`` is the human-readable
timeline the frontend shows ("Router chose qa", "Fact-check: 8/8
claims supported").
"""
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """State shared by every node of the agent graph."""

    # Input
    question: str
    # doc_ids the user asked about (active document first); may be empty.
    doc_ids: List[str]
    # Evidence a document agent retrieved: chunk dicts (text, filename,
    # page_number, score, start_seconds for video transcripts).
    chunks: Annotated[List[Dict[str, Any]], operator.add]
    # Evidence a web agent gathered: {title, link, text} per page.
    web_results: Annotated[List[Dict[str, Any]], operator.add]
    # The agent node's draft answer, before fact-checking.
    draft: str
    # Router's decision: qa | summary | youtube | research | compare.
    intent: str
    # Extra router output: a YouTube URL found in the question, if any.
    youtube_url: Optional[str]
    # The research report dict (researcher node only).
    report: Optional[Dict[str, Any]]
    # Fact-checker output: {checked, supported, removed, status, notes}.
    verification: Dict[str, Any]
    # Final answer + citation list, written by the synthesizer.
    answer: str
    sources: Annotated[List[Dict[str, Any]], operator.add]
    # Chat history of the current session ({role, content} dicts) —
    # the general-chat node uses it so the assistant remembers the
    # conversation; document agents ignore it.
    history: List[Dict[str, str]]
    # Human-readable step timeline: [{node, message}].
    steps: Annotated[List[Dict[str, str]], operator.add]
