"""
Fact-checker node (Phase 4 — Agentic Roadmap). The most important node:
after an agent drafts an answer, every claim is checked again against
the evidence the agent actually retrieved.

How it works:
  1. Split the draft into claim sentences (headers and one-word lines
     are not claims and are kept as-is).
  2. One LLM call judges each claim against the evidence text
     (document chunks, or fetched web page texts for research):
     supported / unsupported / unclear, with a short quote as proof.
  3. Unsupported sentences are REMOVED from the answer; unclear ones
     are kept but flagged in the verification summary.
  4. The verification summary records how many claims were checked,
     supported, and removed — the frontend shows it as a badge.

If the evidence is empty or the check call fails, nothing is removed
and the status says so plainly ("skipped — no evidence" / "unchecked").
The checker never invents evidence: it only reads what is given.
"""
import json
import logging
import re
from typing import Any, Dict, List

from app.config import settings
from app.llm import llm_client

logger = logging.getLogger(__name__)

# Evidence longer than this is truncated before the check call.
EVIDENCE_MAX_CHARS = 9000

CHECK_SYSTEM_PROMPT = (
    "You verify factual claims against evidence text. For each numbered "
    "claim, reply with JSON only: a list of objects with keys "
    '"claim" (the claim text, copied exactly), '
    '"verdict" ("supported" when the evidence states it, "unsupported" '
    "when the evidence contradicts it or says nothing about it, "
    '"unclear" when the evidence only partly covers it), and '
    '"evidence" (a short quote from the evidence, or "" when none). '
    "Judge strictly: a claim is supported only when the evidence says it "
    "directly. Do not use outside knowledge. No markdown fences."
)


def split_claims(text: str) -> List[str]:
    """Split an answer into claim sentences.

    Skips markdown headers, list markers are kept with their text, and
    very short lines (e.g. a lone section title) are not claims.
    """
    sentences: List[str] = []
    for raw in (text or "").split("\n"):
        line = raw.strip().lstrip("-*•0123456789. ").strip()
        if not line or line.startswith("#"):
            continue
        # Split a long line into sentences on ". " boundaries.
        parts = re.split(r"(?<=[.!?])\s+", line)
        for part in parts:
            part = part.strip()
            if len(part) >= 20:
                sentences.append(part)
    return sentences


def _evidence_text(chunks: List[Dict[str, Any]], web_results: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for chunk in chunks or []:
        label = chunk.get("filename") or chunk.get("doc_id") or "document"
        page = chunk.get("page_number")
        header = f"[{label}" + (f" p.{page}" if page else "") + "]"
        parts.append(f"{header}\n{chunk.get('text', '')}")
    for page in web_results or []:
        parts.append(
            f"[{page.get('title') or page.get('link', '')} | {page.get('link', '')}]\n"
            f"{page.get('text', '')}"
        )
    text = "\n---\n".join(p for p in parts if p.strip())
    return text[:EVIDENCE_MAX_CHARS]


def _parse_verdicts(raw: str, claims: List[str]) -> List[Dict[str, Any]]:
    """Parse the checker's JSON list; fall back to 'unclear' for all."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    parsed: List[Dict[str, Any]] = []
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            parsed = []
    if not isinstance(parsed, list):
        parsed = []
    verdicts: List[Dict[str, Any]] = []
    by_claim = {str(v.get("claim", "")).strip(): v for v in parsed if isinstance(v, dict)}
    for claim in claims:
        item = by_claim.get(claim) or by_claim.get(claim[:120])
        verdict = str((item or {}).get("verdict", "unclear")).strip().lower()
        if verdict not in ("supported", "unsupported", "unclear"):
            verdict = "unclear"
        verdicts.append(
            {
                "claim": claim,
                "verdict": verdict,
                "evidence": str((item or {}).get("evidence", "") or "").strip(),
            }
        )
    return verdicts


def _remove_claims(answer: str, removed: List[str]) -> str:
    """Remove the unsupported sentences from the answer text."""
    if not removed:
        return answer
    result = answer
    for claim in removed:
        # Remove the sentence wherever it appears (plain or in a list).
        pattern = re.escape(claim)
        result = re.sub(pattern, "", result, count=1)
    # Clean up the gaps: empty list lines and double blank lines.
    lines = []
    for line in result.split("\n"):
        stripped = line.strip()
        if stripped in ("-", "*", "•", ""):
            if stripped == "" and (not lines or lines[-1] == ""):
                continue
            if stripped == "":
                lines.append("")
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def fact_check(
    draft: str, chunks: List[Dict[str, Any]], web_results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Check ``draft`` against the evidence. Returns
    {answer, checked, supported, removed, status, notes}.

    ``answer`` is the draft with unsupported sentences removed.
    """
    claims = split_claims(draft)
    if not claims:
        return {
            "answer": draft,
            "checked": 0,
            "supported": 0,
            "removed": 0,
            "status": "skipped — nothing to check",
            "notes": [],
        }
    evidence = _evidence_text(chunks, web_results)
    if not evidence.strip():
        return {
            "answer": draft,
            "checked": len(claims),
            "supported": 0,
            "removed": 0,
            "status": "skipped — no evidence to check against",
            "notes": ["No document chunks or web pages were retrieved."],
        }
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    try:
        raw = llm_client.complete(
            messages=[
                {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"--- EVIDENCE ---\n{evidence}\n--- END ---\n\n"
                        f"--- CLAIMS ---\n{numbered}\n--- END ---"
                    ),
                },
            ],
            # Fast model with main-model fallback (llm.py): claim
            # judging is a bounded classification, and this call sat
            # serially behind every document answer (18 Dec speed fix).
            max_tokens=1024,
            temperature=0.0,
            model=settings.GROQ_FAST_MODEL,
        )
    except Exception as e:
        logger.warning(f"Fact-check call failed: {e}")
        return {
            "answer": draft,
            "checked": len(claims),
            "supported": 0,
            "removed": 0,
            "status": "unchecked — fact-check call failed",
            "notes": [str(e)],
        }
    verdicts = _parse_verdicts(raw, claims)
    supported = sum(1 for v in verdicts if v["verdict"] == "supported")
    removed_claims = [v["claim"] for v in verdicts if v["verdict"] == "unsupported"]
    unclear = [v["claim"] for v in verdicts if v["verdict"] == "unclear"]
    answer = _remove_claims(draft, removed_claims)
    notes: List[str] = []
    if removed_claims:
        notes.append(f"Removed {len(removed_claims)} unsupported claim(s).")
    if unclear:
        notes.append(f"{len(unclear)} claim(s) only partly supported by the evidence.")
    if supported == 0:
        # Nothing was confirmed: never call that "passed". The live
        # check on 29 Nov 2026 showed "passed with notes — 0/9 claims
        # supported", which reads as verified when nothing was verified.
        notes.append(
            "No claims were confirmed by the retrieved evidence — "
            "treat the answer with care."
        )
    if removed_claims:
        status = "corrected"
    elif supported == 0:
        status = "unverified — no claims confirmed by the evidence"
    elif unclear:
        status = "passed with notes"
    else:
        status = "passed"
    return {
        "answer": answer,
        "checked": len(claims),
        "supported": supported,
        "removed": len(removed_claims),
        "status": status,
        "notes": notes,
    }
