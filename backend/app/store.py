"""Persistence layer: chat sessions + CV artifacts.

One store, two backends, chosen by ``DATABASE_URL``:

- ``DATABASE_URL`` set (PostgreSQL — Supabase in production):
  sessions, messages and CV artifacts live in Postgres and survive
  redeploys. This is what permanently kills the "No CV found" bug
  class: the CV text/report/PDF used to live in files on Render's
  ephemeral disk, which a redeploy wipes.
- ``DATABASE_URL`` unset: everything lives in memory, with a loud
  warning at first use. History is lost on restart — the app never
  silently pretends it persists.
- Tests point ``DATABASE_URL`` at a SQLite file: the exact same
  SQLAlchemy code path, no Postgres server needed locally. SQLite is
  a test stand-in only — production is Postgres.

SQLAlchemy is the only new dependency (``psycopg`` driver for
Postgres). The pool is kept tiny (3 + 2 overflow) for the 512 MB
Render free tier.
"""
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger(__name__)

Base = declarative_base()

_DEFAULT_TITLE = "New chat"
_TITLE_MAX_CHARS = 40

_lock = threading.RLock()
_engine_cache: Dict[str, Any] = {"url": None, "engine": None, "session_factory": None}
_memory_warned = False
# Sentinel for upsert_cv_artifact: _UNSET = leave the field alone,
# None = clear it, anything else = set it.
_UNSET: Any = object()

# In-memory fallback (no DATABASE_URL): {sessions: {id: dict},
# messages: {session_id: [dict]}, cv: {doc_id: dict},
# runs: {run_id: dict}, answers: {cache_key: dict}}.
_memory: Dict[str, Any] = {"sessions": {}, "messages": {}, "cv": {}, "runs": {}, "answers": {}}


class AnswerCache(Base):
    """One cached chat answer, keyed by the question + documents
    in scope (see app/answer_cache.py).

    The payload is the full run_agent result (answer, intent,
    steps, sources, verification) plus the fingerprint of the
    source documents it was answered from, so a lookup can tell
    whether the documents it depends on have changed since.
    Storing these in the database is what makes cached answers
    survive a Render redeploy — the in-memory fallback in
    answer_cache.py is only used when DATABASE_URL is unset.
    """

    __tablename__ = "answer_cache"

    cache_key = Column(String, primary_key=True)
    payload_json = Column(Text, nullable=False)
    updated_at = Column(DateTime, nullable=False)


class AgentRun(Base):
    """One saved run of any agent: research, CV
    analysis/match/rebuild, or an agent-chat answer.

    A run is also the background-job record: it is created when the
    job starts (status queued/processing, live stage + progress +
    steps) and completed with the full result, so GET /api/jobs/{id}
    (polling) and GET /api/runs/{id} (reopening history) read the
    same row. Storing the result here — not just a pointer — is what
    makes a past report reopenable without re-running the agent.
    """

    __tablename__ = "agent_runs"

    id = Column(String, primary_key=True)
    agent = Column(String, nullable=False, index=True)
    title = Column(String, nullable=False, default="")
    input_summary = Column(Text, nullable=True)
    status = Column(String, nullable=False, default="processing")
    # queued | processing | done | error
    stage = Column(String, nullable=True, default="")
    progress = Column(Integer, nullable=False, default=0)
    steps_json = Column(Text, nullable=True)  # JSON list of step strings
    result_json = Column(Text, nullable=True)  # full result (report/summary/answer)
    result_summary = Column(Text, nullable=True)  # one-line human summary
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False)
    updated_at = Column(DateTime, nullable=False)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(String, primary_key=True)
    title = Column(String, nullable=False, default=_DEFAULT_TITLE)
    created_at = Column(DateTime, nullable=False)
    updated_at = Column(DateTime, nullable=False)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, ForeignKey("chat_sessions.id"), nullable=False, index=True)
    role = Column(String, nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False, default="")
    created_at = Column(DateTime, nullable=False)


class CvArtifact(Base):
    """One row per analyzed CV: parsed text, analysis report, rebuilt PDF.

    Storing these in the database (instead of SUMMARY_CACHE_DIR files)
    is what makes JD matching and the rebuilt-CV download survive a
    Render redeploy.
    """

    __tablename__ = "cv_artifacts"

    doc_id = Column(String, primary_key=True)
    cv_text = Column(Text, nullable=True)
    analysis_json = Column(Text, nullable=True)
    rebuilt_pdf = Column(LargeBinary, nullable=True)
    rebuilt_filename = Column(String, nullable=True)
    updated_at = Column(DateTime, nullable=False)


def _now() -> datetime:
    """Naive UTC now — the same representation on Postgres and SQLite."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _database_url() -> str:
    from app.config import settings

    return (getattr(settings, "DATABASE_URL", "") or os.environ.get("DATABASE_URL", "") or "").strip()


def _normalize_url(url: str) -> str:
    """SQLAlchemy's ``postgresql://`` dialect defaults to psycopg2,
    which is not installed. Supabase hands out ``postgresql://`` URLs,
    so rewrite them to the psycopg (v3) driver explicitly."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def db_enabled() -> bool:
    """True when a real database is configured (Postgres or SQLite)."""
    return bool(_database_url())


def is_persistent() -> bool:
    """True when chat history survives a restart (a database is set)."""
    return db_enabled()


def _get_session_factory():
    """Lazily build the engine + tables for the current DATABASE_URL.

    Returns None in memory mode. Rebuilds the engine if the URL
    changed (tests switch between SQLite files).
    """
    global _memory_warned
    url = _database_url()
    if not url:
        if not _memory_warned:
            _memory_warned = True
            logger.warning(
                "DATABASE_URL is not set — chat sessions and CV "
                "artifacts are kept in memory and will be lost on "
                "restart. Set DATABASE_URL to a Postgres URL "
                "(Supabase) to make history permanent."
            )
        return None
    if _engine_cache["url"] != url:
        norm = _normalize_url(url)
        if norm.startswith("sqlite"):
            engine = create_engine(
                norm, connect_args={"check_same_thread": False}
            )
        else:
            engine = create_engine(
                norm, pool_size=3, max_overflow=2, pool_pre_ping=True
            )
        Base.metadata.create_all(engine)
        _engine_cache["url"] = url
        _engine_cache["engine"] = engine
        _engine_cache["session_factory"] = sessionmaker(bind=engine)
        logger.info("Persistence enabled via database (%s).", norm.split("://")[0])
    return _engine_cache["session_factory"]


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() + "Z" if value else None


def _get(obj: Any, key: str) -> Any:
    """Attribute-or-key access — the store works with ORM rows in DB
    mode and plain dicts in memory mode."""
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def _session_dict(row: Any, message_count: int = 0) -> Dict[str, Any]:
    return {
        "id": _get(row, "id"),
        "title": _get(row, "title"),
        "created_at": _iso(_get(row, "created_at")),
        "updated_at": _iso(_get(row, "updated_at")),
        "message_count": message_count,
    }


def _message_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": _get(row, "id"),
        "role": _get(row, "role"),
        "content": _get(row, "content"),
        "created_at": _iso(_get(row, "created_at")),
    }


def _title_from_message(content: str) -> str:
    text = " ".join((content or "").split())
    if len(text) <= _TITLE_MAX_CHARS:
        return text or _DEFAULT_TITLE
    cut = text[: _TITLE_MAX_CHARS + 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.strip() or _DEFAULT_TITLE


# ---------------------------------------------------------------------------
# Chat sessions
# ---------------------------------------------------------------------------


def create_session(title: Optional[str] = None) -> Dict[str, Any]:
    """Create a session, return {id, title, created_at, updated_at}."""
    session_id = uuid.uuid4().hex[:12]
    now = _now()
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            _memory["sessions"][session_id] = {
                "id": session_id,
                "title": title or _DEFAULT_TITLE,
                "created_at": now,
                "updated_at": now,
            }
            _memory["messages"][session_id] = []
            return _session_dict(
                _memory["sessions"][session_id], 0
            )
    with _lock, factory() as db:
        row = ChatSession(
            id=session_id,
            title=title or _DEFAULT_TITLE,
            created_at=now,
            updated_at=now,
        )
        db.add(row)
        db.commit()
        return _session_dict(row, 0)


def list_sessions() -> List[Dict[str, Any]]:
    """All sessions, most recently updated first, with message counts."""
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            rows = sorted(
                _memory["sessions"].values(),
                key=lambda s: s["updated_at"],
                reverse=True,
            )
            return [
                _session_dict(s, len(_memory["messages"].get(s["id"], [])))
                for s in rows
            ]
    with factory() as db:
        rows = (
            db.execute(
                select(ChatSession).order_by(ChatSession.updated_at.desc())
            )
            .scalars()
            .all()
        )
        out = []
        for row in rows:
            count = db.execute(
                select(ChatMessage).where(ChatMessage.session_id == row.id)
            ).scalars()
            out.append(_session_dict(row, len(list(count))))
        return out


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    """One session with its full message history, or None."""
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            row = _memory["sessions"].get(session_id)
            if row is None:
                return None
            data = _session_dict(row, len(_memory["messages"].get(session_id, [])))
            data["messages"] = [
                _message_dict(m) for m in _memory["messages"].get(session_id, [])
            ]
            return data
    with factory() as db:
        row = db.get(ChatSession, session_id)
        if row is None:
            return None
        messages = (
            db.execute(
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.id.asc())
            )
            .scalars()
            .all()
        )
        data = _session_dict(row, len(messages))
        data["messages"] = [_message_dict(m) for m in messages]
        return data


def delete_session(session_id: str) -> bool:
    """Delete a session and its messages. True if it existed."""
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            existed = session_id in _memory["sessions"]
            _memory["sessions"].pop(session_id, None)
            _memory["messages"].pop(session_id, None)
            return existed
    with _lock, factory() as db:
        row = db.get(ChatSession, session_id)
        if row is None:
            return False
        db.execute(
            ChatMessage.__table__.delete().where(
                ChatMessage.session_id == session_id
            )
        )
        db.delete(row)
        db.commit()
        return True


def add_message(session_id: str, role: str, content: str) -> Dict[str, Any]:
    """Append a message; first user message auto-titles the session.

    Raises KeyError when the session does not exist.
    """
    if role not in ("user", "assistant"):
        raise ValueError("role must be 'user' or 'assistant'")
    now = _now()
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            row = _memory["sessions"].get(session_id)
            if row is None:
                raise KeyError(f"No chat session {session_id}")
            messages = _memory["messages"].setdefault(session_id, [])
            if (
                role == "user"
                and not messages
                and row["title"] == _DEFAULT_TITLE
            ):
                row["title"] = _title_from_message(content)
            row["updated_at"] = now
            msg = {
                "id": len(messages) + 1,
                "role": role,
                "content": content,
                "created_at": now,
            }
            messages.append(msg)
            return _message_dict(msg)
    with _lock, factory() as db:
        row = db.get(ChatSession, session_id)
        if row is None:
            raise KeyError(f"No chat session {session_id}")
        first_user = (
            role == "user"
            and db.execute(
                select(ChatMessage).where(ChatMessage.session_id == session_id)
            ).first()
            is None
            and row.title == _DEFAULT_TITLE
        )
        if first_user:
            row.title = _title_from_message(content)
        row.updated_at = now
        msg = ChatMessage(
            session_id=session_id, role=role, content=content, created_at=now
        )
        db.add(msg)
        db.commit()
        db.refresh(msg)
        return _message_dict(msg)


# ---------------------------------------------------------------------------
# CV artifacts (Postgres when DATABASE_URL is set, files otherwise —
# the file path lives in cv_analyzer.py / cv_rebuild.py and is used
# only when db_enabled() is False)
# ---------------------------------------------------------------------------


def upsert_cv_artifact(
    doc_id: str,
    cv_text: Any = _UNSET,
    analysis: Any = _UNSET,
    rebuilt_pdf: Any = _UNSET,
    rebuilt_filename: Any = _UNSET,
) -> None:
    """Insert or update one CV artifact row (DB mode only).

    A field left at _UNSET is untouched; an explicit None clears it
    (used when only the analysis is deleted but the CV text stays).
    """
    factory = _get_session_factory()
    if factory is None:
        raise RuntimeError("upsert_cv_artifact needs DATABASE_URL set")
    with _lock, factory() as db:
        row = db.get(CvArtifact, doc_id)
        if row is None:
            row = CvArtifact(doc_id=doc_id, updated_at=_now())
            db.add(row)
        if cv_text is not _UNSET:
            row.cv_text = cv_text
        if analysis is not _UNSET:
            row.analysis_json = (
                json.dumps(analysis, ensure_ascii=False)
                if analysis is not None
                else None
            )
        if rebuilt_pdf is not _UNSET:
            row.rebuilt_pdf = rebuilt_pdf
        if rebuilt_filename is not _UNSET:
            row.rebuilt_filename = rebuilt_filename
        row.updated_at = _now()
        db.commit()


def upsert_answer_cache(cache_key: str, payload: Dict[str, Any]) -> None:
    """Insert or replace one cached answer (DB mode only)."""
    factory = _get_session_factory()
    if factory is None:
        raise RuntimeError("upsert_answer_cache needs DATABASE_URL set")
    with _lock, factory() as db:
        row = db.get(AnswerCache, cache_key)
        if row is None:
            row = AnswerCache(
                cache_key=cache_key,
                payload_json=json.dumps(payload, ensure_ascii=False),
                updated_at=_now(),
            )
            db.add(row)
        else:
            row.payload_json = json.dumps(payload, ensure_ascii=False)
            row.updated_at = _now()
        db.commit()


def get_answer_cache(cache_key: str) -> Optional[Dict[str, Any]]:
    """Return the cached payload for ``cache_key``, or None."""
    factory = _get_session_factory()
    if factory is None:
        return None
    with factory() as db:
        row = db.get(AnswerCache, cache_key)
        if row is None or not row.payload_json:
            return None
        try:
            return json.loads(row.payload_json)
        except (json.JSONDecodeError, TypeError):
            return None


def delete_answer_cache(cache_key: str) -> bool:
    """Delete one cached answer. True if it existed."""
    factory = _get_session_factory()
    if factory is None:
        return False
    with _lock, factory() as db:
        row = db.get(AnswerCache, cache_key)
        if row is None:
            return False
        db.delete(row)
        db.commit()
        return True


def clear_answer_cache() -> None:
    """Delete every cached answer (used by tests)."""
    factory = _get_session_factory()
    if factory is not None:
        with _lock, factory() as db:
            db.query(AnswerCache).delete()
            db.commit()
    _memory["answers"].clear()


def get_cv_artifact(doc_id: str) -> Optional[Dict[str, Any]]:
    """Return {cv_text, analysis, rebuilt_pdf, rebuilt_filename} or None."""
    factory = _get_session_factory()
    if factory is None:
        return None
    with factory() as db:
        row = db.get(CvArtifact, doc_id)
        if row is None:
            return None
        analysis = None
        if row.analysis_json:
            try:
                analysis = json.loads(row.analysis_json)
            except (json.JSONDecodeError, TypeError):
                analysis = None
        return {
            "cv_text": row.cv_text,
            "analysis": analysis,
            "rebuilt_pdf": row.rebuilt_pdf,
            "rebuilt_filename": row.rebuilt_filename,
        }


def delete_cv_artifact(doc_id: str) -> bool:
    """Delete a CV artifact row. True if it existed."""
    factory = _get_session_factory()
    if factory is None:
        return False
    with _lock, factory() as db:
        row = db.get(CvArtifact, doc_id)
        if row is None:
            return False
        db.delete(row)
        db.commit()
        return True


# ---------------------------------------------------------------------------
# Agent runs — per-agent saved sessions + background-job records
# (multi-agent parallel sessions: every research run,
# CV analysis/match/rebuild and agent-chat answer gets one row)
# ---------------------------------------------------------------------------

_RUN_STEPS_MAX = 50
_RUN_TITLE_MAX_CHARS = 80


def _run_steps(row: Any) -> List[str]:
    raw = _get(row, "steps_json")
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _run_dict(row: Any, with_result: bool = True) -> Dict[str, Any]:
    data = {
        "id": _get(row, "id"),
        "agent": _get(row, "agent"),
        "title": _get(row, "title"),
        "input_summary": _get(row, "input_summary"),
        "status": _get(row, "status"),
        "stage": _get(row, "stage") or "",
        "progress": _get(row, "progress") or 0,
        "steps": _run_steps(row),
        "result_summary": _get(row, "result_summary"),
        "error": _get(row, "error"),
        "created_at": _iso(_get(row, "created_at")),
        "updated_at": _iso(_get(row, "updated_at")),
    }
    if with_result:
        raw = _get(row, "result_json")
        if raw:
            try:
                data["result"] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                data["result"] = None
        else:
            data["result"] = None
    return data


def _run_title(text: str) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= _RUN_TITLE_MAX_CHARS:
        return clean or "Untitled run"
    cut = clean[: _RUN_TITLE_MAX_CHARS + 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.strip() or "Untitled run"


def create_run(
    agent: str,
    title: str,
    input_summary: Optional[str] = None,
    run_id: Optional[str] = None,
    status: str = "processing",
    stage: str = "",
    progress: int = 0,
    result: Optional[Dict[str, Any]] = None,
    result_summary: Optional[str] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a run record. ``run_id`` is given by callers that already
    own an id (background jobs: the run id IS the job id, so the same id
    polls the job and reopens the run). Otherwise a fresh id is made."""
    run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
    now = _now()
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            _memory["runs"][run_id] = {
                "id": run_id,
                "agent": agent,
                "title": _run_title(title),
                "input_summary": input_summary,
                "status": status,
                "stage": stage,
                "progress": progress,
                "steps_json": json.dumps([]),
                "result_json": (
                    json.dumps(result, ensure_ascii=False)
                    if result is not None
                    else None
                ),
                "result_summary": result_summary,
                "error": error,
                "created_at": now,
                "updated_at": now,
            }
            return _run_dict(_memory["runs"][run_id])
    with _lock, factory() as db:
        row = AgentRun(
            id=run_id,
            agent=agent,
            title=_run_title(title),
            input_summary=input_summary,
            status=status,
            stage=stage,
            progress=progress,
            steps_json=json.dumps([]),
            result_json=(
                json.dumps(result, ensure_ascii=False)
                if result is not None
                else None
            ),
            result_summary=result_summary,
            error=error,
            created_at=now,
            updated_at=now,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return _run_dict(row)


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    """One run with its full saved result, or None."""
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            row = _memory["runs"].get(run_id)
            return _run_dict(row) if row is not None else None
    with factory() as db:
        row = db.get(AgentRun, run_id)
        return _run_dict(row) if row is not None else None


def list_runs(agent: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    """All runs, most recently updated first. ``agent`` filters
    (research | cv | general_chat | ...). The list view
    omits the full result JSON — reopen a run to get it."""
    limit = max(1, min(int(limit), 100))
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            rows = sorted(
                _memory["runs"].values(),
                key=lambda r: r["updated_at"],
                reverse=True,
            )
            if agent:
                rows = [r for r in rows if r["agent"] == agent]
            return [_run_dict(r, with_result=False) for r in rows[:limit]]
    with factory() as db:
        query = select(AgentRun).order_by(AgentRun.updated_at.desc())
        if agent:
            query = query.where(AgentRun.agent == agent)
        rows = db.execute(query.limit(limit)).scalars().all()
        return [_run_dict(r, with_result=False) for r in rows]


def update_run(
    run_id: str,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    progress: Optional[int] = None,
    step: Optional[str] = None,
    result: Any = _UNSET,
    result_summary: Optional[str] = None,
    error: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update a run's live state. ``step`` appends one progress line
    (capped at 50, oldest dropped). ``result``=_UNSET leaves the saved
    result alone; anything else (including None) replaces it. Returns
    the updated run, or None when the id does not exist."""
    now = _now()
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            row = _memory["runs"].get(run_id)
            if row is None:
                return None
            if status is not None:
                row["status"] = status
            if stage is not None:
                row["stage"] = stage
            if progress is not None:
                row["progress"] = max(0, min(100, int(progress)))
            if step:
                steps = _run_steps(row)
                steps.append(step)
                row["steps_json"] = json.dumps(steps[-_RUN_STEPS_MAX:])
            if result is not _UNSET:
                row["result_json"] = (
                    json.dumps(result, ensure_ascii=False)
                    if result is not None
                    else None
                )
            if result_summary is not None:
                row["result_summary"] = result_summary
            if error is not None:
                row["error"] = error
            row["updated_at"] = now
            return _run_dict(row)
    with _lock, factory() as db:
        row = db.get(AgentRun, run_id)
        if row is None:
            return None
        if status is not None:
            row.status = status
        if stage is not None:
            row.stage = stage
        if progress is not None:
            row.progress = max(0, min(100, int(progress)))
        if step:
            steps = _run_steps(row)
            steps.append(step)
            row.steps_json = json.dumps(steps[-_RUN_STEPS_MAX:])
        if result is not _UNSET:
            row.result_json = (
                json.dumps(result, ensure_ascii=False)
                if result is not None
                else None
            )
        if result_summary is not None:
            row.result_summary = result_summary
        if error is not None:
            row.error = error
        row.updated_at = now
        db.commit()
        db.refresh(row)
        return _run_dict(row)


def delete_run(run_id: str) -> bool:
    """Delete a run record. True if it existed."""
    factory = _get_session_factory()
    if factory is None:
        with _lock:
            return _memory["runs"].pop(run_id, None) is not None
    with _lock, factory() as db:
        row = db.get(AgentRun, run_id)
        if row is None:
            return False
        db.delete(row)
        db.commit()
        return True
