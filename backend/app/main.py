import os
import re
import uuid
import json
import time
import asyncio
import logging
from pathlib import Path
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sse_starlette.sse import EventSourceResponse

from app import store
from app.config import settings
from app.jobs import (
    RESEARCH_RUN_TIMEOUT_SECONDS,
    public_research_error,
    research_summary,
    research_timeout_message,
    run_research_job,
    start_background,
    stream_research_events,
)
from app.schemas import UploadResponse, QueryRequest, QueryResponse, DocumentChunk, DocumentInfo, SummaryRequest, SummaryResponse, ResearchRequest, ResearchReport, AgentChatRequest, AgentChatResponse, CvMatchRequest, ChatMessageRequest, ChatSessionCreateRequest, ChatSessionDetailResponse, ChatSessionResponse, AgentRunResponse, AgentRunDetailResponse, JobResponse, WebsiteScrapeRequest, WebsiteScrapeResponse, WebsiteDetails, ScraperBatchRequest, ScraperBatchStartResponse, ScraperBatchStatus
from app.scraper_batch import (
    BATCH_MAX_URLS,
    batch_to_csv,
    batch_to_excel,
    batch_to_json,
    get_batch_state,
    start_scraper_batch,
)
from app.scraper_client import (
    ScraperNotConfiguredError,
    ScraperServiceError,
    WebsiteScrapeError,
    find_website_doc,
    get_system_info_on_service,
    scrape_website,
    validate_url,
)
from app.answer_cache import get_cached_answer, store_answer
from app.agents.general_chat import stream_general_chat
from app.agents.router import (
    _classify,
    is_general_concept_question,
    run_agent,
    run_agent_stream,
)
from app.summarizer import (
    generate_summary,
    get_cached_summary,
    delete_cached_summaries,
    DocumentNotFoundError,
    SummaryNotGeneratedError,
)
from app.parser import calculate_md5, parse_document
from app.cv_analyzer import (
    analyze_cv_text,
    delete_cv_artifacts,
    get_cached_cv_analysis,
    get_cv_text,
    store_cv_text,
)
from app.cv_jd_match import match_jd_against_cv
from app.cv_rebuild import get_rebuilt_pdf, rebuild_cv
from app.embeddings import embedding_engine
from app.vectorstore import vector_store
from app.hybrid_retriever import hybrid_retriever
from app.reranker import reranker
from app.llm import llm_client
from app.celery_app import (
    execute_ingestion_pipeline,
    task_progress_state,
    update_task_progress,
    celery_app
)

# Logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("rag_fastapi")

# Upload size limit: must match the gateway multer limit (20 MB) and the
# frontend check in FileUploader.jsx. Change all three together.
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024

# CV Analyzer (Phase 5a): a CV is short, so the limit is lower than the
# 20 MB document upload limit.
CV_MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024

# Agent chat (Phase 4): overall deadline for one agent run in the chat
# session endpoint. A run that exceeds it ends with a clear error
# instead of spinning forever (web research on obscure topics is the
# slowest path: searches + page fetches + tool loops + fact-check).
AGENT_RUN_TIMEOUT_SECONDS = 120


def _safe_filename(filename: str) -> str:
    """Strip directory components and allowlist characters (path traversal fix)."""
    base = Path(filename or "uploaded_document").name
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return safe or "uploaded_document"

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description="Ultra-fast zero-hallucination RAG Document Chatbot Engine"
)

# Enable CORS for local Vite dev server and Node gateway
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("Initializing RAG AI Engine: Fast port binding mode...")
    try:
        hybrid_retriever.update_bm25_index()
    except Exception as e:
        logger.warning(f"Initial BM25 index notice: {e}")
    logger.info("RAG Engine started successfully. Port bound.")

    # A restart empties the in-memory batch queue: any scraper run
    # still marked "queued" can never start — fail it cleanly
    # instead of leaving it queued forever in History.
    try:
        for run in store.list_runs(agent="scraper", limit=100):
            if run.get("status") == "queued":
                store.update_run(
                    run["id"],
                    status="error",
                    stage="Failed",
                    error="Interrupted by a restart — please start the batch again.",
                )
    except Exception as e:
        logger.warning(f"Stale batch cleanup notice: {e}")

    # Background pre-warm ONNX model so user uploads never wait for initial download
    async def prewarm_onnx():
        try:
            logger.info("Pre-warming ONNX model in background...")
            _ = embedding_engine.model
            logger.info("ONNX model pre-warmed and cached.")
        except Exception as err:
            logger.warning(f"Background prewarm notice: {err}")
    asyncio.create_task(prewarm_onnx())

@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Ultra-Fast Fact-Grounding RAG Engine",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/api/session")
async def get_session():
    return {"token": "session-active", "status": "authenticated"}

@app.get("/api/health")
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "RAG Core AI Backend",
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "reranker_model": settings.RERANKER_MODEL_NAME,
        "groq_model": settings.GROQ_MODEL,
        "groq_configured": bool(settings.GROQ_API_KEY and settings.GROQ_API_KEY != "your_groq_api_key_here"),
        # False until DATABASE_URL is set — chat history is then
        # in-memory only and lost on restart (see app/store.py).
        "chat_persistent": store.is_persistent(),
    }

@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Handle document upload with MD5 cache verification and background ingestion.
    - If MD5 hash exists in ChromaDB: instant 0-second cache hit!
    - If new: runs asynchronous ingestion pipeline and emits progress.
    """
    filename = file.filename or "uploaded_document"
    contents = await file.read()
    
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum upload size is 20 MB.",
        )

    # Step 5: MD5 Deduplication Check
    file_hash = calculate_md5(contents)
    cache_hit = vector_store.check_hash_exists(file_hash)

    if cache_hit:
        doc_id = cache_hit["doc_id"]
        logger.info(f"MD5 Cache Hit for {filename} (Hash: {file_hash}). Skipping ingestion.")
        # Ensure BM25 has this doc indexed
        hybrid_retriever.update_bm25_index(doc_id)
        return UploadResponse(
            task_id=f"cached_{file_hash}",
            doc_id=doc_id,
            filename=filename,
            cached=True,
            status="completed",
            total_pages=cache_hit.get("total_pages", 1),
            total_chunks=cache_hit.get("total_chunks", 0),
            message="Document already indexed in ChromaDB. Loaded instantly (0s delay)."
        )

    # Cache Miss: Generate new doc_id and task_id
    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    task_id = f"task_{uuid.uuid4().hex[:12]}"

    # Save to disk buffer (sanitized filename: no directory components,
    # allowlisted characters only — prevents path traversal via file.filename)
    file_path = settings.UPLOAD_DIR / f"{doc_id}_{_safe_filename(filename)}"
    with open(file_path, "wb") as f:
        f.write(contents)

    # Initialize task progress
    update_task_progress(task_id, doc_id, filename, "queued", 5, "Upload received, starting background worker...")

    # Offload to Background Task
    background_tasks.add_task(
        execute_ingestion_pipeline,
        file_bytes=contents,
        filename=filename,
        doc_id=doc_id,
        task_id=task_id,
        file_hash=file_hash
    )

    return UploadResponse(
        task_id=task_id,
        doc_id=doc_id,
        filename=filename,
        cached=False,
        status="processing",
        total_pages=0,
        total_chunks=0,
        message="Upload accepted. Background worker processing document..."
    )

@app.get("/api/progress/{task_id}")
async def get_progress_stream(request: Request, task_id: str):
    """
    Server-Sent Events (SSE) streaming endpoint for real-time progress bar (0% - 100%).
    """
    async def event_generator():
        last_progress = -1
        while True:
            if await request.is_disconnected():
                break

            state = task_progress_state.get(task_id)
            if state:
                if state["progress"] != last_progress:
                    last_progress = state["progress"]
                    yield {
                        "event": "progress",
                        "data": json.dumps(state)
                    }
                else:
                    # Keep-alive heartbeat ping to prevent cloud proxy disconnects
                    yield {"comment": "ping"}
                if state["status"] in ["completed", "error"]:
                    break
            else:
                yield {"comment": "waiting"}
                # If cached task
                if task_id.startswith("cached_"):
                    yield {
                        "event": "progress",
                        "data": json.dumps({
                            "task_id": task_id,
                            "status": "completed",
                            "progress": 100,
                            "message": "Loaded instantly from ChromaDB cache."
                        })
                    }
                    break
            await asyncio.sleep(0.4)

    return EventSourceResponse(event_generator())

@app.get("/api/progress/{task_id}/status")
async def get_task_progress_status(task_id: str):
    """Direct polling fallback for progress bar."""
    state = task_progress_state.get(task_id)
    if not state:
        if task_id.startswith("cached_"):
            return {"task_id": task_id, "status": "completed", "progress": 100, "message": "Loaded instantly from ChromaDB cache."}
        return {"task_id": task_id, "status": "processing", "progress": 50, "message": "Indexing document..."}
    return state

@app.post("/api/query")
async def query_document(request: QueryRequest):
    """
    Online Querying Pipeline:
    1. Hybrid Search: Dense Vector (ChromaDB) + Sparse (BM25) -> Top 20 Candidates
    2. Hybrid Relevance Reranking -> Top 3 verified chunks
    3. LLM Response: Stream tokens via SSE using Groq API and strict guardrail prompt
    """
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    clean_q = query_text.lower()
    # Whole-word greeting match only: the FIRST word must be a greeting word
    # (or the whole query must be a greeting phrase). Prefix matching broke
    # real queries such as "history" / "hybrid" ("hi"/"hy" prefix).
    GREETING_WORDS = {"hy", "hi", "hello", "hey", "salam", "assalam", "halo"}
    GREETING_PHRASES = {"kaise ho", "kya haal", "good morning", "good evening", "who are you"}
    _first_words = re.findall(r"[a-z]+", clean_q)
    is_greeting = (bool(_first_words) and _first_words[0] in GREETING_WORDS) or clean_q in GREETING_PHRASES
    all_docs = vector_store.get_all_documents()
    has_docs = bool(all_docs)
    start_time = time.time()

    # General concept question ("What is LangChain?") gets a general
    # answer even with a document open — never the document refusal.
    doc_names = [d.get("filename", "") for d in all_docs]
    if is_greeting or not has_docs or is_general_concept_question(
        query_text, doc_names
    ):
        # Normal question with no document open: answer it directly
        # with the fast model instead of a canned "upload a PDF"
        # message (Saad, 15 Dec 2026 — "who is pm of pakistan" got
        # the upload greeting, not an answer).
        from app.agents.general_chat import stream_general_chat

        async def sse_general():
            yield {"event": "sources", "data": json.dumps({"sources": [], "retrieval_time": 0.0})}
            try:
                async for token in stream_general_chat(query_text):
                    yield {"event": "token", "data": json.dumps({"token": token})}
            except Exception as e:
                logger.error(f"General chat stream failed: {e}", exc_info=True)
                yield {"event": "token", "data": json.dumps({"token": f"\n\n[Error generating answer: {str(e)}]"})}
            yield {"event": "done", "data": json.dumps({"total_time": round(time.time() - start_time, 3)})}
        return EventSourceResponse(sse_general())

    async def sse_chat_generator():
        try:
            # Step 6: Hybrid Search Retrieval (Top 20 candidates)
            candidates = await asyncio.to_thread(
                hybrid_retriever.retrieve, query=query_text, doc_id=request.doc_id
            )

            # Step 7: Hybrid Relevance Reranking (Top 3 chunks)
            top_3_chunks = await asyncio.to_thread(
                reranker.rerank,
                query=query_text,
                candidates=candidates,
                top_k=settings.TOP_K_RERANK,
            )
        except Exception as e:
            logger.error(f"Error during retrieval/reranking: {e}", exc_info=True)
            top_3_chunks = []

        retrieval_latency = time.time() - start_time
        logger.info(f"Retrieval + Rerank took {retrieval_latency:.3f}s. Top chunks: {len(top_3_chunks)}")

        # Format sources for client citation drawer
        formatted_sources = [
            {
                "chunk_id": c.get("chunk_id"),
                "doc_id": c.get("doc_id"),
                "filename": c.get("filename"),
                "page_number": c.get("page_number", 1),
                "text": c.get("text"),
                "score": round(c.get("rerank_score", c.get("score", 0.0)), 4),
                "source_type": c.get("source", "hybrid")
            }
            for c in top_3_chunks
        ]

        # First event: deliver verified source citations
        yield {
            "event": "sources",
            "data": json.dumps({
                "sources": formatted_sources,
                "retrieval_time": round(retrieval_latency, 3),
                "retrieval_breakdown": hybrid_retriever.last_timing,
            })
        }

        # Step 8: Stream LLM tokens
        try:
            async for token in llm_client.stream_answer(query_text, top_3_chunks):
                yield {
                    "event": "token",
                    "data": json.dumps({"token": token})
                }
        except Exception as e:
            logger.error(f"Error streaming LLM tokens: {e}", exc_info=True)
            yield {
                "event": "token",
                "data": json.dumps({"token": f"\n\n[Error generating answer: {str(e)}]"})
            }

        # Final event: Done
        total_time = round(time.time() - start_time, 3)
        yield {
            "event": "done",
            "data": json.dumps({"total_time": total_time})
        }

    return EventSourceResponse(sse_chat_generator())

@app.get("/api/documents")
async def list_documents():
    """List all ingested documents and stats."""
    docs = vector_store.get_all_documents()
    return {"documents": docs, "total": len(docs)}


@app.post("/api/documents/from-url", response_model=WebsiteScrapeResponse)
async def scrape_website_document(
    request: WebsiteScrapeRequest,
    background_tasks: BackgroundTasks,
):
    """Scrape a public website into a searchable document.

    The page itself is read by Saad's scraper service (Node +
    Puppeteer, its own Render service — see SCRAPER_SERVICE_URL).
    DocuMind only sends the URL and receives the extracted details
    (name, description, emails, phones, about text), then indexes
    them through the same ingestion pipeline as an uploaded file
    (source_type "website", URL recorded in chunk metadata) so
    Doc Q&A can answer questions about the site.
    """
    try:
        url = validate_url(request.url)
    except WebsiteScrapeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # URL dedupe (PR #26): already scraped once? Return the existing
    # document instantly — no Puppeteer run, no re-embedding. The
    # content-hash check below only fires when the text is
    # byte-identical; the URL is stable across runs, so this is
    # the check that actually stops re-scraping.
    existing = find_website_doc(url)
    if existing is not None:
        doc_id = existing["doc_id"]
        filename = existing.get("filename", "website.txt")
        logger.info(f"Website URL cache hit for {url} (doc {doc_id}).")
        hybrid_retriever.update_bm25_index(doc_id)
        return WebsiteScrapeResponse(
            task_id=f"cached_url_{doc_id}",
            doc_id=doc_id,
            filename=filename,
            cached=True,
            status="completed",
            total_pages=existing.get("total_pages", 1),
            total_chunks=existing.get("chunk_count", 0),
            message="Website already scraped. Loaded instantly (0s delay).",
            url=url,
            details=WebsiteDetails(
                url=url,
                name=filename[:-4] if filename.endswith(".txt") else filename,
            ),
        )

    try:
        details, doc_text = await scrape_website(url)
    except ScraperNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ScraperServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    text_bytes = doc_text.encode("utf-8")
    file_hash = calculate_md5(text_bytes)

    # Same content already indexed? Return the existing doc instantly.
    cache_hit = vector_store.check_hash_exists(file_hash)
    if cache_hit:
        doc_id = cache_hit["doc_id"]
        logger.info(f"Website cache hit for {url} (Hash: {file_hash}).")
        hybrid_retriever.update_bm25_index(doc_id)
        return WebsiteScrapeResponse(
            task_id=f"cached_{file_hash}",
            doc_id=doc_id,
            filename=cache_hit.get("filename", "website.txt"),
            cached=True,
            status="completed",
            total_pages=cache_hit.get("total_pages", 1),
            total_chunks=cache_hit.get("total_chunks", 0),
            message="Website already indexed in ChromaDB. Loaded instantly (0s delay).",
            url=url,
            details=details,
        )

    doc_id = f"doc_{uuid.uuid4().hex[:8]}"
    task_id = f"task_{uuid.uuid4().hex[:12]}"
    # Display name: site name when we have one, else the hostname.
    host = url.split("://", 1)[-1].split("/", 1)[0]
    display = details.name or host
    filename = _safe_filename(f"{display}.txt")

    file_path = settings.UPLOAD_DIR / f"{doc_id}_{filename}"
    with open(file_path, "wb") as f:
        f.write(text_bytes)

    update_task_progress(task_id, doc_id, filename, "queued", 5, "Website scraped, starting background worker...")
    background_tasks.add_task(
        execute_ingestion_pipeline,
        file_bytes=text_bytes,
        filename=filename,
        doc_id=doc_id,
        task_id=task_id,
        file_hash=file_hash,
        extra_meta={"source_type": "website", "source_url": url},
    )

    return WebsiteScrapeResponse(
        task_id=task_id,
        doc_id=doc_id,
        filename=filename,
        cached=False,
        status="processing",
        total_pages=0,
        total_chunks=0,
        message="Website scraped. Background worker indexing document...",
        url=url,
        details=details,
    )


@app.post("/api/scraper/batch", response_model=ScraperBatchStartResponse, status_code=202)
async def start_batch_scrape(request: ScraperBatchRequest):
    """Batch website scraping (Scraper Agents section): paste many
    URLs, scrape them all in one go — the tool's /start-scrape flow.

    Returns 202 + batch_id immediately; poll
    GET /api/scraper/batch/{batch_id} for live progress and the
    per-site results. A URL that fails validation becomes a failed
    row instead of killing the batch; a second batch while one
    runs is QUEUED (202, with its place in line) and starts
    automatically when the running batch finishes — only a full
    waiting line (5) answers 409.
    """
    if not (settings.SCRAPER_SERVICE_URL or "").strip():
        raise HTTPException(
            status_code=503,
            detail=(
                "The website scraper service is not connected yet. "
                "Set SCRAPER_SERVICE_URL on the backend to the scraper "
                "service's URL."
            ),
        )
    try:
        return start_scraper_batch(request.urls, request.workerCount)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/scraper/batch/{batch_id}", response_model=ScraperBatchStatus)
async def get_batch_scrape(batch_id: str):
    """Poll a batch scrape: live status, progress, statistics and
    the per-site results (partial rows appear while it runs)."""
    state = get_batch_state(batch_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"No batch {batch_id}.")
    return state


@app.get("/api/scraper/batch/{batch_id}/export")
async def export_batch_scrape(batch_id: str, format: str = "json"):
    """Download a finished batch's results as JSON, CSV or Excel —
    the same columns as the tool's own export (url, domain, title,
    metaDescription, personalNumber, primaryEmail, primaryPhone,
    address, businessHours, social links, allEmails, allPhones,
    allPersonNames, success, error, processingTime)."""
    fmt = (format or "").lower()
    if fmt not in ("json", "csv", "excel", "xlsx"):
        raise HTTPException(
            status_code=400, detail="format must be json, csv or excel."
        )
    state = get_batch_state(batch_id)
    if state is None:
        raise HTTPException(status_code=404, detail=f"No batch {batch_id}.")
    if state.get("status") not in ("done", "error"):
        raise HTTPException(
            status_code=409, detail="The batch is still running — please wait for it to finish."
        )
    results = state.get("results") or []
    short = batch_id.replace("run_", "")[:8]
    if fmt == "json":
        return Response(
            content=batch_to_json(results),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="scrape-results-{short}.json"'
            },
        )
    if fmt == "csv":
        return Response(
            content=batch_to_csv(results),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="scrape-results-{short}.csv"'
            },
        )
    return Response(
        content=batch_to_excel(results),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": f'attachment; filename="scrape-results-{short}.xlsx"'
        },
    )


@app.get("/api/scraper/system-info")
async def get_scraper_system_info():
    """The scraper service's machine info (CPUs, memory) — the
    Scraper panel sizes the worker-count input from it, like the
    tool's own UI does. 503 when the service is not connected."""
    try:
        return await get_system_info_on_service()
    except ScraperNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ScraperServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

@app.post("/api/documents/{doc_id}/summary", response_model=SummaryResponse)
async def create_document_summary(doc_id: str, request: SummaryRequest = SummaryRequest()):
    """Generate (or return the cached) structured summary for a document.

    detail="short": TL;DR + 5 key points.
    detail="detailed": short + numbers/dates + action items.
    force=true ignores the cache and regenerates.
    Map-reduce over the document's stored ChromaDB chunks; the result is
    cached as a JSON file so repeat requests cost no LLM call.
    """
    if request.detail not in ("short", "detailed"):
        raise HTTPException(status_code=400, detail="detail must be 'short' or 'detailed'.")
    try:
        result = await generate_summary(doc_id, detail=request.detail, force=request.force)
    except DocumentNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        # GROQ_API_KEY missing (llm_client.complete raises RuntimeError)
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Summary generation failed for {doc_id}: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"Summary generation failed: {e}")
    return SummaryResponse(**result)

@app.get("/api/documents/{doc_id}/summary", response_model=SummaryResponse)
async def read_document_summary(doc_id: str, detail: str = "short"):
    """Return a previously generated summary (404 if none exists yet)."""
    if detail not in ("short", "detailed"):
        raise HTTPException(status_code=400, detail="detail must be 'short' or 'detailed'.")
    try:
        result = get_cached_summary(doc_id, detail=detail)
    except SummaryNotGeneratedError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return SummaryResponse(**result)

@app.post("/api/cv/analyze")
async def analyze_cv(file: UploadFile = File(...)):
    """CV Analyzer (Phase 5a): upload a CV PDF, get a structured report.

    Returns the full report JSON (overall score, category scores,
    strengths, issues with suggestions, top 3 fixes) plus doc_id.
    The report is cached, so GET /api/cv/analyze/{doc_id} serves it
    again without re-running the analysis.
    """
    filename = file.filename or "cv.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Please upload a PDF file."
        )
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > CV_MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum CV upload size is 5 MB.",
        )

    try:
        pages_data, total_pages, _file_hash = parse_document(contents, filename)
    except Exception as e:
        logger.error(f"CV parse failed for {filename!r}: {e}", exc_info=True)
        raise HTTPException(
            status_code=422,
            detail="We couldn't read this PDF. Please upload a valid PDF file.",
        )
    cv_text = "\n".join(p["text"] for p in pages_data).strip()
    if len(cv_text) < 50:
        raise HTTPException(
            status_code=422,
            detail=(
                "We couldn't read any text from this PDF. It may be a "
                "scanned image — please upload a text-based PDF."
            ),
        )

    doc_id = f"cv_{uuid.uuid4().hex[:8]}"
    # Store the parsed text: JD matching (5b) and the rebuild (5c)
    # need it again without a re-upload.
    store_cv_text(doc_id, cv_text)
    # The LLM call is synchronous; run it off the event loop like the
    # agent endpoint does (asyncio.to_thread).
    report = await asyncio.to_thread(
        analyze_cv_text, cv_text, doc_id, filename, total_pages
    )
    # Save the run (multi-agent History): reopening it shows the
    # report without re-running the analysis.
    try:
        score = report.get("overall_score")
        store.create_run(
            "cv",
            f"CV analysis — {filename}",
            input_summary=f"{filename} ({total_pages} pages)",
            status="done",
            result=report,
            result_summary=(
                f"Score {score}/100" if score is not None else "Analysis complete"
            ),
        )
    except Exception:
        logger.debug("CV run recording failed", exc_info=True)
    return report


@app.get("/api/cv/analyze/{doc_id}")
async def read_cv_analysis(doc_id: str):
    """Return a cached CV analysis report (see POST /api/cv/analyze)."""
    try:
        return get_cached_cv_analysis(doc_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail=f"No CV analysis found for {doc_id}."
        )


@app.post("/api/cv/analyze/{doc_id}/match")
async def match_cv_against_job(doc_id: str, request: CvMatchRequest):
    """CV Analyzer (Phase 5b): match an analyzed CV against a job
    description. Returns the match report (score, matched/missing
    skills, keyword coverage, experience fit, suggestions). The report
    is cached, so a repeat view does not re-run the LLM.
    """
    job_description = (request.job_description or "").strip()
    if len(job_description) < 30:
        raise HTTPException(
            status_code=422,
            detail=(
                "Please paste a job description — at least a few lines "
                "describing the role and its requirements."
            ),
        )
    if len(job_description) > 15000:
        raise HTTPException(
            status_code=422,
            detail="Job description is too long (max 15,000 characters).",
        )
    try:
        cv_text = get_cv_text(doc_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No CV found for {doc_id}. Analyze a CV first.",
        )
    report = await asyncio.to_thread(
        match_jd_against_cv, cv_text, job_description, doc_id
    )
    try:
        store.create_run(
            "cv",
            f"JD match — {doc_id}",
            input_summary=job_description[:200],
            status="done",
            result=report,
            result_summary=f"Match {report.get('match_score')}/100",
        )
    except Exception:
        logger.debug("CV run recording failed", exc_info=True)
    return report


@app.post("/api/cv/analyze/{doc_id}/rebuild")
async def rebuild_cv_pdf(doc_id: str):
    """CV Analyzer (Phase 5c): rebuild the analyzed CV as a clean,
    ATS-friendly PDF (Saad's revised-CV pattern) and download it.
    The PDF is cached, so GET serves it again without rebuilding.
    """
    try:
        cv_text = get_cv_text(doc_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No CV found for {doc_id}. Analyze a CV first.",
        )
    try:
        pdf_bytes, filename, _structured = await asyncio.to_thread(
            rebuild_cv, doc_id, cv_text
        )
    except ValueError as e:
        raise HTTPException(status_code=502, detail=str(e))
    # The run stores a pointer (doc_id + filename), not the PDF
    # bytes — GET /api/cv/analyze/{doc_id}/rebuild serves the file.
    try:
        store.create_run(
            "cv",
            f"Rebuilt CV — {filename}",
            input_summary=doc_id,
            status="done",
            result={"doc_id": doc_id, "filename": filename},
            result_summary=f"Rebuilt CV ready: {filename}",
        )
    except Exception:
        logger.debug("CV run recording failed", exc_info=True)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/cv/analyze/{doc_id}/rebuild")
async def download_rebuilt_cv(doc_id: str):
    """Download a previously rebuilt CV PDF (see POST rebuild)."""
    try:
        pdf_bytes, filename = get_rebuilt_pdf(doc_id)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"No rebuilt CV found for {doc_id}. Rebuild it first.",
        )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Kept importable from app.main (tests import it): the sanitizer
# lives in app.jobs so the background runner can use it too.
_public_research_error = public_research_error


@app.post("/api/research")
async def research_topic(request: ResearchRequest):
    """Web research agent (Phase 3): research any topic on the live web.

    Default: streams SSE events ({"event": "step"} while the agent
    searches and reads pages, then {"event": "report"} with the
    structured report, then {"event": "done"}). With
    {"background": true} it returns 202 + job_id immediately and
    runs in the background — poll GET /api/jobs/{job_id}.

    Either way the run is saved (agent "research"), so History can
    reopen the report without re-running the agent.
    """
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Research query cannot be empty.")
    if len(query) > 500:
        raise HTTPException(status_code=400, detail="Research query is too long (max 500 characters).")

    if request.background:
        run = store.create_run(
            "research",
            query,
            input_summary=(request.context or "").strip() or query,
            status="queued",
            stage="Queued",
            progress=0,
        )
        start_background(run_research_job(run["id"], query, request.context))
        return JSONResponse(
            status_code=202,
            content={
                "job_id": run["id"],
                "agent": "research",
                "status": "queued",
                "stage": "Queued",
                "progress": 0,
            },
        )

    async def sse_research_generator():
        # The run is created here, inside the generator — if the client
        # goes away before the stream even starts, no run exists to
        # get stuck in "processing".
        run = store.create_run(
            "research",
            query,
            input_summary=(request.context or "").strip() or query,
            status="processing",
            stage="Searching the web",
            progress=5,
        )
        run_id = run["id"]
        try:
            # Shared driver with the background job: same events, same
            # overall deadline (120s). A hung run ends with a clear
            # error instead of streaming forever.
            async for event in stream_research_events(
                query,
                context=request.context,
                timeout_seconds=RESEARCH_RUN_TIMEOUT_SECONDS,
            ):
                if event.get("type") == "report":
                    report = event.get("report") or {}
                    try:
                        store.update_run(
                            run_id,
                            status="done",
                            stage="Report ready",
                            progress=100,
                            result=report,
                            result_summary=research_summary(report),
                        )
                    except Exception:
                        logger.debug("Research run recording failed", exc_info=True)
                yield {"event": event.get("type", "step"), "data": json.dumps(event)}
        except asyncio.TimeoutError:
            logger.warning(
                f"Research timed out after {RESEARCH_RUN_TIMEOUT_SECONDS}s for {query!r}"
            )
            message = research_timeout_message(RESEARCH_RUN_TIMEOUT_SECONDS)
            try:
                store.update_run(run_id, status="error", stage="Failed", error=message)
            except Exception:
                pass
            yield {"event": "error", "data": json.dumps({"error": message})}
        except RuntimeError as e:
            # GROQ_API_KEY missing (llm_client raises RuntimeError).
            try:
                store.update_run(run_id, status="error", stage="Failed", error=str(e))
            except Exception:
                pass
            yield {"event": "error", "data": json.dumps({"error": str(e)})}
        except Exception as e:
            logger.error(f"Research failed for {query!r}: {e}", exc_info=True)
            try:
                store.update_run(
                    run_id, status="error", stage="Failed", error=_public_research_error(e)
                )
            except Exception:
                pass
            yield {"event": "error", "data": json.dumps({"error": _public_research_error(e)})}
        finally:
            # The client went away (or the generator was closed) before
            # the run reached a terminal state: without this the run
            # would sit in "processing" forever and the ResearchPanel
            # would poll it forever. A finished/failed run is already
            # terminal, so this only fires mid-run.
            try:
                current = store.get_run(run_id) or {}
                if current.get("status") == "processing":
                    store.update_run(
                        run_id,
                        status="error",
                        stage="Failed",
                        error="Research was cancelled before it finished. Please try again.",
                    )
            except Exception:
                pass

    return EventSourceResponse(sse_research_generator())


@app.post("/api/agent/chat", response_model=AgentChatResponse)
async def agent_chat(request: AgentChatRequest):
    """Unified main agent (Phase 4): one endpoint for everything.

    The user asks in plain words; the LangGraph router picks the right
    specialist (document Q&A, summary, web research, compare),
    the fact-checker verifies the draft, and the synthesizer returns the
    final answer with citations and the step timeline.
    """
    message = (request.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(message) > 2000:
        raise HTTPException(status_code=400, detail="Message is too long (max 2000 characters).")
    start_time = time.time()
    try:
        result = await asyncio.to_thread(
            run_agent, message, [request.doc_id] if request.doc_id else None
        )
    except RuntimeError as e:
        # GROQ_API_KEY missing (llm_client raises RuntimeError).
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Agent chat failed for {message[:80]!r}: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"Agent failed: {e}")
    # Save the run (multi-agent History): the agent is the routed
    # intent (research / general_chat / qa / summary /
    # compare), so past agent answers reopen without re-running.
    try:
        answer = result.get("answer", "") or ""
        store.create_run(
            result.get("intent", "general_chat"),
            message,
            input_summary=message,
            status="done",
            result={
                "answer": answer,
                "sources": result.get("sources", []),
                "verification": result.get("verification", {}),
            },
            result_summary=answer[:200],
        )
    except Exception:
        logger.debug("Agent run recording failed", exc_info=True)
    return AgentChatResponse(
        answer=result["answer"],
        intent=result["intent"],
        steps=result["steps"],
        sources=result["sources"],
        verification=result["verification"],
        total_time=round(time.time() - start_time, 3),
        cached=bool(result.get("cached", False)),
    )


@app.post("/api/chat/sessions", response_model=ChatSessionResponse, status_code=201)
async def create_chat_session(request: ChatSessionCreateRequest = ChatSessionCreateRequest()):
    """Create a chat session (general chat + saved sessions).

    Returns the session id — the user reopens the conversation with
    it. The title comes from the first user message.
    """
    return store.create_session(request.title)


@app.get("/api/chat/sessions", response_model=List[ChatSessionResponse])
async def list_chat_sessions():
    """All chat sessions, most recently updated first."""
    return store.list_sessions()


@app.get("/api/chat/sessions/{session_id}", response_model=ChatSessionDetailResponse)
async def get_chat_session(session_id: str):
    """One session with its full message history."""
    data = store.get_session(session_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"No chat session {session_id}.")
    return data


@app.delete("/api/chat/sessions/{session_id}")
async def delete_chat_session(session_id: str):
    """Delete a session and its messages."""
    if not store.delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"No chat session {session_id}.")
    return {"status": "success", "message": f"Session {session_id} deleted."}


@app.post("/api/chat/sessions/{session_id}/message")
async def send_chat_session_message(session_id: str, request: ChatMessageRequest):
    """Send a message in a saved chat session.

    Streams SSE events: {"event": "intent"} (the router's decision),
    {"event": "token"} (answer text, as it arrives), then
    {"event": "done"} with the full answer. The user message and the
    final assistant reply are saved in the session, so reopening it
    restores the conversation. General questions stream token by
    token from the LLM; other intents run the main agent and stream
    the finished answer in chunks.
    """
    message = (request.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(message) > 2000:
        raise HTTPException(status_code=400, detail="Message is too long (max 2000 characters).")
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"No chat session {session_id}.")
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in session.get("messages", [])
    ][-20:]
    try:
        store.add_message(session_id, "user", message)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No chat session {session_id}.")

    async def sse_message_generator():
        full_answer = ""
        cached = False
        try:
            has_docs = bool(request.doc_id) or bool(
                await asyncio.to_thread(vector_store.get_all_documents)
            )
            # The attached document goes into the classification too:
            # without it the router cannot tell a document question
            # from a general one and misroutes it to general chat.
            classification = await asyncio.to_thread(
                _classify,
                message,
                has_docs,
                [request.doc_id] if request.doc_id else None,
            )
            intent = classification.get("intent", "general_chat")
            yield {"event": "intent", "data": json.dumps({"intent": intent})}
            if intent == "general_chat":
                # Answer cache (PR #26): a repeat general question
                # costs zero LLM calls. Agent intents are cached
                # inside run_agent_stream instead.
                cached_hit = await asyncio.to_thread(
                    get_cached_answer,
                    message,
                    [request.doc_id] if request.doc_id else None,
                )
                if cached_hit is not None:
                    cached = True
                    full_answer = cached_hit.get("answer", "")
                    yield {
                        "event": "step",
                        "data": json.dumps(
                            {
                                "step": "Served from the answer cache — no LLM call.",
                                "node": "cache",
                            }
                        ),
                    }
                    for i in range(0, len(full_answer), 200):
                        yield {
                            "event": "token",
                            "data": json.dumps({"text": full_answer[i : i + 200]}),
                        }
                else:
                    async for token in stream_general_chat(message, history):
                        full_answer += token
                        yield {"event": "token", "data": json.dumps({"text": token})}
                    # Store it, so the next identical question is a
                    # cache hit (sources are empty for general chat —
                    # no document claims to fingerprint).
                    if full_answer.strip():
                        await asyncio.to_thread(
                            store_answer,
                            message,
                            [request.doc_id] if request.doc_id else None,
                            {
                                "answer": full_answer,
                                "intent": "general_chat",
                                "steps": [],
                                "sources": [],
                                "verification": {},
                            },
                        )
            else:
                # Agent intents stream live step events (router ->
                # specialist -> fact-check -> synthesizer) instead of
                # going silent until the whole graph finishes. Overall
                # deadline so a hung run ends with a clear error
                # instead of spinning forever.
                agent_result = None
                stream = run_agent_stream(
                    message,
                    [request.doc_id] if request.doc_id else None,
                    history,
                )
                deadline = time.monotonic() + AGENT_RUN_TIMEOUT_SECONDS
                try:
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise asyncio.TimeoutError()
                        try:
                            event = await asyncio.wait_for(
                                stream.__anext__(), timeout=remaining
                            )
                        except StopAsyncIteration:
                            break
                        if event.get("type") == "step":
                            yield {
                                "event": "step",
                                "data": json.dumps(
                                    {
                                        "step": event.get("step", ""),
                                        "node": event.get("node", ""),
                                    }
                                ),
                            }
                        elif event.get("type") == "result":
                            agent_result = event.get("result") or {}
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Agent run timed out after {AGENT_RUN_TIMEOUT_SECONDS}s "
                        f"for {message[:80]!r}"
                    )
                    yield {
                        "event": "error",
                        "data": json.dumps(
                            {
                                "error": (
                                    "The agent took too long (over "
                                    f"{AGENT_RUN_TIMEOUT_SECONDS} seconds). "
                                    "Please try a shorter or simpler question."
                                )
                            }
                        ),
                    }
                    return
                finally:
                    await stream.aclose()
                full_answer = (agent_result or {}).get("answer", "")
                cached = bool((agent_result or {}).get("cached", False))
                # Stream the finished answer in chunks so the UI
                # always receives tokens.
                for i in range(0, len(full_answer), 200):
                    yield {
                        "event": "token",
                        "data": json.dumps({"text": full_answer[i : i + 200]}),
                    }
            yield {
                "event": "done",
                "data": json.dumps(
                    {"answer": full_answer, "intent": intent, "cached": cached}
                ),
            }
        except RuntimeError as e:
            # GROQ_API_KEY missing (llm_client raises RuntimeError).
            yield {"event": "error", "data": json.dumps({"error": str(e)})}
        except Exception as e:
            logger.error(f"Chat session message failed: {e}", exc_info=True)
            yield {
                "event": "error",
                "data": json.dumps(
                    {"error": "Sorry, something went wrong. Please try again."}
                ),
            }
        finally:
            if full_answer.strip():
                try:
                    store.add_message(session_id, "assistant", full_answer)
                except KeyError:
                    pass

    return EventSourceResponse(sse_message_generator())


# ---------------------------------------------------------------------------
# Agent runs (History) + background jobs (multi-agent parallel sessions)
# ---------------------------------------------------------------------------


@app.get("/api/runs", response_model=List[AgentRunResponse])
async def list_agent_runs(agent: Optional[str] = None, limit: int = 50):
    """Saved runs of every agent (History): research, CV,
    agent chat — most recent first. ``agent`` filters by agent.
    The list omits the full result; reopen a run to get it."""
    return store.list_runs(agent=agent, limit=limit)


@app.get("/api/runs/{run_id}", response_model=AgentRunDetailResponse)
async def get_agent_run(run_id: str):
    """One saved run with its full result — reopen a past report,
    summary or CV result without re-running the agent."""
    data = store.get_run(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"No run {run_id}.")
    return data


@app.delete("/api/runs/{run_id}")
async def delete_agent_run(run_id: str):
    """Delete a saved run."""
    if not store.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"No run {run_id}.")
    return {"status": "success", "message": f"Run {run_id} deleted."}


@app.get("/api/jobs/{job_id}", response_model=JobResponse)
async def get_background_job(job_id: str):
    """Poll a background job (research): live status,
    stage, progress and steps while it runs; the full result when
    it is done. A job id IS a run id — the same record backs both."""
    data = store.get_run(job_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"No job {job_id}.")
    return {
        "job_id": data["id"],
        "agent": data["agent"],
        "status": data["status"],
        "stage": data["stage"],
        "progress": data["progress"],
        "steps": data["steps"],
        "result": data.get("result"),
        "error": data.get("error"),
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its chunks from ChromaDB."""
    try:
        vector_store.collection.delete(where={"doc_id": doc_id})
        hybrid_retriever.update_bm25_index()
        delete_cached_summaries(doc_id)
        delete_cv_artifacts(doc_id)
        return {"status": "success", "message": f"Document {doc_id} deleted."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
