import os
# Memory stability & thread limits for lightweight cloud hosting (e.g. Render 512MB RAM)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Proxy bypass lists: some sandboxes set bracketed IPv6 literals (e.g.
# "[::1]") in NO_PROXY/no_proxy, which httpx cannot parse and which then
# breaks outbound calls (oEmbed, Supadata). Drop those entries only.
for _var in ("NO_PROXY", "no_proxy"):
    _val = os.environ.get(_var)
    if _val:
        _kept = [p for p in _val.split(",") if not p.strip().startswith("[")]
        os.environ[_var] = ",".join(_kept)

from pathlib import Path
from pydantic_settings import BaseSettings

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent

class Settings(BaseSettings):
    # API & Host Settings
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = 8000
    PROJECT_NAME: str = "Ultra-Fast Fact-Grounding RAG Engine"
    
    # LLM Settings (Groq)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    
    # Hugging Face Configuration
    HF_TOKEN: str = ""
    
    # Storage Paths
    DATA_DIR: Path = BASE_DIR / "data"
    CHROMA_PERSIST_DIR: Path = BASE_DIR / "data" / "chroma"
    CACHE_DIR: Path = BASE_DIR / "data" / "cache"
    UPLOAD_DIR: Path = BASE_DIR / "data" / "uploads"
    
    # Background Task Broker
    REDIS_URL: str = "redis://localhost:6379/0"

    # Chat sessions + CV artifacts (general chat): a Postgres URL
    # (Supabase in production). When unset, sessions and CV artifacts
    # live in memory only and are lost on restart — see app/store.py.
    # Never a SQLite file in production.
    DATABASE_URL: str = ""
    
    # Embedding & Reranker Local Models (Ultra-lightweight for 512MB RAM cloud instances)
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    # NOTE: declared but NO CrossEncoder model is ever loaded — the reranker
    # in app/reranker.py is lexical keyword-overlap scoring only. Kept for
    # reference until a real neural reranker is wired in (Saad's decision).
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Chunking Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Retrieval Configuration
    TOP_K_DENSE: int = 10
    TOP_K_SPARSE: int = 10
    TOP_K_RERANK: int = 3

    # Document Summary (Phase 1) Configuration
    SUMMARY_CACHE_DIR: Path = BASE_DIR / "data" / "summaries"
    # Map step: pack chunk text into groups of at most this many chars.
    SUMMARY_MAP_GROUP_CHARS: int = 6000
    # Map step: at most this many groups per summary (extra chunks are
    # evenly sampled across the document so coverage stays whole-doc).
    SUMMARY_MAX_MAP_GROUPS: int = 12

    # YouTube Summarizer (Phase 2) Configuration
    # Supadata API key for the hosted transcript fallback (v1: optional —
    # the app works without it using the free transcript library only).
    SUPADATA_API_KEY: str = ""
    # Maximum video length accepted, in minutes. Longer videos are
    # rejected before any transcript/summary work starts.
    YOUTUBE_MAX_MINUTES: int = 30
    # Monthly quota: completed YouTube summaries per calendar month.
    YOUTUBE_MONTHLY_LIMIT: int = 100
    # Optional cookies.txt (Mozilla format) for the transcript library.
    # Use a THROWAWAY Google account's cookies, never the main account's.
    YOUTUBE_COOKIES_FILE: str = ""
    # yt-dlp subtitles rung (Phase 2 extra rung): subtitles only, never
    # downloads video or audio. Set false to skip the rung entirely.
    YOUTUBE_YTDLP_ENABLED: bool = True
    # Network timeout for yt-dlp metadata + subtitle-track fetch, seconds.
    YOUTUBE_YTDLP_TIMEOUT_SECONDS: int = 60

    # Web Research Agent (Phase 3) Configuration
    # Tavily API key for the hosted search upgrade (free tier 1,000
    # searches/month). Optional — DuckDuckGo (free, no key) is tried first
    # and Tavily is only used when DuckDuckGo fails or is rate-limited.
    TAVILY_API_KEY: str = ""
    # Maximum web pages the researcher reads per research job.
    RESEARCH_MAX_PAGES: int = 5
    
    # Strict Guardrail System Prompt
    STRICT_PROMPT_TEMPLATE: str = """SYSTEM INSTRUCTION:
You are an extremely strict, factual Document Analysis Engine. You must answer questions using ONLY the verified CONTEXT provided below.

STRICT LAWS:
1. TRUTHFULNESS: Your answer must be strictly derived from the provided CONTEXT. Do not use any external pre-trained knowledge or facts.
2. ABSENCE RULE: If the answer is not directly stated in the CONTEXT, you MUST reply in English with EXACTLY: "I couldn't find the answer in the uploaded document."
3. NO HALLUCINATION: Do not synthesize assumptions or educated guesses. If context is partial, answer only what is explicitly written.
4. CITATION: Mention the relevant section or quote from the context if available.
5. TEMPORAL & ENTITY PRECISION: Pay meticulous attention to dates, years, versions, and numeric figures. If the user asks about a specific timeframe or year (e.g. 2024, 2029) or a specific version/model code, and the context only mentions an adjacent or different timeframe (e.g. 2023, 2026) or version, NEVER substitute or guess. Treat the requested timeframe or entity as absent and reply with the ABSENCE RULE.
6. EXACT NUMBERS & DURATIONS: Quote dates, durations and numbers EXACTLY as written in the context; never convert a date range into a qualitative duration (for example never write 'several years' for a dated range).

[CONTEXT START]
{context}
[CONTEXT END]

USER QUESTION: {query}
ANSWER:"""

    class Config:
        env_file = [
            str(ROOT_DIR / ".env"),
            str(BASE_DIR / ".env")
        ]
        extra = "allow"

# Global settings instance
settings = Settings()

# Ensure directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.SUMMARY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
