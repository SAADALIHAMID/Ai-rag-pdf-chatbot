from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    score: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class UploadResponse(BaseModel):
    task_id: str
    doc_id: str
    filename: str
    cached: bool
    status: str
    total_pages: Optional[int] = 0
    total_chunks: Optional[int] = 0
    message: str

class ScraperPerson(BaseModel):
    """One person found on a scraped site (the tool's decision-maker
    extraction). The tool returns objects with these exact keys; a
    plain string is also accepted and treated as a full name."""
    fullName: str = ""
    firstName: str = ""
    middleName: str = ""
    lastName: str = ""
    title: str = ""
    source: str = ""
    imageUrl: str = ""


class ScraperSocialMedia(BaseModel):
    """Social links per platform, exactly as the tool returns them:
    a list of URLs per platform, plus allSocial (every link tagged
    with its platform). The tool collects 15 platforms."""
    facebook: List[str] = Field(default_factory=list)
    twitter: List[str] = Field(default_factory=list)
    linkedin: List[str] = Field(default_factory=list)
    instagram: List[str] = Field(default_factory=list)
    youtube: List[str] = Field(default_factory=list)
    pinterest: List[str] = Field(default_factory=list)
    whatsapp: List[str] = Field(default_factory=list)
    telegram: List[str] = Field(default_factory=list)
    tiktok: List[str] = Field(default_factory=list)
    snapchat: List[str] = Field(default_factory=list)
    reddit: List[str] = Field(default_factory=list)
    medium: List[str] = Field(default_factory=list)
    github: List[str] = Field(default_factory=list)
    tumblr: List[str] = Field(default_factory=list)
    vimeo: List[str] = Field(default_factory=list)
    allSocial: List[Dict[str, str]] = Field(default_factory=list)


class WebsiteDetails(BaseModel):
    """Structured details extracted from a scraped website — every
    field the scraper service's extractPageData returns, nothing
    dropped. Field names follow the tool's `data` object; `name` is
    the tool's `title`, `description` is its `metaDescription`."""
    url: str
    name: str = ""
    description: str = ""
    emails: List[str] = Field(default_factory=list)
    phones: List[str] = Field(default_factory=list)
    headings: List[str] = Field(default_factory=list)
    # Full fidelity (PR #20, batch Scraper section): the single-URL
    # flow only carried name/description/emails/phones. These carry
    # the rest of the tool's output through untouched.
    primaryEmail: str = ""
    primaryPhone: str = ""
    logoUrl: Optional[str] = None
    websiteInfo: str = ""
    address: str = ""
    businessHours: str = ""
    personalNumber: str = ""
    personNames: List[ScraperPerson] = Field(default_factory=list)
    socialMedia: ScraperSocialMedia = Field(default_factory=ScraperSocialMedia)
    # The tool's custom-selector fields (config.scrapeSelectors):
    # `description` is the meta tag's innerText (usually ""), and
    # `socialLinks` is the first social anchor's text. Kept verbatim
    # so the batch shows exactly what the tool returned.
    selectorDescription: str = ""
    socialLinks: str = ""
    successfulUrl: str = ""
    timingsMs: Optional[int] = None


class WebsiteScrapeRequest(BaseModel):
    url: str = Field(..., description="Public http(s) website URL to scrape")


class WebsiteScrapeResponse(BaseModel):
    task_id: str
    doc_id: str
    filename: str
    cached: bool
    status: str
    total_pages: Optional[int] = 0
    total_chunks: Optional[int] = 0
    message: str
    url: str
    details: WebsiteDetails


class ScraperSiteResult(BaseModel):
    """One row of a batch scrape — the tool's per-URL result,
    carried through whole (see WebsiteDetails), plus the DocuMind
    document it was indexed as (when the scrape succeeded)."""
    url: str
    success: bool
    status: str  # "done" | "error"
    error: Optional[str] = None
    details: Optional[WebsiteDetails] = None
    doc_id: Optional[str] = None
    indexed: bool = False
    # True when the row was served from the URL dedupe (PR #26) —
    # the site was already scraped, so no Puppeteer run happened.
    cached: bool = False
    timingsMs: Optional[int] = None
    startTime: Optional[str] = None
    endTime: Optional[str] = None


class ScraperBatchRequest(BaseModel):
    urls: List[str] = Field(..., description="Website URLs to scrape, one per line in the UI")
    workerCount: Optional[int] = Field(None, description="Concurrent workers (1-16, like the tool's UI; default 2)")


class ScraperBatchStartResponse(BaseModel):
    batch_id: str
    status: str
    total: int
    workers: int
    message: str
    # 1-based place in the waiting line when the batch was queued
    # behind a running one; None when it started right away.
    position: Optional[int] = None


class ScraperBatchDomainStat(BaseModel):
    domain: str
    count: int = 0
    success: int = 0
    failed: int = 0
    successRate: int = 0
    avgTime: int = 0


class ScraperBatchStatus(BaseModel):
    """Poll view of a batch scrape — mirrors the tool's own
    /status shape (total/completed/elapsed/avg/remaining, workers,
    success rate, emails/phones found, per-domain stats) plus the
    per-site results. A batch id IS a run id, so the same id
    reopens the saved run in History afterwards."""
    batch_id: str
    status: str  # queued | running | done | error
    total: int = 0
    completed: int = 0
    succeeded: int = 0
    failed: int = 0
    workers: int = 0
    successRate: int = 0
    elapsedSeconds: int = 0
    avgSecondsPerUrl: int = 0
    estimatedSecondsRemaining: int = 0
    emailsFound: int = 0
    phonesFound: int = 0
    domainStats: List[ScraperBatchDomainStat] = Field(default_factory=list)
    results: List[ScraperSiteResult] = Field(default_factory=list)
    error: Optional[str] = None
    startedAt: Optional[str] = None
    endedAt: Optional[str] = None
    # 1-based place in the waiting line while the batch is queued
    # behind a running one; None once it starts (or never queued).
    queuePosition: Optional[int] = None


class WebsiteScrapeRequest(BaseModel):
    url: str = Field(..., description="Public http(s) website URL to scrape")


class WebsiteScrapeResponse(BaseModel):
    task_id: str
    doc_id: str
    filename: str
    cached: bool
    status: str
    total_pages: Optional[int] = 0
    total_chunks: Optional[int] = 0
    message: str
    url: str
    details: WebsiteDetails


class ProgressUpdate(BaseModel):
    task_id: str
    doc_id: str
    filename: str
    status: str # "parsing", "chunking", "embedding", "indexing", "completed", "error"
    progress: int # 0 to 100
    message: str

class QueryRequest(BaseModel):
    query: str = Field(..., description="User query question")
    doc_id: Optional[str] = Field(None, description="Optional doc_id filter, or search across all docs")

class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[DocumentChunk]
    latency_seconds: float

class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_hash: str
    total_pages: int
    total_chunks: int
    created_at: str

class SummaryRequest(BaseModel):
    detail: str = Field("short", description="'short' (TL;DR + key points) or 'detailed' (+ numbers/dates + action items)")
    force: bool = Field(False, description="True ignores the cache and regenerates the summary")

class SummaryResponse(BaseModel):
    doc_id: str
    filename: str
    detail: str
    tldr: str
    key_points: List[str] = Field(default_factory=list)
    numbers_dates: List[str] = Field(default_factory=list)
    action_items: List[str] = Field(default_factory=list)
    chunk_count: int = 0
    chunks_used: int = 0
    model: str = ""
    generated_at: str = ""
    cached: bool = False


class ResearchRequest(BaseModel):
    query: str = Field(..., description="Topic to research on the live web (restaurant, company, product, person)")
    context: Optional[str] = Field(None, description="Optional extra context from the user")
    background: bool = Field(False, description="True: run in the background and return 202 + job_id instead of streaming SSE")


class ResearchSource(BaseModel):
    title: str
    link: str


class ResearchReport(BaseModel):
    query: str
    overview: str
    reviews_good: List[str] = Field(default_factory=list)
    reviews_bad: List[str] = Field(default_factory=list)
    menu_prices: str = "Not found"
    competitors: List[str] = Field(default_factory=list)
    ai_opportunity: str = "Not found"
    sources: List[ResearchSource] = Field(default_factory=list)
    pages_read: int = 0
    searches: int = 0


class AgentChatRequest(BaseModel):
    message: str = Field(..., description="Plain-words request for the main agent")
    doc_id: Optional[str] = Field(None, description="Active document id, when the request is about a document")


class CvMatchRequest(BaseModel):
    job_description: str = Field(..., description="Full job posting text to match the CV against")


class ChatMessageRequest(BaseModel):
    message: str = Field(..., description="Message to send in this chat session")
    doc_id: Optional[str] = Field(None, description="Active document id, when the message is about a document")


class ChatMessageResponse(BaseModel):
    id: int
    role: str
    content: str
    created_at: Optional[str] = None


class ChatSessionResponse(BaseModel):
    id: str
    title: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    message_count: int = 0


class ChatSessionDetailResponse(BaseModel):
    id: str
    title: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    message_count: int = 0
    messages: List[ChatMessageResponse] = Field(default_factory=list)


class ChatSessionCreateRequest(BaseModel):
    title: Optional[str] = Field(None, description="Optional session title (defaults to 'New chat')")


class AgentStep(BaseModel):
    node: str
    message: str


class AgentChatResponse(BaseModel):
    answer: str
    intent: str
    steps: List[AgentStep] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    verification: Dict[str, Any] = Field(default_factory=dict)
    total_time: float = 0.0
    # True when the answer came from the answer cache (PR #26) —
    # zero LLM calls. The UI shows a "Cached" chip for these.
    cached: bool = False


class AgentRunResponse(BaseModel):
    """One saved agent run (History list view — no full result)."""

    id: str
    agent: str
    title: str
    input_summary: Optional[str] = None
    status: str  # queued | processing | done | error
    stage: str = ""
    progress: int = 0
    steps: List[str] = Field(default_factory=list)
    result_summary: Optional[str] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class AgentRunDetailResponse(AgentRunResponse):
    """One saved run with its full result (reopen without re-running)."""

    result: Optional[Dict[str, Any]] = None


class JobResponse(BaseModel):
    """Poll view of a background job (research)."""

    job_id: str
    agent: str
    status: str  # queued | processing | done | error
    stage: str = ""
    progress: int = 0
    steps: List[str] = Field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
