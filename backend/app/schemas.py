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


class YoutubeSummaryRequest(BaseModel):
    url: str = Field(..., description="YouTube video link (watch, youtu.be, Shorts, embed, live)")
    detail: str = Field("short", description="'short' (TL;DR + key points) or 'detailed' (+ numbers/dates + action items)")


class YoutubeChapter(BaseModel):
    start_seconds: float
    title: str


class YoutubeSummaryResult(BaseModel):
    video_id: str
    url: str
    title: str
    channel: str = ""
    thumbnail_url: str = ""
    duration_seconds: Optional[float] = None
    doc_id: str
    summary: SummaryResponse
    chapters: List[YoutubeChapter] = Field(default_factory=list)


class YoutubeJobResponse(BaseModel):
    job_id: str
    status: str  # pending | processing | done | error
    stage: str = ""
    progress: int = 0
    result: Optional[YoutubeSummaryResult] = None
    error: Optional[str] = None


class YoutubeUsageResponse(BaseModel):
    month: str
    used: int
    limit: int
    remaining: int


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
    """Poll view of a background job (research or YouTube)."""

    job_id: str
    agent: str
    status: str  # queued | processing | done | error
    stage: str = ""
    progress: int = 0
    steps: List[str] = Field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
