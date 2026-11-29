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
