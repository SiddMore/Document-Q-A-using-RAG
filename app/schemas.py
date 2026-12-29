from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    pages_with_text: int
    chunks_indexed: int


class DocumentInfo(BaseModel):
    filename: str
    chunks: int


class SourceChunk(BaseModel):
    source: str
    page: int
    chunk_index: int
    cosine_distance: float
    excerpt: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=12)
    source_filter: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]