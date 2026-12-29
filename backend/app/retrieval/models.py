from pydantic import BaseModel, Field, HttpUrl
from typing import List, Literal, Optional


class RetrievalRequest(BaseModel):
    query: str = Field(..., description="The natural language query.")
    top_k: int = Field(8, gt=0, description="Maximum number of results to return.")
    min_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Minimum semantic cosine similarity threshold (0.0 to 1.0). Used by 'semantic' and as the OOD gate in 'hybrid' mode.",
    )
    bm25_min_score: Optional[float] = Field(
        None,
        ge=0.0,
        description="Optional minimum Okapi BM25 lexical score threshold (>= 0.0). Used by 'bm25' and 'hybrid' modes.",
    )
    technology: Optional[str] = Field(None, description="Optional technology filter: e.g. 'fastapi', 'react', 'spring-boot', 'all', or None for auto-detect.")
    version: Optional[str] = Field(None, description="Optional documentation version filter.")
    retrieval_mode: Literal["semantic", "bm25", "hybrid"] = Field(
        "semantic",
        description="Retrieval backend to use: 'semantic' (FAISS), 'bm25' (Okapi BM25), or 'hybrid' (Reciprocal Rank Fusion).",
    )
    rrf_k: int = Field(
        60,
        gt=0,
        le=1000,
        description="Reciprocal Rank Fusion smoothing constant k (used when retrieval_mode='hybrid').",
    )


class RetrievalResult(BaseModel):
    chunk_id: str
    text: str
    source_url: HttpUrl
    document_id: str
    section_title: Optional[str] = None
    score: float
    technology: Optional[str] = None
    doc_version: Optional[str] = None
    ecosystem_component: Optional[str] = None


class RetrievalResponse(BaseModel):
    query: str
    results: List[RetrievalResult]
    total_results: int
    detected_technology: Optional[str] = None
    retrieval_mode: str = "semantic"
