"""
FastAPI backend for Job Market AI Assistant.

Provides REST API endpoints for:
- Job search and RAG queries
- CV matching and skill gap analysis
- Market analytics
"""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .analytics import compute_market_analytics
from .config import get_settings
from .cv_parser import parse_cv
from .database import JobDatabase
from .embeddings import EmbeddingService, JobVectorIndex
from .ingestion import ingest_sample_data
from .matcher import JobMatcher
from .models import JobPosting, MarketAnalytics, MatchResult, RAGResponse, SkillGapReport
from .rag import RAGEngine


# Global state
class AppState:
    db: JobDatabase | None = None
    vector_index: JobVectorIndex | None = None
    rag_engine: RAGEngine | None = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Initialize resources on startup."""
    # Initialize database
    state.db = JobDatabase()

    # Load sample data if empty
    if state.db.count_postings() == 0:
        ingest_sample_data(state.db)

    # Build vector index
    postings = state.db.get_all_postings()
    embedding_service = EmbeddingService()
    state.vector_index = JobVectorIndex(embedding_service=embedding_service)
    state.vector_index.index_postings(postings)

    # Initialize RAG engine
    state.rag_engine = RAGEngine(db=state.db, vector_index=state.vector_index)

    yield

    # Cleanup
    if state.db:
        state.db.close()


app = FastAPI(
    title="Job Market AI Assistant API",
    description="RAG-powered job market analysis and CV matching",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class QueryRequest(BaseModel):
    """Request for RAG query."""

    question: str
    top_k: int = 5


class SearchRequest(BaseModel):
    """Request for job search."""

    query: str
    location: str | None = None
    seniority: str | None = None
    top_k: int = 10


class CVMatchRequest(BaseModel):
    """Request for CV matching with text input."""

    cv_text: str
    top_k: int = 10


class SearchResult(BaseModel):
    """Search result with job and score."""

    job: JobPosting
    score: float


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "job_count": state.db.count_postings() if state.db else 0,
    }


# Job endpoints
@app.get("/jobs", response_model=list[JobPosting])
async def list_jobs(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    location: str | None = None,
    seniority: str | None = None,
):
    """List job postings with optional filters."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    postings = state.db.search_postings(
        location=location,
        seniority=seniority,
        limit=limit + offset,
    )

    return postings[offset : offset + limit]


@app.get("/jobs/{job_id}", response_model=JobPosting)
async def get_job(job_id: str):
    """Get a specific job posting."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    posting = state.db.get_posting(job_id)
    if not posting:
        raise HTTPException(status_code=404, detail="Job not found")

    return posting


@app.post("/jobs/search", response_model=list[SearchResult])
async def search_jobs(request: SearchRequest):
    """Semantic search for jobs."""
    if not state.vector_index:
        raise HTTPException(status_code=503, detail="Vector index not initialized")

    results = state.vector_index.search(request.query, k=request.top_k * 2)

    # Apply filters
    filtered = []
    for job, score in results:
        if request.location and request.location.lower() not in job.location.lower():
            continue
        if request.seniority and job.seniority != request.seniority:
            continue
        filtered.append(SearchResult(job=job, score=score))
        if len(filtered) >= request.top_k:
            break

    return filtered


# RAG endpoints
@app.post("/query", response_model=RAGResponse)
async def query(request: QueryRequest):
    """Answer a question using RAG."""
    if not state.rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    return state.rag_engine.query(request.question, top_k=request.top_k)


# CV matching endpoints
@app.post("/cv/match", response_model=list[MatchResult])
async def match_cv(request: CVMatchRequest):
    """Match CV text to job postings."""
    if not state.db or not state.vector_index:
        raise HTTPException(status_code=503, detail="Services not initialized")

    cv_data = parse_cv(request.cv_text)

    matcher = JobMatcher(
        db=state.db,
        vector_index=state.vector_index,
        embedding_service=EmbeddingService(),
    )

    return matcher.match_cv(cv_data, top_k=request.top_k)


@app.post("/cv/upload", response_model=list[MatchResult])
async def upload_cv(
    file: UploadFile = File(...),
    top_k: int = Query(default=10, ge=1, le=50),
):
    """Upload CV file and get matching jobs."""
    if not state.db or not state.vector_index:
        raise HTTPException(status_code=503, detail="Services not initialized")

    # Read file content
    content = await file.read()

    # Parse CV
    cv_data = parse_cv(content, filename=file.filename or "")

    # Match
    matcher = JobMatcher(
        db=state.db,
        vector_index=state.vector_index,
        embedding_service=EmbeddingService(),
    )

    return matcher.match_cv(cv_data, top_k=top_k)


@app.post("/cv/gaps", response_model=SkillGapReport)
async def analyze_skill_gaps(request: CVMatchRequest):
    """Analyze skill gaps from CV."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    cv_data = parse_cv(request.cv_text)
    postings = state.db.get_all_postings()

    matcher = JobMatcher(db=state.db)
    return matcher.analyze_skill_gaps(cv_data, postings=postings)


# Analytics endpoints
@app.get("/analytics", response_model=MarketAnalytics)
async def get_analytics():
    """Get market analytics."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    postings = state.db.get_all_postings()
    return compute_market_analytics(postings=postings)


@app.get("/analytics/skills")
async def get_skill_statistics():
    """Get skill frequency statistics."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    df = state.db.get_skill_statistics()
    return df.to_dict(orient="records")


@app.get("/analytics/locations")
async def get_location_statistics():
    """Get job distribution by location."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    df = state.db.get_location_statistics()
    return df.to_dict(orient="records")


@app.get("/analytics/salaries")
async def get_salary_statistics():
    """Get salary statistics by role."""
    if not state.db:
        raise HTTPException(status_code=503, detail="Database not initialized")

    df = state.db.get_salary_statistics()
    return df.to_dict(orient="records")


def run_api():
    """Run the API server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "job_market_ai.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )


if __name__ == "__main__":
    run_api()
