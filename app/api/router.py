
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Any
import logging

from app.rag.retrieval import ask

router = APIRouter()
logger = logging.getLogger(__name__)


class RAGRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question")

    # Metadata filters (optional)
    title: Optional[str] = None
    onetsoc_code: Optional[str] = None
    hot_technology: Optional[str] = Field(default=None, pattern="^[YN]$")
    in_demand: Optional[str] = Field(default=None, pattern="^[YN]$")

    # Maximum number of retrieved chunks
    top_k: int = Field(default=4, ge=1, le=4)


class RAGResponse(BaseModel):
    question: str
    result: Any


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "JobScope AI API"
    }


@router.post("/api/v1/rag/ask")
def ask_question(request: RAGRequest):
    try:
        result = ask(
            question=request.question,
            top_k=request.top_k,
            title=request.title,
            onetsoc_code=request.onetsoc_code,
            hot_technology=request.hot_technology,
            in_demand=request.in_demand
        )

        return {
            "question": request.question,
            "result": result
        }

    except Exception:
        logger.exception("RAG request failed")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the RAG request."
        )
