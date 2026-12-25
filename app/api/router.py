from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.rag.hybrid_rag import ask

router = APIRouter()


class ChatRequest(BaseModel):
    question: str
    top_k: int = Field(default=4, ge=1, le=4)
    graph_top_k: int = Field(default=5, ge=1)
    title: str | None = None
    onetsoc_code: str | None = None
    hot_technology: str | None = None
    in_demand: str | None = None


@router.post("/chat")
def chat(request: ChatRequest):
    try:
        return ask(
            question=request.question,
            top_k=request.top_k,
            graph_top_k=request.graph_top_k,
            title=request.title,
            onetsoc_code=request.onetsoc_code,
            hot_technology=request.hot_technology,
            in_demand=request.in_demand,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the question.",
        )