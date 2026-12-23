"""Conversational RAG API."""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_rag_service
from app.schemas import ChatRequest, ChatResponse
from app.services.rag import RagService

router = APIRouter(prefix="/chat", tags=["conversation"])


@router.post("")
def chat(
    request: ChatRequest,
    service: Annotated[RagService, Depends(get_rag_service)],
) -> ChatResponse:
    return service.respond(request.session_id, request.message)
