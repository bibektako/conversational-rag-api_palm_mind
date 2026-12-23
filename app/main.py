"""Application entry point. Interactive documentation pages are disabled."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import APIError

from app.api import chat, documents

app = FastAPI(title="Document Ingestion and RAG API", docs_url=None, redoc_url=None)
app.include_router(documents.router)
app.include_router(chat.router)


@app.exception_handler(APIError)
def provider_error(_: Request, __: APIError) -> JSONResponse:
    """Report model provider failures without exposing internal details."""
    return JSONResponse(
        status_code=503,
        content={"detail": "The model provider is unavailable. Try again shortly."},
    )