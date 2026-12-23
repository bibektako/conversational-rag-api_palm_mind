"""Document Ingestion API."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.dependencies import SettingsDep, get_ingestion_service
from app.schemas import ChunkingStrategy, DocumentResponse
from app.services.ingestion import IngestionService, UnreadableDocumentError

router = APIRouter(prefix="/documents", tags=["ingestion"])


@router.post("", status_code=status.HTTP_201_CREATED)
def upload_document(
    file: Annotated[UploadFile, File()],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    settings: SettingsDep,
    strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.SENTENCE,
) -> DocumentResponse:
    filename = file.filename or ""
    if not filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(415, "Only .pdf and .txt files are accepted.")
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, "File is too large.")
    try:
        return service.ingest(filename, data, strategy)
    except UnreadableDocumentError as error:
        raise HTTPException(422, str(error)) from error
