"""Document ingestion: extraction, chunking, embedding and persistence."""

import io
import uuid

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import DocumentRecord
from app.infrastructure.protocols import Embedder, VectorStore
from app.schemas import Chunk, ChunkingStrategy, DocumentResponse
from app.services.chunking import CHUNKERS


class UnreadableDocumentError(Exception):
    """Raised when no text can be extracted from an upload."""


def extract_text(filename: str, data: bytes) -> str:
    try:
        if filename.lower().endswith(".pdf"):
            pages = PdfReader(io.BytesIO(data)).pages
            text = "\n".join(page.extract_text() or "" for page in pages)
        else:
            text = data.decode("utf-8-sig")
    except (PdfReadError, UnicodeDecodeError) as error:
        raise UnreadableDocumentError("The file could not be read.") from error
    if not text.strip():
        raise UnreadableDocumentError("No extractable text was found.")
    return text.strip()


class IngestionService:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        sessions: sessionmaker[Session],
        embed_model: str,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._sessions = sessions
        self._embed_model = embed_model

    def ingest(
        self, filename: str, data: bytes, strategy: ChunkingStrategy
    ) -> DocumentResponse:
        texts = CHUNKERS[strategy](extract_text(filename, data))
        texts = [text for text in texts if text.strip()]
        vectors = self._embedder.embed(texts)
        document_id = str(uuid.uuid4())
        chunks = [
            Chunk(document_id=document_id, filename=filename, index=i, text=text)
            for i, text in enumerate(texts)
        ]
        record = DocumentRecord(
            id=document_id,
            filename=filename,
            strategy=strategy.value,
            chunk_count=len(chunks),
            size_bytes=len(data),
            embed_model=self._embed_model,
        )
        try:
            self._store.add(chunks, vectors)
            with self._sessions.begin() as session:
                session.add(record)
        except Exception:
            # Remove partial vectors so both stores remain consistent.
            self._store.delete_document(document_id)
            raise
        return DocumentResponse(
            document_id=document_id,
            filename=filename,
            strategy=strategy,
            chunks=len(chunks),
            created_at=record.created_at,
        )
