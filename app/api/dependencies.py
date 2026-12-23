"""Dependency wiring for the API layer."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.db.models import Base
from app.infrastructure.memory import RedisMemory
from app.infrastructure.openai_client import OpenAIProvider
from app.infrastructure.protocols import LLM, Embedder, VectorStore
from app.infrastructure.qdrant_store import QdrantStore
from app.services.booking import BookingService
from app.services.ingestion import IngestionService
from app.services.rag import RagService

SettingsDep = Annotated[Settings, Depends(get_settings)]


@lru_cache
def get_provider() -> OpenAIProvider:
    return OpenAIProvider(get_settings())


@lru_cache
def get_vector_store() -> QdrantStore:
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url)
    return QdrantStore(client, settings.collection, settings.embed_dim)


@lru_cache
def get_memory() -> RedisMemory:
    settings = get_settings()
    client = Redis.from_url(settings.redis_url, decode_responses=True)
    return RedisMemory(client, settings.history_messages, settings.session_ttl)


@lru_cache
def get_sessions() -> sessionmaker[Session]:
    engine = create_engine(get_settings().database_url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


EmbedderDep = Annotated[Embedder, Depends(get_provider)]
LLMDep = Annotated[LLM, Depends(get_provider)]
StoreDep = Annotated[VectorStore, Depends(get_vector_store)]
MemoryDep = Annotated[RedisMemory, Depends(get_memory)]
SessionsDep = Annotated[sessionmaker[Session], Depends(get_sessions)]


def get_ingestion_service(
    embedder: EmbedderDep,
    store: StoreDep,
    sessions: SessionsDep,
    settings: SettingsDep,
) -> IngestionService:
    return IngestionService(embedder, store, sessions, settings.embed_model)


def get_rag_service(
    llm: LLMDep,
    embedder: EmbedderDep,
    store: StoreDep,
    memory: MemoryDep,
    sessions: SessionsDep,
    settings: SettingsDep,
) -> RagService:
    booking = BookingService(memory, sessions, settings.timezone)
    return RagService(
        llm, embedder, store, memory, booking, settings.top_k, settings.timezone
    )
