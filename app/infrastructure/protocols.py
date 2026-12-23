"""Interfaces that decouple the services from external providers."""

from collections.abc import Sequence
from typing import Protocol

from app.schemas import Chunk, Message, Source


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class LLM(Protocol):
    def complete(
        self, system: str, messages: Sequence[Message], *, json_mode: bool = False
    ) -> str: ...


class VectorStore(Protocol):
    def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None: ...

    def search(self, vector: list[float], limit: int) -> list[Source]: ...

    def delete_document(self, document_id: str) -> None: ...
