"""Qdrant implementation of the VectorStore protocol."""

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from app.schemas import Chunk, Source


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        self._client = client
        self._collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(
                    size=dimension, distance=models.Distance.COSINE
                ),
            )

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()), vector=vector, payload=chunk.model_dump()
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), 100):
            self._client.upsert(self._collection, points=points[start : start + 100])

    def search(self, vector: list[float], limit: int) -> list[Source]:
        result = self._client.query_points(
            self._collection, query=vector, limit=limit, with_payload=True
        )
        return [
            Source.model_validate({**(point.payload or {}), "score": point.score})
            for point in result.points
        ]

    def delete_document(self, document_id: str) -> None:
        condition = models.FieldCondition(
            key="document_id", match=models.MatchValue(value=document_id)
        )
        self._client.delete(
            self._collection, points_selector=models.Filter(must=[condition])
        )
