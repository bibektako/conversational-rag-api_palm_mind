import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api import dependencies as deps
from app.db.models import Base
from app.infrastructure.memory import RedisMemory
from app.infrastructure.qdrant_store import QdrantStore
from app.main import app
from app.schemas import Message
from app.services.chunking import fixed_chunks, sentence_chunks


class FakeProvider:
    analysis: dict[str, object] = {"intent": "question"}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def complete(
        self, system: str, messages: Sequence[Message], *, json_mode: bool = False
    ) -> str:
        return json.dumps(self.analysis) if json_mode else "answer"


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def client(provider: FakeProvider, tmp_path: Path) -> Iterator[TestClient]:
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine, expire_on_commit=False)
    store = QdrantStore(QdrantClient(":memory:"), "documents", 3)
    memory = RedisMemory(fakeredis.FakeRedis(decode_responses=True), 12, 60)
    app.dependency_overrides = {
        deps.get_provider: lambda: provider,
        deps.get_vector_store: lambda: store,
        deps.get_memory: lambda: memory,
        deps.get_sessions: lambda: sessions,
    }
    yield TestClient(app)
    app.dependency_overrides.clear()


def say(client: TestClient, text: str) -> dict[str, object]:
    body = {"session_id": "s", "message": text}
    result: dict[str, object] = client.post("/chat", json=body).json()
    return result


@pytest.mark.parametrize("strategy", ["fixed", "sentence"])
def test_ingest_and_ask(client: TestClient, strategy: str) -> None:
    response = client.post(
        "/documents",
        data={"strategy": strategy},
        files={"file": ("a.txt", b"One fact. " * 300)},
    )
    assert response.status_code == 201
    assert response.json()["chunks"] > 1
    assert say(client, "What is the fact?")["sources"]


@pytest.mark.parametrize(("name", "code"), [("a.doc", 415), ("a.pdf", 422)])
def test_bad_files(client: TestClient, name: str, code: int) -> None:
    response = client.post("/documents", files={"file": (name, b"x")})
    assert response.status_code == code


def test_multi_turn_booking(client: TestClient, provider: FakeProvider) -> None:
    provider.analysis = {"intent": "booking", "fields": {"name": "A", "email": "bad"}}
    assert say(client, "book")["booking_id"] is None
    provider.analysis = {
        "intent": "booking",
        "fields": {"email": "a@example.com", "date": "2099-01-05", "time": "10:30"},
    }
    assert say(client, "details")["booking_id"] == 1


def test_chunkers() -> None:
    assert all(len(c) <= 1000 for c in sentence_chunks("Alpha beta. " * 500))
    assert fixed_chunks("a" * 1800) == ["a" * 1000, "a" * 1000]
