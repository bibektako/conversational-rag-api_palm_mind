"""Request, response and internal data models."""

import datetime as dt
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    SENTENCE = "sentence"


class Intent(StrEnum):
    QUESTION = "question"
    BOOKING = "booking"
    CANCEL_BOOKING = "cancel_booking"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class BookingFields(BaseModel):
    """Raw values extracted by the LLM; validated by the booking service."""

    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class Analysis(BaseModel):
    intent: Intent = Intent.QUESTION
    standalone_query: str | None = None
    fields: BookingFields = Field(default_factory=BookingFields)


class Chunk(BaseModel):
    document_id: str
    filename: str
    index: int
    text: str


class Source(Chunk):
    score: float


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    strategy: ChunkingStrategy
    chunks: int
    created_at: dt.datetime


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str
    sources: list[Source] = Field(default_factory=list)
    booking_id: int | None = None
