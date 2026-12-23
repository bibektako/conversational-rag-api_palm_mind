"""Selectable text chunking strategies."""

import re
from collections.abc import Callable

from app.schemas import ChunkingStrategy


def fixed_chunks(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Split into overlapping character windows."""
    chunks: list[str] = []
    for start in range(0, len(text), size - overlap):
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
    return chunks


def sentence_chunks(text: str, size: int = 1000) -> list[str]:
    """Pack whole sentences up to the limit, splitting only oversized ones."""
    chunks: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
        for start in range(0, len(sentence), size):
            piece = sentence[start : start + size]
            if current and len(current) + len(piece) + 1 > size:
                chunks.append(current)
                current = ""
            current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


CHUNKERS: dict[ChunkingStrategy, Callable[[str], list[str]]] = {
    ChunkingStrategy.FIXED: fixed_chunks,
    ChunkingStrategy.SENTENCE: sentence_chunks,
}
