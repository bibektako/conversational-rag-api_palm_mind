"""SQLAlchemy ORM models."""

import datetime as dt

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class Base(DeclarativeBase):
    pass


class DocumentRecord(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(primary_key=True)
    filename: Mapped[str]
    strategy: Mapped[str]
    chunk_count: Mapped[int]
    size_bytes: Mapped[int]
    embed_model: Mapped[str]
    created_at: Mapped[dt.datetime] = mapped_column(default=utc_now)


class BookingRecord(Base):
    __tablename__ = "bookings"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(index=True)
    name: Mapped[str]
    email: Mapped[str]
    date: Mapped[dt.date]
    time: Mapped[dt.time]
    created_at: Mapped[dt.datetime] = mapped_column(default=utc_now)
