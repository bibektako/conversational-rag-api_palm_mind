"""Multi-turn interview booking with validation."""

import datetime as dt
from zoneinfo import ZoneInfo

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import BookingRecord
from app.infrastructure.memory import RedisMemory
from app.schemas import BookingFields, ChatResponse

EMAIL: TypeAdapter[str] = TypeAdapter(EmailStr)
DATE: TypeAdapter[dt.date] = TypeAdapter(dt.date)
TIME: TypeAdapter[dt.time] = TypeAdapter(dt.time)
ADAPTERS: dict[str, TypeAdapter[str] | TypeAdapter[dt.date] | TypeAdapter[dt.time]] = {
    "email": EMAIL,
    "date": DATE,
    "time": TIME,
}


class BookingService:
    def __init__(
        self, memory: RedisMemory, sessions: sessionmaker[Session], timezone: str
    ) -> None:
        self._memory = memory
        self._sessions = sessions
        self._timezone = timezone

    def handle(self, session_id: str, extracted: BookingFields) -> ChatResponse:
        slots = self._memory.pending_booking(session_id).model_dump(exclude_none=True)
        problems: list[str] = []
        for field, value in extracted.model_dump(exclude_none=True).items():
            if not value.strip():
                continue
            try:
                if field in ADAPTERS:
                    ADAPTERS[field].validate_python(value.strip())
                slots[field] = value.strip()
            except ValidationError:
                slots.pop(field, None)
                problems.append(f"The {field} is not valid.")

        if "date" in slots and "time" in slots and not self._is_future(slots):
            del slots["date"], slots["time"]
            problems.append("The interview must be in the future.")

        missing = [name for name in BookingFields.model_fields if name not in slots]
        if missing:
            self._memory.save_booking(session_id, BookingFields(**slots))
            prompt = f"Please provide your {', '.join(missing)}."
            return ChatResponse(reply=" ".join([*problems, prompt]))

        record = BookingRecord(
            session_id=session_id,
            name=slots["name"],
            email=slots["email"],
            date=DATE.validate_python(slots["date"]),
            time=TIME.validate_python(slots["time"]),
        )
        with self._sessions.begin() as session:
            session.add(record)
        self._memory.clear_booking(session_id)
        return ChatResponse(
            reply=(
                f"Interview booked for {record.name} ({record.email}) on "
                f"{record.date} at {record.time:%H:%M} {self._timezone}."
            ),
            booking_id=record.id,
        )

    def _is_future(self, slots: dict[str, str]) -> bool:
        zone = ZoneInfo(self._timezone)
        start = dt.datetime.combine(
            DATE.validate_python(slots["date"]),
            TIME.validate_python(slots["time"]).replace(tzinfo=None),
            tzinfo=zone,
        )
        return start > dt.datetime.now(zone)
