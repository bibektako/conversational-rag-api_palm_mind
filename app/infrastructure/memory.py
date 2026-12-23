"""Redis-backed chat history and pending booking state."""

from typing import cast

from redis import Redis

from app.schemas import BookingFields, Message


class RedisMemory:
    def __init__(self, client: Redis, max_messages: int, ttl: int) -> None:
        self._client = client
        self._max_messages = max_messages
        self._ttl = ttl

    def history(self, session_id: str) -> list[Message]:
        raw = cast(list[str], self._client.lrange(f"chat:{session_id}", 0, -1))
        return [Message.model_validate_json(item) for item in raw]

    def append(self, session_id: str, user: str, assistant: str) -> None:
        key = f"chat:{session_id}"
        pipe = self._client.pipeline()
        pipe.rpush(
            key,
            Message(role="user", content=user).model_dump_json(),
            Message(role="assistant", content=assistant).model_dump_json(),
        )
        pipe.ltrim(key, -self._max_messages, -1)
        pipe.expire(key, self._ttl)
        pipe.execute()

    def pending_booking(self, session_id: str) -> BookingFields:
        raw = cast(str | None, self._client.get(f"booking:{session_id}"))
        return BookingFields.model_validate_json(raw) if raw else BookingFields()

    def save_booking(self, session_id: str, fields: BookingFields) -> None:
        self._client.set(
            f"booking:{session_id}", fields.model_dump_json(), ex=self._ttl
        )

    def clear_booking(self, session_id: str) -> None:
        self._client.delete(f"booking:{session_id}")
