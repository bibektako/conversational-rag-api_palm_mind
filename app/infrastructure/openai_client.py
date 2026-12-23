"""OpenAI-compatible implementation of the Embedder and LLM protocols."""

from collections.abc import Sequence

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openai.types.shared_params import ResponseFormatJSONObject, ResponseFormatText

from app.core.config import Settings
from app.schemas import Message


class OpenAIProvider:
    def __init__(self, settings: Settings) -> None:
        self._client = OpenAI(
            api_key=settings.openai_api_key, base_url=settings.openai_base_url
        )
        self._chat_model = settings.chat_model
        self._embed_model = settings.embed_model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 100):
            response = self._client.embeddings.create(
                model=self._embed_model, input=list(texts[start : start + 100])
            )
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def complete(
        self, system: str, messages: Sequence[Message], *, json_mode: bool = False
    ) -> str:
        payload: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system}
        ]
        for message in messages:
            if message.role == "user":
                payload.append({"role": "user", "content": message.content})
            else:
                payload.append({"role": "assistant", "content": message.content})
        response_format: ResponseFormatJSONObject | ResponseFormatText = (
            {"type": "json_object"} if json_mode else {"type": "text"}
        )
        response = self._client.chat.completions.create(
            model=self._chat_model,
            messages=payload,
            temperature=0,
            response_format=response_format,
        )
        return response.choices[0].message.content or ""
