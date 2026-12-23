"""Application settings loaded from the environment."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_base_url: str | None = None
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    qdrant_url: str = "http://localhost:6333"
    collection: str = "documents"
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite:///./app.db"
    max_upload_bytes: int = 10 * 1024 * 1024
    top_k: int = 5
    history_messages: int = 12
    session_ttl: int = 86_400
    timezone: str = "UTC"


@lru_cache
def get_settings() -> Settings:
    return Settings()
