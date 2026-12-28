"""Application settings, read from environment variables (or a local .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM provider. Any OpenAI-compatible API works; leave the key empty to run offline.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Storage
    database_path: str = "data/documents.db"

    # Ingestion
    max_upload_mb: int = 10
    max_pages: int = 500
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 4
    min_score: float = 0.12

    @property
    def offline(self) -> bool:
        return not self.openai_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
