"""Centralized application settings loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings for MarketPulse Phase 1 ingestion pipeline."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'data' / 'marketpulse.db').as_posix()}"
    )
    sources_config_path: Path = Field(default=PROJECT_ROOT / "config" / "sources.yaml")
    companies_config_path: Path = Field(default=PROJECT_ROOT / "config" / "companies.yaml")
    qdrant_path: Path = Field(default=PROJECT_ROOT / "data" / "qdrant")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_api_key: str | None = None
    ollama_timeout_seconds: float = 120.0
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    http_user_agent: str = "MarketPulse/0.1 (research-ingestion; contact=configure-in-env)"
    sec_user_agent: str = "MarketPulse/0.1 (research-ingestion; contact=configure-in-env)"

    request_timeout_seconds: float = 15.0
    max_retries: int = 3
    backoff_base_seconds: float = 1.5
    max_response_bytes: int = 5 * 1024 * 1024  # 5 MiB safety cap per feed
    max_redirects: int = 5
    near_dup_jaccard_threshold: float = 0.80


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
