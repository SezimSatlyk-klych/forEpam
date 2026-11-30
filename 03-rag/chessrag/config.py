"""Application settings loaded from environment variables (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

_DEFAULTS = {
    "dial": {"chat": "gpt-4o", "embedding": "text-embedding-3-small-1"},
    "openai": {"chat": "gpt-4o-mini", "embedding": "text-embedding-3-small"},
}


def _bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    provider: str
    api_key: str
    dial_endpoint: str
    dial_api_version: str
    openai_base_url: str | None
    chat_model: str
    embedding_model: str
    embedding_dim: int
    embedding_send_dimensions: bool
    database_url: str
    top_k: int
    min_score: float


def get_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "dial").strip().lower()
    if provider not in _DEFAULTS:
        raise ValueError(f"LLM_PROVIDER must be 'dial' or 'openai', got {provider!r}")
    api_key = os.getenv("DIAL_API_KEY" if provider == "dial" else "OPENAI_API_KEY", "")
    return Settings(
        provider=provider,
        api_key=api_key,
        dial_endpoint=os.getenv("DIAL_ENDPOINT", "https://ai-proxy.lab.epam.com"),
        dial_api_version=os.getenv("DIAL_API_VERSION", "2024-02-01"),
        openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
        chat_model=os.getenv("CHAT_MODEL") or _DEFAULTS[provider]["chat"],
        embedding_model=os.getenv("EMBEDDING_MODEL") or _DEFAULTS[provider]["embedding"],
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "1536")),
        embedding_send_dimensions=_bool(os.getenv("EMBEDDING_SEND_DIMENSIONS")),
        database_url=os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5434/chessrag"),
        top_k=int(os.getenv("TOP_K", "5")),
        min_score=float(os.getenv("MIN_SCORE", "0.30")),
    )


def make_openai_client(settings: Settings):
    """Return an OpenAI SDK client for DIAL (Azure-compatible API) or OpenAI."""
    if not settings.api_key:
        key = "DIAL_API_KEY" if settings.provider == "dial" else "OPENAI_API_KEY"
        raise RuntimeError(f"{key} is not set. Copy .env.example to .env and fill it in.")
    if settings.provider == "dial":
        from openai import AzureOpenAI

        return AzureOpenAI(
            azure_endpoint=settings.dial_endpoint,
            api_key=settings.api_key,
            api_version=settings.dial_api_version,
        )
    from openai import OpenAI

    return OpenAI(api_key=settings.api_key, base_url=settings.openai_base_url)
