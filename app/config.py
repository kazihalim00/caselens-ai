"""Application settings, read once from environment variables (.env supported)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in os.getenv(name, "").split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    chroma_path: str = os.getenv("CHROMA_PATH", "./chroma_db")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "legal_docs")

    # Retrieval
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("TOP_K", "6"))

    # Strict answering
    # "auto": the LLM picks sentences when a key is set, otherwise keyword extraction.
    # "extractive": never call the LLM for Q&A.
    answer_mode: str = os.getenv("ANSWER_MODE", "auto")
    max_evidence_sentences: int = int(os.getenv("MAX_EVIDENCE_SENTENCES", "40"))
    max_answer_sentences: int = int(os.getenv("MAX_ANSWER_SENTENCES", "4"))
    # Drop analysis items (timeline events, red flags, parties) the document does not contain.
    strict_analysis: bool = _bool("STRICT_ANALYSIS", True)

    # Guard rails
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "20"))
    max_analysis_chars: int = int(os.getenv("MAX_ANALYSIS_CHARS", "8000"))

    # Security
    # Comma-separated tokens. When set, every API call needs "Authorization: Bearer <token>".
    access_tokens: tuple[str, ...] = field(default_factory=lambda: _list("ACCESS_TOKENS"))
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    cors_origins: tuple[str, ...] = field(default_factory=lambda: _list("CORS_ORIGINS"))


settings = Settings()
