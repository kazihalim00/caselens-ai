"""Application settings, read once from environment variables (.env supported)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    chroma_path: str = os.getenv("CHROMA_PATH", "./chroma_db")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "legal_docs")

    # Retrieval
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("TOP_K", "3"))

    # Guard rails
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "20"))
    max_analysis_chars: int = int(os.getenv("MAX_ANALYSIS_CHARS", "8000"))


settings = Settings()
