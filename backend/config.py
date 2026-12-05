"""Configuration settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings for Healthcare RAG."""

    base_dir: Path = BASE_DIR
    kb_dir: Path = BASE_DIR / "data" / "healthcare_kb"
    cache_path: Path = BASE_DIR / "data" / "index_cache.json"
    eval_dataset_path: Path = BASE_DIR / "evals" / "eval_dataset.json"
    eval_report_path: Path = BASE_DIR / "evals" / "latest_report.json"
    frontend_dir: Path = BASE_DIR / "frontend"
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    port: int = int(os.getenv("PORT", "8000"))


settings = Settings()
