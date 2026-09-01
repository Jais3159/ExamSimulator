"""
ExamPilot — Application Configuration

Loads settings from environment variables and .env file.
All LM Studio / AI configuration is centralised here.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve project root (backend/ directory)
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application-wide settings loaded from environment / .env."""

    # ── Application ──────────────────────────────────────────────
    APP_NAME: str = "ExamPilot"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    # ── Database ─────────────────────────────────────────────────
    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'exampilot.db'}"

    # ── CORS ─────────────────────────────────────────────────────
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # ── LM Studio (local AI) ────────────────────────────────────
    LM_STUDIO_BASE_URL: str = "http://localhost:1234/v1"
    LM_STUDIO_MODEL: str = ""
    LM_STUDIO_TIMEOUT: int = 300  # seconds (generous for coding on large models)
    LM_STUDIO_TIMEOUT_MCQ: int = 180  # seconds (same baseline; speed gains come from reduced token budget)

    # ── Question-Type Benchmark Token Budgets (Configurable) ────
    # NOTE: Reasoning models (e.g. Qwen3.5 reasoning-distilled) consume max_tokens
    # for BOTH internal thinking AND visible output. Budgets must be large enough
    # to accommodate reasoning overhead. For MCQ, /no_think is used to skip thinking.
    TOKEN_BUDGET_MCQ: int = 300
    TOKEN_BUDGET_NUMERICAL: int = 400
    TOKEN_BUDGET_SQL: int = 1024
    TOKEN_BUDGET_THEORY: int = 1024
    TOKEN_BUDGET_CODING: int = 8192
    TOKEN_BUDGET_DEFAULT: int = 1024

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )



@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
