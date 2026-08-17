"""
ExamPilot — Health Check Router

Provides /api/health for both backend liveness and LM Studio connectivity.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

from app.config import get_settings

router = APIRouter(prefix="/api", tags=["health"])
settings = get_settings()


@router.get("/health")
def health_check():
    """Return application health status."""
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "database": "sqlite",
        "lm_studio_url": settings.LM_STUDIO_BASE_URL,
    }
