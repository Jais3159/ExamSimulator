"""
ExamPilot — Result ORM Model
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.attempt import Attempt


class Result(Base):
    """Stores the aggregated evaluation and AI summary of a completed exam attempt."""

    __tablename__ = "results"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"res-{uuid.uuid4().hex[:8]}",
    )
    attempt_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("attempts.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_marks: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    percentage: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    correct_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    incorrect_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unanswered_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    topic_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    ai_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    attempt: Mapped[Attempt] = relationship("Attempt", back_populates="result")

    def __repr__(self) -> str:
        return (
            f"<Result(id={self.id!r}, attempt_id={self.attempt_id!r}, "
            f"score={self.score}/{self.total_marks} ({self.percentage:.1f}%), passed={self.passed})>"
        )
