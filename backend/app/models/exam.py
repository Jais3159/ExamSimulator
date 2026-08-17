"""
ExamPilot — Exam ORM Model
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.attempt import Attempt
    from app.models.question import Question


class Exam(Base):
    """Represents a practice examination containing questions."""

    __tablename__ = "exams"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"exam-{uuid.uuid4().hex[:8]}",
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_minutes: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    total_marks: Mapped[int] = mapped_column(Integer, default=20, nullable=False)
    passing_percentage: Mapped[float] = mapped_column(Float, default=60.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # Relationships
    questions: Mapped[list[Question]] = relationship(
        "Question",
        back_populates="exam",
        cascade="all, delete-orphan",
        order_by="Question.order",
    )
    attempts: Mapped[list[Attempt]] = relationship(
        "Attempt",
        back_populates="exam",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Exam(id={self.id!r}, title={self.title!r}, questions={len(self.questions)})>"
