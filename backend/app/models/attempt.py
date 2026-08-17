"""
ExamPilot — Attempt & AttemptAnswer ORM Models
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.exam import Exam
    from app.models.question import Question
    from app.models.result import Result


class Attempt(Base):
    """Represents a student's session taking a specific practice exam."""

    __tablename__ = "attempts"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"attempt-{uuid.uuid4().hex[:8]}",
    )
    exam_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("exams.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_name: Mapped[str] = mapped_column(String(128), default="Student", nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        default="in_progress",
        nullable=False,
        index=True,
    )  # "in_progress" | "submitted" | "timed_out"
    time_limit_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    time_taken_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    exam: Mapped[Exam] = relationship("Exam", back_populates="attempts")
    answers: Mapped[list[AttemptAnswer]] = relationship(
        "AttemptAnswer",
        back_populates="attempt",
        cascade="all, delete-orphan",
    )
    result: Mapped[Result | None] = relationship(
        "Result",
        back_populates="attempt",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Attempt(id={self.id!r}, exam_id={self.exam_id!r}, status={self.status!r})>"


class AttemptAnswer(Base):
    """Stores the answer submitted for a question during an exam attempt."""

    __tablename__ = "attempt_answers"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"ans-{uuid.uuid4().hex[:8]}",
    )
    attempt_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("attempts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("questions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    selected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    marks_awarded: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ai_feedback: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Relationships
    attempt: Mapped[Attempt] = relationship("Attempt", back_populates="answers")
    question: Mapped[Question] = relationship("Question", back_populates="attempt_answers")

    def __repr__(self) -> str:
        return (
            f"<AttemptAnswer(id={self.id!r}, question_id={self.question_id!r}, "
            f"is_correct={self.is_correct!r})>"
        )
