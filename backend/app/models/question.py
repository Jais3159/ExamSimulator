"""
ExamPilot — Question ORM Model
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

if TYPE_CHECKING:
    from app.models.attempt import AttemptAnswer
    from app.models.exam import Exam


class Question(Base):
    """Represents an individual question in an examination."""

    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"q-{uuid.uuid4().hex[:8]}",
    )
    exam_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("exams.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_type: Mapped[str] = mapped_column(
        String(32),
        default="mcq",
        nullable=False,
    )  # "mcq" | "coding" | "short_answer"
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    options: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    correct_answer: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    topic: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    difficulty: Mapped[str] = mapped_column(
        String(32),
        default="medium",
        nullable=False,
        index=True,
    )  # "easy" | "medium" | "hard"
    marks: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Relationships
    exam: Mapped[Exam] = relationship("Exam", back_populates="questions")
    attempt_answers: Mapped[list[AttemptAnswer]] = relationship(
        "AttemptAnswer",
        back_populates="question",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Question(id={self.id!r}, topic={self.topic!r}, difficulty={self.difficulty!r})>"
