"""
ExamPilot — ModelBenchmark & ModelBenchmarkResult ORM Models
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class ModelBenchmark(Base):
    """Stores metadata and aggregate execution record for a multi-model benchmark run."""

    __tablename__ = "model_benchmarks"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"bmk-{uuid.uuid4().hex[:8]}",
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    question_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    model_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    selected_models: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    total_duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_inference_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sum_of_request_latencies_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    average_request_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    successful_request_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    orchestration_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    completion_reliability: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    answer_accuracy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    effective_accuracy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    truncation_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    token_budgets_used: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    timing_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        default="completed",
        nullable=False,
        index=True,
    )  # "pending" | "running" | "completed" | "failed"
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    results: Mapped[list[ModelBenchmarkResult]] = relationship(
        "ModelBenchmarkResult",
        back_populates="benchmark",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<ModelBenchmark(id={self.id!r}, name={self.name!r}, models={len(self.selected_models)})>"


class ModelBenchmarkResult(Base):
    """Stores the individual evaluated execution result of one model on one question in a benchmark."""

    __tablename__ = "model_benchmark_results"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"bmr-{uuid.uuid4().hex[:8]}",
    )
    benchmark_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("model_benchmarks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    question_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    question_type: Mapped[str] = mapped_column(String(32), default="mcq", nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    raw_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    parsed_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    correctness_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_correct: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    evaluation_status: Mapped[str] = mapped_column(
        String(32),
        default="evaluated",
        nullable=False,
    )  # "ANSWER_CORRECT" | "ANSWER_INCORRECT" | "TRUNCATED_OUTPUT" | "EMPTY_RESPONSE" | "MALFORMED_OUTPUT" | "TIMEOUT" | "PROVIDER_ERROR"
    failure_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    finish_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)  # "stop" | "length" | etc.
    evaluator_method: Mapped[str] = mapped_column(String(64), default="mcq_exact_match", nullable=False)
    rubric_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tokens_used: Mapped[int | None] = mapped_column(Integer, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    visible_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_generated: Mapped[int | None] = mapped_column(Integer, nullable=True)  # Alias for total_output_tokens
    tokens_per_second: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    benchmark: Mapped[ModelBenchmark] = relationship("ModelBenchmark", back_populates="results")

    def __repr__(self) -> str:
        return (
            f"<ModelBenchmarkResult(id={self.id!r}, model={self.model_id!r}, "
            f"score={self.correctness_score}, latency={self.latency_ms}ms, status={self.evaluation_status})>"
        )
