"""
ExamPilot — MultiModelExperiment & ExperimentModelResult ORM Models
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class MultiModelExperiment(Base):
    """Stores the execution record and comparative summary of a multi-model benchmark experiment."""

    __tablename__ = "multi_model_experiments"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"exp-{uuid.uuid4().hex[:8]}",
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    question_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    model_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    models_requested: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    models_available: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    concurrency: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        default="pending",
        nullable=False,
        index=True,
    )  # "pending" | "running" | "completed" | "failed"
    total_wall_clock_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    # Relationships
    results: Mapped[list[ExperimentModelResult]] = relationship(
        "ExperimentModelResult",
        back_populates="experiment",
        cascade="all, delete-orphan",
        order_by="ExperimentModelResult.overall_rank.asc()",
    )

    def __repr__(self) -> str:
        return f"<MultiModelExperiment(id={self.id!r}, name={self.name!r}, models={self.model_count})>"


class ExperimentModelResult(Base):
    """Stores the aggregated benchmark comparison metrics of one model within an experiment."""

    __tablename__ = "experiment_model_results"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        default=lambda: f"emr-{uuid.uuid4().hex[:8]}",
    )
    experiment_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("multi_model_experiments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    benchmark_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("model_benchmarks.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    model_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        default="completed",
        nullable=False,
    )  # "completed" | "failed" | "not_loaded"
    answer_accuracy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    completion_reliability: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    effective_accuracy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    truncation_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    average_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    average_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_request_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    successful_request_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_reasoning_tokens: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_visible_tokens: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_total_output_tokens: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_tokens_per_second: Mapped[float | None] = mapped_column(Float, nullable=True)
    speed_factor: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    overall_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_inference_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    orchestration_overhead_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    # Leaderboard badges
    best_accuracy: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    best_reliability: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    best_speed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    best_overall: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Computed ranks
    accuracy_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reliability_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    speed_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    truncation_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overall_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)

    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    experiment: Mapped[MultiModelExperiment] = relationship(
        "MultiModelExperiment",
        back_populates="results",
    )

    def __repr__(self) -> str:
        return f"<ExperimentModelResult(model_id={self.model_id!r}, rank={self.overall_rank}, score={self.overall_score})>"
