"""
ExamPilot — Multi-Model Baseline Experiment Service

Executes controlled, sequential multi-model benchmarking experiments using
the frozen benchmark evaluation methodology, token budgets, and scoring formulas.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.experiment import ExperimentModelResult, MultiModelExperiment
from app.models.question import Question
from app.services.benchmark_service import BenchmarkService, get_benchmark_service
from app.services.comparison_service import ComparisonService, get_comparison_service
from app.services.llm_service import LMStudioProvider, get_llm_provider

logger = logging.getLogger(__name__)

# Configured benchmark model candidates for Phase 5
CONFIGURED_BENCHMARK_MODELS: list[str] = [
    "google/gemma-4-e2b",
    "qwen/qwen3-4b",
    "openai/gpt-oss-20b",
]


class ModelAvailabilityItem(BaseModel):
    """Availability status and metadata for a configured benchmark model."""

    model_id: str = Field(..., description="Unique model identifier")
    display_name: str = Field(..., description="Human-readable model name")
    available: bool = Field(..., description="Whether model is currently loaded and available in LM Studio")
    status: str = Field(..., description="'AVAILABLE' | 'NOT_LOADED'")
    description: str | None = Field(default=None, description="Model description or architecture notes")


class ExperimentComparisonReport(BaseModel):
    """Complete report of a multi-model benchmark experiment with rankings and badges."""

    experiment_id: str = Field(..., description="Unique experiment identifier")
    name: str = Field(..., description="Experiment title")
    created_at: str = Field(..., description="Execution timestamp")
    question_count: int = Field(..., description="Number of questions per model")
    model_count: int = Field(..., description="Total models included in experiment")
    models_requested: list[str] = Field(default_factory=list, description="Requested model IDs")
    models_available: list[str] = Field(default_factory=list, description="Models successfully evaluated")
    concurrency: int = Field(default=1, description="Concurrency level (fixed to 1)")
    status: str = Field(default="completed", description="Experiment run status")
    total_wall_clock_ms: float = Field(default=0.0, description="Total wall-clock duration for all models")
    results: list[dict[str, Any]] = Field(default_factory=list, description="Ranked per-model comparison records")


class MultiModelExperimentService:
    """Orchestrates controlled, sequential multi-model benchmark experiments."""

    def __init__(
        self,
        provider: LMStudioProvider | None = None,
        benchmark_service: BenchmarkService | None = None,
        comparison_service: ComparisonService | None = None,
    ) -> None:
        self.provider = provider or get_llm_provider()
        self.benchmark_service = benchmark_service or get_benchmark_service()
        self.comparison_service = comparison_service or get_comparison_service()

    async def get_model_availability(
        self,
        target_models: list[str] | None = None,
    ) -> list[ModelAvailabilityItem]:
        """
        Query LM Studio provider and determine availability for configured benchmark models.
        Does not duplicate HTTP logic; reuses LMStudioProvider.
        """
        models_to_check = target_models or CONFIGURED_BENCHMARK_MODELS
        conn_info = await self.provider.check_connection()
        loaded_models = conn_info.get("models", [])
        
        # Check active model
        active = conn_info.get("active_model")
        if active and active not in loaded_models:
            loaded_models.append(active)

        items: list[ModelAvailabilityItem] = []
        for model_id in models_to_check:
            # Check exact match or normalized match
            is_available = any(
                model_id.lower() == lm.lower() or model_id.split("/")[-1].lower() == lm.split("/")[-1].lower()
                for lm in loaded_models
            )
            clean_name = model_id.split("/")[-1].replace("-", " ").replace("_", " ").title()
            
            items.append(
                ModelAvailabilityItem(
                    model_id=model_id,
                    display_name=clean_name,
                    available=is_available,
                    status="AVAILABLE" if is_available else "NOT_LOADED",
                    description=(
                        f"Loaded in LM Studio (Active: {model_id == active})"
                        if is_available
                        else "Not currently loaded in LM Studio"
                    ),
                )
            )

        return items

    async def run_experiment(
        self,
        db: Session,
        name: str,
        question_items: list[dict[str, Any] | Question],
        model_ids: list[str] | None = None,
        concurrency: int = 1,
        temperature: float = 0.2,
    ) -> ExperimentComparisonReport:
        """
        Execute a controlled sequential experiment across candidate models.

        Execution Rules:
            1. Concurrency is strictly 1 (sequential execution).
            2. Unavailable models are marked 'NOT_LOADED' and never executed.
            3. Every evaluated model receives the EXACT SAME questions in the EXACT SAME order.
            4. If one model fails, the experiment continues with remaining models.
            5. Comparisons use strictly frozen benchmark metrics.
        """
        # Enforce safety constraint: concurrency locked to 1
        safe_concurrency = 1

        requested_models = model_ids if model_ids and len(model_ids) > 0 else CONFIGURED_BENCHMARK_MODELS
        availability_list = await self.get_model_availability(requested_models)
        avail_map = {item.model_id: item for item in availability_list}

        available_model_ids = [item.model_id for item in availability_list if item.available]

        # Initialize experiment DB record
        experiment = MultiModelExperiment(
            name=name,
            question_count=len(question_items),
            model_count=len(requested_models),
            models_requested=requested_models,
            models_available=available_model_ids,
            concurrency=safe_concurrency,
            status="running",
            total_wall_clock_ms=0.0,
        )
        db.add(experiment)
        db.commit()
        db.refresh(experiment)

        wall_clock_start = time.perf_counter()
        raw_model_results: list[dict[str, Any]] = []

        try:
            # Execute each requested model sequentially
            for m_id in requested_models:
                avail_info = avail_map.get(m_id)
                clean_name = m_id.split("/")[-1].replace("-", " ").replace("_", " ").title()

                if not avail_info or not avail_info.available:
                    # Model not available in LM Studio: record NOT_LOADED without executing
                    raw_model_results.append({
                        "experiment_id": experiment.id,
                        "benchmark_id": None,
                        "model_id": m_id,
                        "display_name": clean_name,
                        "status": "not_loaded",
                        "answer_accuracy": 0.0,
                        "completion_reliability": 0.0,
                        "effective_accuracy": 0.0,
                        "truncation_rate": 0.0,
                        "average_score": 0.0,
                        "average_confidence": None,
                        "average_request_latency_ms": 0.0,
                        "successful_request_latency_ms": None,
                        "average_reasoning_tokens": None,
                        "average_visible_tokens": None,
                        "average_total_output_tokens": None,
                        "average_tokens_per_second": None,
                        "speed_factor": 0.0,
                        "overall_score": 0.0,
                        "total_inference_ms": 0.0,
                        "orchestration_overhead_ms": 0.0,
                        "error": "Model not loaded in LM Studio",
                    })
                    continue

                # Execute benchmark on available model
                try:
                    report = await self.benchmark_service.execute_benchmark(
                        db=db,
                        name=f"{name} — {clean_name}",
                        question_items=question_items,
                        model_ids=[m_id],
                        concurrency=1,
                        temperature=temperature,
                    )

                    summary = report.model_summaries[0] if report.model_summaries else None
                    if summary:
                        # Extract token averages from detailed results
                        r_tokens = [d.get("reasoning_tokens") for d in report.detailed_results if d.get("reasoning_tokens") is not None]
                        v_tokens = [d.get("visible_tokens") for d in report.detailed_results if d.get("visible_tokens") is not None]
                        tot_tokens = [d.get("total_output_tokens") for d in report.detailed_results if d.get("total_output_tokens") is not None]

                        avg_r = round(sum(r_tokens)/len(r_tokens), 2) if r_tokens else None
                        avg_v = round(sum(v_tokens)/len(v_tokens), 2) if v_tokens else None
                        avg_tot = round(sum(tot_tokens)/len(tot_tokens), 2) if tot_tokens else None

                        raw_model_results.append({
                            "experiment_id": experiment.id,
                            "benchmark_id": report.benchmark_id,
                            "model_id": m_id,
                            "display_name": clean_name,
                            "status": "completed",
                            "answer_accuracy": summary.answer_accuracy,
                            "completion_reliability": summary.completion_reliability,
                            "effective_accuracy": summary.effective_accuracy,
                            "truncation_rate": summary.truncation_rate,
                            "average_score": summary.average_score,
                            "average_confidence": summary.average_confidence,
                            "average_request_latency_ms": summary.average_request_latency_ms,
                            "successful_request_latency_ms": summary.successful_request_latency_ms,
                            "average_reasoning_tokens": avg_r,
                            "average_visible_tokens": avg_v,
                            "average_total_output_tokens": avg_tot,
                            "average_tokens_per_second": summary.average_tokens_per_second,
                            "speed_factor": round(1.0 / (1.0 + (summary.average_request_latency_ms / 4000.0)), 4) if summary.average_request_latency_ms > 0 else 0.0,
                            "overall_score": summary.overall_score,
                            "total_inference_ms": report.sum_of_request_latencies_ms,
                            "orchestration_overhead_ms": report.orchestration_overhead_ms,
                            "error": None,
                        })
                    else:
                        raise ValueError(f"No summary generated for model {m_id}")

                except Exception as model_exc:
                    logger.error("Model execution failed for %s: %s", m_id, model_exc)
                    raw_model_results.append({
                        "experiment_id": experiment.id,
                        "benchmark_id": None,
                        "model_id": m_id,
                        "display_name": clean_name,
                        "status": "failed",
                        "answer_accuracy": 0.0,
                        "completion_reliability": 0.0,
                        "effective_accuracy": 0.0,
                        "truncation_rate": 0.0,
                        "average_score": 0.0,
                        "average_confidence": None,
                        "average_request_latency_ms": 0.0,
                        "successful_request_latency_ms": None,
                        "average_reasoning_tokens": None,
                        "average_visible_tokens": None,
                        "average_total_output_tokens": None,
                        "average_tokens_per_second": None,
                        "speed_factor": 0.0,
                        "overall_score": 0.0,
                        "total_inference_ms": 0.0,
                        "orchestration_overhead_ms": 0.0,
                        "error": str(model_exc),
                    })

            # Calculate total wall clock duration
            total_wall_clock_ms = round((time.perf_counter() - wall_clock_start) * 1000, 2)

            # Apply Comparison Engine to compute ranks and badges
            ranked_results = self.comparison_service.compare_results(raw_model_results)

            # Persist ExperimentModelResult records
            for res_dict in ranked_results:
                emr = ExperimentModelResult(
                    experiment_id=experiment.id,
                    benchmark_id=res_dict.get("benchmark_id"),
                    model_id=res_dict["model_id"],
                    display_name=res_dict["display_name"],
                    status=res_dict["status"],
                    answer_accuracy=res_dict["answer_accuracy"],
                    completion_reliability=res_dict["completion_reliability"],
                    effective_accuracy=res_dict["effective_accuracy"],
                    truncation_rate=res_dict["truncation_rate"],
                    average_score=res_dict["average_score"],
                    average_confidence=res_dict.get("average_confidence"),
                    average_request_latency_ms=res_dict["average_request_latency_ms"],
                    successful_request_latency_ms=res_dict.get("successful_request_latency_ms"),
                    average_reasoning_tokens=res_dict.get("average_reasoning_tokens"),
                    average_visible_tokens=res_dict.get("average_visible_tokens"),
                    average_total_output_tokens=res_dict.get("average_total_output_tokens"),
                    average_tokens_per_second=res_dict.get("average_tokens_per_second"),
                    speed_factor=res_dict["speed_factor"],
                    overall_score=res_dict["overall_score"],
                    total_inference_ms=res_dict["total_inference_ms"],
                    orchestration_overhead_ms=res_dict["orchestration_overhead_ms"],
                    best_accuracy=res_dict.get("best_accuracy", False),
                    best_reliability=res_dict.get("best_reliability", False),
                    best_speed=res_dict.get("best_speed", False),
                    best_overall=res_dict.get("best_overall", False),
                    accuracy_rank=res_dict.get("accuracy_rank"),
                    reliability_rank=res_dict.get("reliability_rank"),
                    speed_rank=res_dict.get("speed_rank"),
                    truncation_rank=res_dict.get("truncation_rank"),
                    overall_rank=res_dict.get("overall_rank"),
                    error=res_dict.get("error"),
                )
                db.add(emr)

            experiment.total_wall_clock_ms = total_wall_clock_ms
            experiment.status = "completed"
            db.commit()
            db.refresh(experiment)

        except Exception as exc:
            logger.error("Experiment failed fatally: %s", exc)
            experiment.status = "failed"
            db.commit()
            raise

        return ExperimentComparisonReport(
            experiment_id=experiment.id,
            name=experiment.name,
            created_at=experiment.created_at.isoformat() if experiment.created_at else "",
            question_count=experiment.question_count,
            model_count=experiment.model_count,
            models_requested=experiment.models_requested,
            models_available=experiment.models_available,
            concurrency=experiment.concurrency,
            status=experiment.status,
            total_wall_clock_ms=experiment.total_wall_clock_ms,
            results=ranked_results,
        )


_multi_model_experiment_service_instance: MultiModelExperimentService | None = None


def get_multi_model_experiment_service() -> MultiModelExperimentService:
    """Singleton getter for MultiModelExperimentService."""
    global _multi_model_experiment_service_instance
    if _multi_model_experiment_service_instance is None:
        _multi_model_experiment_service_instance = MultiModelExperimentService()
    return _multi_model_experiment_service_instance
