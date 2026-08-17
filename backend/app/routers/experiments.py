"""
ExamPilot — Multi-Model Experiments Router

Provides endpoints to query candidate model availability, initiate controlled sequential
experiments, and retrieve authoritative model comparison reports.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.benchmark import ModelBenchmark, ModelBenchmarkResult
from app.models.exam import Exam
from app.models.experiment import ExperimentModelResult, MultiModelExperiment
from app.models.question import Question
from app.services.experiment_intelligence import (
    ExperimentIntelligenceService,
    get_experiment_intelligence_service,
)
from app.services.multi_model_experiment import (
    CONFIGURED_BENCHMARK_MODELS,
    ExperimentComparisonReport,
    ModelAvailabilityItem,
    MultiModelExperimentService,
    get_multi_model_experiment_service,
)

router = APIRouter(prefix="/api/experiments", tags=["Multi-Model Experiments"])


class RunExperimentRequest(BaseModel):
    """Payload for starting a multi-model benchmark experiment."""

    name: str = Field(default="Phase 5 Multi-Model Baseline", description="Experiment title")
    model_ids: list[str] | None = Field(
        default=None,
        description="Candidate model IDs (defaults to configured benchmark model suite)",
    )
    question_limit: int = Field(default=5, ge=1, le=50, description="Number of questions to benchmark")
    exam_id: str | None = Field(default=None, description="Optional exam ID to select questions from")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0, description="Sampling temperature")


class ExperimentSummaryItem(BaseModel):
    """Summary item for experiment listing."""

    id: str
    name: str
    created_at: str
    question_count: int
    model_count: int
    models_requested: list[str]
    models_available: list[str]
    status: str
    total_wall_clock_ms: float


@router.get("/models", response_model=list[ModelAvailabilityItem])
async def get_benchmark_models_availability(
    service: MultiModelExperimentService = Depends(get_multi_model_experiment_service),
) -> list[ModelAvailabilityItem]:
    """
    Retrieve current availability status for configured benchmark models in local LM Studio.
    """
    return await service.get_model_availability()


@router.get("/history")
def get_experiments_history(
    limit: int = 50,
    db: Session = Depends(get_db),
    service: ExperimentIntelligenceService = Depends(get_experiment_intelligence_service),
) -> list[dict[str, Any]]:
    """
    Retrieve completed experiments ordered newest first with winner and models summary.
    """
    return service.build_experiment_history(db=db, limit=limit)


@router.get("", response_model=list[ExperimentSummaryItem])
def list_experiments(
    limit: int = 20,
    db: Session = Depends(get_db),
) -> list[ExperimentSummaryItem]:
    """
    List past multi-model experiments ordered by creation date descending.
    """
    experiments = (
        db.query(MultiModelExperiment)
        .order_by(MultiModelExperiment.created_at.desc())
        .limit(limit)
        .all()
    )

    return [
        ExperimentSummaryItem(
            id=exp.id,
            name=exp.name,
            created_at=exp.created_at.isoformat() if exp.created_at else "",
            question_count=exp.question_count,
            model_count=exp.model_count,
            models_requested=exp.models_requested or [],
            models_available=exp.models_available or [],
            status=exp.status,
            total_wall_clock_ms=exp.total_wall_clock_ms,
        )
        for exp in experiments
    ]



@router.post("/run", response_model=ExperimentComparisonReport)
async def run_multi_model_experiment(
    payload: RunExperimentRequest,
    db: Session = Depends(get_db),
    service: MultiModelExperimentService = Depends(get_multi_model_experiment_service),
) -> ExperimentComparisonReport:
    """
    Start a controlled, sequential multi-model benchmark experiment.
    All models receive the exact same questions with concurrency = 1.
    """
    # 1. Fetch questions to evaluate
    questions: list[dict[str, Any]] = []

    if payload.exam_id:
        db_questions = (
            db.query(Question)
            .filter(Question.exam_id == payload.exam_id)
            .order_by(Question.order.asc())
            .limit(payload.question_limit)
            .all()
        )
        for q in db_questions:
            questions.append({
                "id": q.id,
                "question_type": q.question_type,
                "question_text": q.question_text,
                "options": q.options,
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
            })

    if not questions:
        # Fallback to standard diverse benchmark question pool from DB
        db_questions = (
            db.query(Question)
            .order_by(Question.order.asc())
            .limit(payload.question_limit)
            .all()
        )
        for q in db_questions:
            questions.append({
                "id": q.id,
                "question_type": q.question_type,
                "question_text": q.question_text,
                "options": q.options,
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
            })


    if not questions:
        # Standard seeded fallback questions
        questions = [
            {
                "id": "q-std-1",
                "question_type": "mcq",
                "question_text": "Which of the following is NOT a primitive data type in Java?",
                "options": ["int", "float", "String", "boolean"],
                "correct_answer": "String",
                "explanation": "String is a reference type (class), whereas int, float, and boolean are primitive types.",
            },
            {
                "id": "q-std-2",
                "question_type": "mcq",
                "question_text": "Which keyword is used in Java to prevent a class from being inherited?",
                "options": ["static", "final", "abstract", "private"],
                "correct_answer": "final",
                "explanation": "The final keyword prevents class inheritance and method overriding.",
            },
            {
                "id": "q-std-3",
                "question_type": "theory",
                "question_text": "Explain the difference between method overloading and method overriding in Java.",
                "options": None,
                "correct_answer": "Method overloading is compile-time polymorphism with same name and different parameters in the same class. Method overriding is runtime polymorphism where a subclass provides specific implementation for a superclass method with identical signature.",
                "explanation": "Overloading is compile-time in same class; overriding is runtime in inheritance hierarchy.",
            },
            {
                "id": "q-std-4",
                "question_type": "sql",
                "question_text": "Write a SQL query to select department name and the count of employees from employees table grouped by department where the count is greater than 5.",
                "options": None,
                "correct_answer": "SELECT department, COUNT(*) FROM employees GROUP BY department HAVING COUNT(*) > 5;",
                "explanation": "GROUP BY department with HAVING COUNT(*) > 5 filters aggregated groups.",
            },
            {
                "id": "q-std-5",
                "question_type": "numerical",
                "question_text": "Evaluate the arithmetic expression: 256 - (15 * 6) + 40.",
                "options": None,
                "correct_answer": "206",
                "explanation": "15 * 6 = 90. 256 - 90 = 166. 166 + 40 = 206.",
            },
        ][: payload.question_limit]

    # 2. Run sequential experiment
    report = await service.run_experiment(
        db=db,
        name=payload.name,
        question_items=questions,
        model_ids=payload.model_ids,
        concurrency=1,
        temperature=payload.temperature,
    )

    return report


@router.get("/{experiment_id}", response_model=ExperimentComparisonReport)
def get_experiment_report(
    experiment_id: str,
    db: Session = Depends(get_db),
) -> ExperimentComparisonReport:
    """
    Retrieve the complete comparison report and leaderboard rankings for an experiment.
    """
    experiment = (
        db.query(MultiModelExperiment)
        .filter(MultiModelExperiment.id == experiment_id)
        .first()
    )
    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )

    results_data = [
        {
            "id": r.id,
            "experiment_id": r.experiment_id,
            "benchmark_id": r.benchmark_id,
            "model_id": r.model_id,
            "display_name": r.display_name,
            "status": r.status,
            "answer_accuracy": r.answer_accuracy,
            "completion_reliability": r.completion_reliability,
            "effective_accuracy": r.effective_accuracy,
            "truncation_rate": r.truncation_rate,
            "average_score": r.average_score,
            "average_confidence": r.average_confidence,
            "average_request_latency_ms": r.average_request_latency_ms,
            "successful_request_latency_ms": r.successful_request_latency_ms,
            "average_reasoning_tokens": r.average_reasoning_tokens,
            "average_visible_tokens": r.average_visible_tokens,
            "average_total_output_tokens": r.average_total_output_tokens,
            "average_tokens_per_second": r.average_tokens_per_second,
            "speed_factor": r.speed_factor,
            "overall_score": r.overall_score,
            "total_inference_ms": r.total_inference_ms,
            "orchestration_overhead_ms": r.orchestration_overhead_ms,
            "best_accuracy": r.best_accuracy,
            "best_reliability": r.best_reliability,
            "best_speed": r.best_speed,
            "best_overall": r.best_overall,
            "accuracy_rank": r.accuracy_rank,
            "reliability_rank": r.reliability_rank,
            "speed_rank": r.speed_rank,
            "truncation_rank": r.truncation_rank,
            "overall_rank": r.overall_rank,
            "error": r.error,
        }
        for r in experiment.results
    ]

    return ExperimentComparisonReport(
        experiment_id=experiment.id,
        name=experiment.name,
        created_at=experiment.created_at.isoformat() if experiment.created_at else "",
        question_count=experiment.question_count,
        model_count=experiment.model_count,
        models_requested=experiment.models_requested or [],
        models_available=experiment.models_available or [],
        concurrency=experiment.concurrency,
        status=experiment.status,
        total_wall_clock_ms=experiment.total_wall_clock_ms,
        results=results_data,
    )


@router.get("/{experiment_id}/results")
def get_experiment_detailed_results(
    experiment_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """
    Retrieve per-model benchmark summaries with underlying question breakdowns.
    """
    experiment = (
        db.query(MultiModelExperiment)
        .filter(MultiModelExperiment.id == experiment_id)
        .first()
    )
    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )

    model_details = []
    for r in experiment.results:
        bm_results = []
        if r.benchmark_id:
            bm = db.query(ModelBenchmark).filter(ModelBenchmark.id == r.benchmark_id).first()
            if bm:
                for q_res in bm.results:
                    bm_results.append({
                        "question_id": q_res.question_id,
                        "question_text": q_res.question_text,
                        "question_type": q_res.question_type,
                        "parsed_answer": q_res.parsed_answer,
                        "is_correct": q_res.is_correct,
                        "correctness_score": q_res.correctness_score,
                        "evaluation_status": q_res.evaluation_status,
                        "failure_reason": q_res.failure_reason,
                        "finish_reason": q_res.finish_reason,
                        "confidence": q_res.confidence,
                        "latency_ms": q_res.latency_ms,
                        "max_tokens_used": q_res.max_tokens_used,
                        "prompt_tokens": q_res.prompt_tokens,
                        "reasoning_tokens": q_res.reasoning_tokens,
                        "visible_tokens": q_res.visible_tokens,
                        "total_output_tokens": q_res.total_output_tokens,
                        "tokens_per_second": q_res.tokens_per_second,
                        "rubric_breakdown": q_res.rubric_breakdown,
                    })

        model_details.append({
            "model_id": r.model_id,
            "display_name": r.display_name,
            "status": r.status,
            "overall_rank": r.overall_rank,
            "overall_score": r.overall_score,
            "effective_accuracy": r.effective_accuracy,
            "completion_reliability": r.completion_reliability,
            "truncation_rate": r.truncation_rate,
            "average_request_latency_ms": r.average_request_latency_ms,
            "average_tokens_per_second": r.average_tokens_per_second,
            "badges": {
                "best_overall": r.best_overall,
                "best_accuracy": r.best_accuracy,
                "best_reliability": r.best_reliability,
                "best_speed": r.best_speed,
            },
            "error": r.error,
            "questions": bm_results,
        })

    return {
        "experiment_id": experiment.id,
        "name": experiment.name,
        "created_at": experiment.created_at.isoformat() if experiment.created_at else "",
        "question_count": experiment.question_count,
        "model_count": experiment.model_count,
        "models": model_details,
    }


@router.get("/{experiment_id}/comparison")
def get_experiment_comparison(
    experiment_id: str,
    db: Session = Depends(get_db),
    service: ExperimentIntelligenceService = Depends(get_experiment_intelligence_service),
) -> dict[str, Any]:
    """
    Retrieve normalized comparison payload with top performers and badge summaries.
    """
    experiment = (
        db.query(MultiModelExperiment)
        .filter(MultiModelExperiment.id == experiment_id)
        .first()
    )
    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )

    return service.build_experiment_comparison(experiment=experiment, db=db)


@router.get("/{experiment_id}/analysis")
def get_experiment_deep_analysis(
    experiment_id: str,
    db: Session = Depends(get_db),
    service: ExperimentIntelligenceService = Depends(get_experiment_intelligence_service),
) -> dict[str, Any]:
    """
    Retrieve deterministic, transparent intelligence analysis including failure distributions,
    reasoning efficiency, score equation breakdowns, and question-by-question comparisons.
    """
    experiment = (
        db.query(MultiModelExperiment)
        .filter(MultiModelExperiment.id == experiment_id)
        .first()
    )
    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' not found.",
        )

    return service.build_experiment_analysis(experiment=experiment, db=db)

