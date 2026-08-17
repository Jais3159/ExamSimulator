"""
ExamPilot — Phase 5 Multi-Model Baseline Experiment Unit Tests
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base
from app.models.experiment import ExperimentModelResult, MultiModelExperiment
from app.services.benchmark_service import BenchmarkExecutionReport, ModelBenchmarkSummary
from app.services.comparison_service import ComparisonService, compute_standard_ranks
from app.services.multi_model_experiment import (
    CONFIGURED_BENCHMARK_MODELS,
    MultiModelExperimentService,
)


@pytest.fixture
def test_db():
    """In-memory SQLite database session for experiment tests."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def comparison_service():
    return ComparisonService()


@pytest.fixture
def experiment_service():
    return MultiModelExperimentService()


# ── 1. Model Availability Detection ──────────────────────────────────────


@pytest.mark.asyncio
async def test_model_availability_detection(experiment_service: MultiModelExperimentService):
    """Verify detecting available vs not loaded models from provider status."""
    mock_conn = {
        "available": True,
        "active_model": "google/gemma-4-e2b",
        "models": ["google/gemma-4-e2b"],
    }

    with patch.object(experiment_service.provider, "check_connection", new_callable=AsyncMock, return_value=mock_conn):
        items = await experiment_service.get_model_availability()

        assert len(items) == len(CONFIGURED_BENCHMARK_MODELS)
        
        gemma = next(i for i in items if i.model_id == "google/gemma-4-e2b")
        assert gemma.available is True
        assert gemma.status == "AVAILABLE"

        qwen = next(i for i in items if i.model_id == "qwen/qwen3-4b")
        assert qwen.available is False
        assert qwen.status == "NOT_LOADED"

        gpt = next(i for i in items if i.model_id == "openai/gpt-oss-20b")
        assert gpt.available is False
        assert gpt.status == "NOT_LOADED"


# ── 2. Comparison Service Ranking & Ties ─────────────────────────────────


def test_comparison_service_rankings_and_badges(comparison_service: ComparisonService):
    """Verify ranking calculation across multiple model metrics with ties."""
    model_data = [
        {
            "model_id": "model-a",
            "display_name": "Model A",
            "status": "completed",
            "effective_accuracy": 0.80,
            "answer_accuracy": 0.80,
            "completion_reliability": 1.0,
            "truncation_rate": 0.0,
            "average_score": 0.80,
            "average_request_latency_ms": 2000.0,
            "overall_score": 0.75,
        },
        {
            "model_id": "model-b",
            "display_name": "Model B",
            "status": "completed",
            "effective_accuracy": 0.80,
            "answer_accuracy": 1.0,
            "completion_reliability": 0.80,
            "truncation_rate": 0.20,
            "average_score": 0.80,
            "average_request_latency_ms": 1000.0,
            "overall_score": 0.72,
        },
        {
            "model_id": "model-c",
            "display_name": "Model C",
            "status": "not_loaded",
            "effective_accuracy": 0.0,
            "answer_accuracy": 0.0,
            "completion_reliability": 0.0,
            "truncation_rate": 0.0,
            "average_score": 0.0,
            "average_request_latency_ms": 0.0,
            "overall_score": 0.0,
        },
    ]

    ranked = comparison_service.compare_results(model_data)

    # 3 models ranked
    assert len(ranked) == 3

    # Model A has highest overall_score (0.75) -> overall_rank = 1
    model_a = next(r for r in ranked if r["model_id"] == "model-a")
    assert model_a["overall_rank"] == 1
    assert model_a["best_overall"] is True
    assert model_a["best_reliability"] is True
    assert model_a["reliability_rank"] == 1

    # Model B has lowest latency (1000ms) -> speed_rank = 1, best_speed = True
    model_b = next(r for r in ranked if r["model_id"] == "model-b")
    assert model_b["speed_rank"] == 1
    assert model_b["best_speed"] is True

    # Both A and B share effective_accuracy 0.80 -> best_accuracy True on both
    assert model_a["best_accuracy"] is True
    assert model_b["best_accuracy"] is True


def test_compute_standard_ranks_ties():
    """Verify standard rank computation with identical score ties."""
    items = [{"score": 100}, {"score": 80}, {"score": 80}, {"score": 50}]
    ranks = compute_standard_ranks(items, key_fn=lambda x: x["score"], reverse=True)
    assert ranks == [1, 2, 2, 4]


# ── 3. Sequential Multi-Model Experiment Execution ────────────────────────


@pytest.mark.asyncio
async def test_sequential_experiment_execution_and_persistence(
    experiment_service: MultiModelExperimentService,
    test_db: Session,
):
    """
    Verify:
    1. Concurrency is strictly locked to 1.
    2. Available models run sequentially with the same questions.
    3. Unavailable models are recorded as NOT_LOADED without executing.
    4. Model failure does not crash the entire experiment.
    5. Database persistence in multi_model_experiments and experiment_model_results.
    """
    questions = [
        {
            "id": "q1",
            "question_type": "mcq",
            "question_text": "Java primitive?",
            "options": ["int", "String"],
            "correct_answer": "int",
        },
        {
            "id": "q2",
            "question_type": "numerical",
            "question_text": "2 + 2?",
            "correct_answer": "4",
        },
    ]

    # Gemma is available, Qwen is available, GPT-OSS is not loaded
    mock_conn = {
        "available": True,
        "active_model": "google/gemma-4-e2b",
        "models": ["google/gemma-4-e2b", "qwen/qwen3-4b"],
    }

    # Track questions received by benchmark service
    executed_calls: list[dict] = []

    async def mock_execute_benchmark(db, name, question_items, model_ids, concurrency=1, temperature=0.2):
        m_id = model_ids[0]
        executed_calls.append({"model_id": m_id, "questions": list(question_items), "concurrency": concurrency})

        if m_id == "qwen/qwen3-4b":
            # Simulate a provider error on Qwen to verify resilience
            raise RuntimeError("Simulated Qwen VRAM crash")

        # Gemma succeeds
        summary = ModelBenchmarkSummary(
            model_id=m_id,
            display_name="Gemma 4 E2B",
            total_evaluations=2,
            successful_runs=2,
            failed_runs=0,
            completion_reliability=1.0,
            truncation_rate=0.0,
            answer_accuracy=1.0,
            effective_accuracy=1.0,
            average_score=1.0,
            average_request_latency_ms=1500.0,
            sum_of_request_latencies_ms=3000.0,
            overall_score=0.85,
        )

        return BenchmarkExecutionReport(
            benchmark_id=f"bmk-{m_id.split('/')[-1]}",
            name=name,
            question_count=2,
            model_count=1,
            selected_models=[m_id],
            total_wall_clock_ms=3100.0,
            total_duration_ms=3100.0,
            sum_of_request_latencies_ms=3000.0,
            average_request_latency_ms=1500.0,
            model_summaries=[summary],
            detailed_results=[
                {"reasoning_tokens": 100, "visible_tokens": 50, "total_output_tokens": 150},
                {"reasoning_tokens": 80, "visible_tokens": 40, "total_output_tokens": 120},
            ],
        )

    with patch.object(experiment_service.provider, "check_connection", new_callable=AsyncMock, return_value=mock_conn), \
         patch.object(experiment_service.benchmark_service, "execute_benchmark", side_effect=mock_execute_benchmark):

        report = await experiment_service.run_experiment(
            db=test_db,
            name="Phase 5 Multi-Model Baseline",
            question_items=questions,
            model_ids=["google/gemma-4-e2b", "qwen/qwen3-4b", "openai/gpt-oss-20b"],
            concurrency=1,
        )

        assert report.status == "completed"
        assert report.model_count == 3
        assert report.concurrency == 1

        # Check that executed calls only had available models (Gemma and Qwen), NEVER gpt-oss-20b
        called_models = [c["model_id"] for c in executed_calls]
        assert called_models == ["google/gemma-4-e2b", "qwen/qwen3-4b"]
        assert "openai/gpt-oss-20b" not in called_models

        # Check identical questions supplied
        for c in executed_calls:
            assert len(c["questions"]) == 2
            assert c["questions"][0]["id"] == "q1"
            assert c["questions"][1]["id"] == "q2"
            assert c["concurrency"] == 1

        # Check results in report
        assert len(report.results) == 3

        gemma_res = next(r for r in report.results if r["model_id"] == "google/gemma-4-e2b")
        assert gemma_res["status"] == "completed"
        assert gemma_res["effective_accuracy"] == 1.0
        assert gemma_res["overall_rank"] == 1
        assert gemma_res["best_overall"] is True

        qwen_res = next(r for r in report.results if r["model_id"] == "qwen/qwen3-4b")
        assert qwen_res["status"] == "failed"
        assert "Simulated Qwen VRAM crash" in qwen_res["error"]

        gpt_res = next(r for r in report.results if r["model_id"] == "openai/gpt-oss-20b")
        assert gpt_res["status"] == "not_loaded"

        # Verify SQLite DB persistence
        db_exp = test_db.query(MultiModelExperiment).filter(MultiModelExperiment.id == report.experiment_id).first()
        assert db_exp is not None
        assert db_exp.status == "completed"
        assert len(db_exp.results) == 3

        db_emrs = test_db.query(ExperimentModelResult).filter(ExperimentModelResult.experiment_id == report.experiment_id).all()
        assert len(db_emrs) == 3
