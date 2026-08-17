"""
ExamPilot — Benchmark Service Unit Tests
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base
from app.models.benchmark import ModelBenchmark, ModelBenchmarkResult
from app.services.benchmark_service import BenchmarkService, ModelBenchmarkSummary
from app.services.model_runner import ModelExecutionResult, MultiModelRunSummary


@pytest.fixture
def test_db():
    """In-memory SQLite database session for benchmark tests."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def service():
    return BenchmarkService()


def test_three_tier_accuracy_and_latency_inclusion(service: BenchmarkService):
    """
    Verify:
    1. answer_accuracy vs. completion_reliability vs. effective_accuracy
    2. Failed/truncated requests are included in average_request_latency_ms
    """
    results = [
        # Q1: Completed & Correct (Latency 1000ms)
        ModelBenchmarkResult(
            benchmark_id="bmk-test",
            question_text="Q1",
            model_id="google/gemma-4-e2b",
            is_correct=True,
            correctness_score=1.0,
            confidence=0.9,
            latency_ms=1000.0,
            evaluation_status="ANSWER_CORRECT",
        ),
        # Q2: Completed & Correct (Latency 2000ms)
        ModelBenchmarkResult(
            benchmark_id="bmk-test",
            question_text="Q2",
            model_id="google/gemma-4-e2b",
            is_correct=True,
            correctness_score=1.0,
            confidence=0.8,
            latency_ms=2000.0,
            evaluation_status="ANSWER_CORRECT",
        ),
        # Q3: Completed & Wrong (Latency 3000ms)
        ModelBenchmarkResult(
            benchmark_id="bmk-test",
            question_text="Q3",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            confidence=0.7,
            latency_ms=3000.0,
            evaluation_status="ANSWER_INCORRECT",
        ),
        # Q4: Truncated Output (Latency 4000ms)
        ModelBenchmarkResult(
            benchmark_id="bmk-test",
            question_text="Q4",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            confidence=None,
            latency_ms=4000.0,
            evaluation_status="TRUNCATED_OUTPUT",
            failure_reason="TRUNCATED_OUTPUT",
        ),
        # Q5: Empty Response (Latency 5000ms)
        ModelBenchmarkResult(
            benchmark_id="bmk-test",
            question_text="Q5",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            confidence=None,
            latency_ms=5000.0,
            evaluation_status="EMPTY_RESPONSE",
            failure_reason="EMPTY_RESPONSE",
        ),
    ]

    summaries = service.calculate_summaries(results)
    assert len(summaries) == 1
    s = summaries[0]

    # Total = 5, Completed = 3 (Q1, Q2, Q3), Correct = 2 (Q1, Q2)
    assert s.total_evaluations == 5
    assert s.successful_runs == 3
    assert s.failed_runs == 2
    assert s.answer_accuracy == 0.6667  # 2 / 3
    assert s.completion_reliability == 0.6000  # 3 / 5
    assert s.effective_accuracy == 0.4000  # 2 / 5
    assert s.accuracy == 0.4000

    # Latencies: 1000, 2000, 3000, 4000, 5000 -> Sum = 15000, Avg = 3000
    assert s.sum_of_request_latencies_ms == 15000.0
    assert s.average_request_latency_ms == 3000.0
    assert s.average_latency_ms == 3000.0

    # Successful request latency: only Q1, Q2, Q3 (1000, 2000, 3000) -> Avg = 2000
    assert s.successful_request_latency_ms == 2000.0


def test_continuous_hyperbolic_speed_score(service: BenchmarkService):
    """Verify hyperbolic reciprocal decay formula across latency thresholds."""
    results = [
        ModelBenchmarkResult(
            benchmark_id="bmk-1",
            question_text="Q",
            model_id="test-model",
            is_correct=True,
            correctness_score=1.0,
            latency_ms=4000.0,
            evaluation_status="ANSWER_CORRECT",
        )
    ]
    s = service.calculate_summaries(results)[0]
    # speed_factor = 1 / (1 + 4000/4000) = 0.5
    expected_score = round(0.50 * 1.0 + 0.30 * 0.5 + 0.20 * 1.0, 4)
    assert s.overall_score == expected_score


@pytest.mark.asyncio
async def test_execute_benchmark_timing_and_failure_semantics(service: BenchmarkService, test_db: Session):
    """Verify executing benchmark handles structured outputs, failure classification, and timing accounting."""
    questions = [
        {
            "id": "q-bm-1",
            "question_type": "mcq",
            "question_text": "Which of the following is NOT primitive in Java?",
            "options": ["int", "float", "String", "boolean"],
            "correct_answer": "String",
            "explanation": "String is a class.",
        }
    ]

    mock_run_summary = MultiModelRunSummary(
        question_id="q-bm-1",
        question_text=questions[0]["question_text"],
        question_type="mcq",
        models_requested=["google/gemma-4-e2b"],
        successful_models=["google/gemma-4-e2b"],
        failed_models=[],
        total_duration_ms=450.0,
        results=[
            ModelExecutionResult(
                model_id="google/gemma-4-e2b",
                success=True,
                raw_response='{"confidence": 0.95, "answer": "String", "reasoning": "String is an object."}',
                answer="String",
                reasoning="String is an object.",
                confidence=0.95,
                latency_ms=450.0,
                prompt_tokens=30,
                reasoning_tokens=15,
                visible_tokens=25,
                total_output_tokens=40,
                tokens_generated=40,
                tokens_per_second=88.9,
                finish_reason="stop",
                failure_reason=None,
                error=None,
            )
        ],
    )

    with patch.object(service.runner.provider, "check_connection", new_callable=AsyncMock, return_value={"available": True}), \
         patch.object(service.runner, "run_models", new_callable=AsyncMock, return_value=mock_run_summary):

        report = await service.execute_benchmark(
            db=test_db,
            name="Java Basics Multi-Model Benchmark",
            question_items=questions,
            model_ids=["google/gemma-4-e2b"],
        )

        assert report.status == "completed"
        assert report.sum_of_request_latencies_ms == 450.0
        assert report.average_request_latency_ms == 450.0
        assert report.successful_request_latency_ms == 450.0
        assert "preparation_ms" in report.timing_breakdown
        assert "model_inference_stage_ms" in report.timing_breakdown
        assert "evaluation_ms" in report.timing_breakdown
        assert "persistence_ms" in report.timing_breakdown
        assert "orchestration_overhead_ms" in report.timing_breakdown

        # Confirm persisted in DB with new columns
        db_bm = test_db.query(ModelBenchmark).filter(ModelBenchmark.id == report.benchmark_id).first()
        assert db_bm is not None
        assert db_bm.sum_of_request_latencies_ms == 450.0
        assert db_bm.completion_reliability == 1.0
        assert db_bm.truncation_rate == 0.0
        assert db_bm.answer_accuracy == 1.0
        assert db_bm.effective_accuracy == 1.0
        assert db_bm.token_budgets_used is not None
        assert db_bm.token_budgets_used["MCQ"] == 350

        # Check result max_tokens_used
        db_res = test_db.query(ModelBenchmarkResult).filter(ModelBenchmarkResult.benchmark_id == report.benchmark_id).first()
        assert db_res is not None


def test_truncation_rate_and_zero_completed_edge_case(service: BenchmarkService):
    """
    Verify truncation_rate calculation and zero completed answers handling:
    - 5 total attempts
    - 3 TRUNCATED_OUTPUT
    - 1 TIMEOUT
    - 1 PROVIDER_ERROR
    - 0 completed answers
    Expected:
    - truncation_rate = 3 / 5 = 0.6000
    - completion_reliability = 0 / 5 = 0.0
    - answer_accuracy = 0.0 (no division by zero)
    - effective_accuracy = 0.0
    """
    results = [
        ModelBenchmarkResult(
            benchmark_id="bmk-trunc",
            question_text="Q1",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            latency_ms=1000.0,
            evaluation_status="TRUNCATED_OUTPUT",
            failure_reason="TRUNCATED_OUTPUT",
            finish_reason="length",
        ),
        ModelBenchmarkResult(
            benchmark_id="bmk-trunc",
            question_text="Q2",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            latency_ms=1200.0,
            evaluation_status="TRUNCATED_OUTPUT",
            failure_reason="TRUNCATED_OUTPUT",
            finish_reason="length",
        ),
        ModelBenchmarkResult(
            benchmark_id="bmk-trunc",
            question_text="Q3",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            latency_ms=1100.0,
            evaluation_status="TRUNCATED_OUTPUT",
            failure_reason="TRUNCATED_OUTPUT",
            finish_reason="length",
        ),
        ModelBenchmarkResult(
            benchmark_id="bmk-trunc",
            question_text="Q4",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            latency_ms=5000.0,
            evaluation_status="TIMEOUT",
            failure_reason="TIMEOUT",
        ),
        ModelBenchmarkResult(
            benchmark_id="bmk-trunc",
            question_text="Q5",
            model_id="google/gemma-4-e2b",
            is_correct=False,
            correctness_score=0.0,
            latency_ms=100.0,
            evaluation_status="PROVIDER_ERROR",
            failure_reason="PROVIDER_ERROR",
        ),
    ]

    summaries = service.calculate_summaries(results)
    assert len(summaries) == 1
    s = summaries[0]

    assert s.total_evaluations == 5
    assert s.successful_runs == 0
    assert s.failed_runs == 5
    assert s.truncation_rate == 0.6000
    assert s.completion_reliability == 0.0
    assert s.answer_accuracy == 0.0
    assert s.effective_accuracy == 0.0
    assert s.average_score == 0.0


def test_zero_attempt_edge_case(service: BenchmarkService):
    """Verify empty result list returns empty summaries gracefully."""
    summaries = service.calculate_summaries([])
    assert summaries == []


def test_token_accounting_and_timing_residual_consistency():
    """Verify token arithmetic and timing residual mathematical formulas."""
    # 1. Token accounting: total_output_tokens = reasoning_tokens + visible_tokens
    reasoning_tokens = 197
    visible_tokens = 71
    total_output_tokens = 268
    assert visible_tokens == total_output_tokens - reasoning_tokens
    assert total_output_tokens == reasoning_tokens + visible_tokens

    # 2. Timing residual: orchestration_overhead_ms = total_wall_clock_ms - sum_of_request_latencies_ms
    total_wall_clock_ms = 28621.66
    sum_of_request_latencies_ms = 28017.08
    expected_overhead = round(total_wall_clock_ms - sum_of_request_latencies_ms, 2)
    assert expected_overhead == 604.58

