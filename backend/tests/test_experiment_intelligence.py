"""
ExamPilot — Phase 6 Experiment Intelligence & Multi-Model Analysis Unit Tests
"""

from __future__ import annotations

from datetime import datetime, timezone
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

import app.models  # Ensure all tables are registered
from app.database import Base
from app.models.benchmark import ModelBenchmark, ModelBenchmarkResult
from app.models.experiment import ExperimentModelResult, MultiModelExperiment
from app.services.experiment_intelligence import (
    ExperimentIntelligenceService,
    get_experiment_intelligence_service,
)


@pytest.fixture
def test_db():
    """In-memory SQLite database session for experiment intelligence tests."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def intelligence_service():
    return ExperimentIntelligenceService()


def test_build_experiment_history_ordering(test_db: Session, intelligence_service: ExperimentIntelligenceService):
    """Verify history returns completed experiments ordered newest first."""
    exp1 = MultiModelExperiment(
        id="exp-old",
        name="Old Experiment",
        question_count=5,
        model_count=1,
        status="completed",
        total_wall_clock_ms=10000.0,
        created_at=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
    )
    exp2 = MultiModelExperiment(
        id="exp-new",
        name="New Experiment",
        question_count=5,
        model_count=2,
        status="completed",
        total_wall_clock_ms=20000.0,
        created_at=datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc),
    )
    res2 = ExperimentModelResult(
        id="emr-top",
        experiment_id="exp-new",
        model_id="openai/gpt-oss-20b",
        display_name="GPT-OSS 20B",
        status="completed",
        effective_accuracy=1.0,
        completion_reliability=1.0,
        truncation_rate=0.0,
        overall_score=0.8255,
        overall_rank=1,
        best_overall=True,
    )
    test_db.add_all([exp1, exp2, res2])
    test_db.commit()

    history = intelligence_service.build_experiment_history(test_db)
    assert len(history) == 2
    assert history[0]["experiment_id"] == "exp-new"
    assert history[0]["winner"]["model_id"] == "openai/gpt-oss-20b"
    assert history[1]["experiment_id"] == "exp-old"


def test_build_experiment_comparison_dimensions_and_ties(test_db: Session, intelligence_service: ExperimentIntelligenceService):
    """Verify comparison dimensions (fastest, most reliable, highest accuracy, lowest truncation, winner)."""
    exp = MultiModelExperiment(
        id="exp-comp-test",
        name="Comparison Test",
        question_count=5,
        model_count=2,
        status="completed",
        total_wall_clock_ms=15000.0,
    )
    res_a = ExperimentModelResult(
        id="emr-a",
        experiment_id="exp-comp-test",
        model_id="model-a",
        display_name="Model A",
        status="completed",
        effective_accuracy=1.0,
        answer_accuracy=1.0,
        completion_reliability=1.0,
        truncation_rate=0.0,
        average_request_latency_ms=3000.0,
        speed_factor=0.5714,
        overall_score=0.8714,
        overall_rank=1,
        best_overall=True,
        best_accuracy=True,
        best_reliability=True,
    )
    res_b = ExperimentModelResult(
        id="emr-b",
        experiment_id="exp-comp-test",
        model_id="model-b",
        display_name="Model B",
        status="completed",
        effective_accuracy=0.60,
        answer_accuracy=1.0,
        completion_reliability=0.60,
        truncation_rate=0.40,
        average_request_latency_ms=1500.0,
        speed_factor=0.7273,
        overall_score=0.6382,
        overall_rank=2,
        best_speed=True,
    )
    test_db.add_all([exp, res_a, res_b])
    test_db.commit()

    comparison = intelligence_service.build_experiment_comparison(exp, test_db)
    assert comparison["winner"]["model_id"] == "model-a"
    assert comparison["highest_accuracy_model"]["model_id"] == "model-a"
    assert comparison["most_reliable_model"]["model_id"] == "model-a"
    assert comparison["fastest_model"]["model_id"] == "model-b"
    assert comparison["lowest_truncation_model"]["model_id"] == "model-a"


def test_build_experiment_deep_analysis_and_reasoning_ratio(test_db: Session, intelligence_service: ExperimentIntelligenceService):
    """
    Verify:
    1. Score breakdown matches frozen equation: 0.50 * eff_acc + 0.30 * speed_factor + 0.20 * comp_rel.
    2. Reasoning to visible ratio handles zero visible tokens safely.
    3. Failure distribution reflects real counts without fabrication.
    4. Truncation is clearly noted and distinguished from wrong answers.
    """
    bm = ModelBenchmark(
        id="bmk-gemma-test",
        name="Gemma Test BMK",
        selected_models=["google/gemma-4-e2b"],
    )
    bm_q1 = ModelBenchmarkResult(
        id="bmr-1",
        benchmark_id="bmk-gemma-test",
        question_id="q1",
        question_text="What is Java?",
        question_type="theory",
        model_id="google/gemma-4-e2b",
        parsed_answer="Java is an OOP language",
        is_correct=False,
        correctness_score=0.0,
        evaluation_status="TRUNCATED_OUTPUT",
        failure_reason="TRUNCATED_OUTPUT",
        latency_ms=5000.0,
        reasoning_tokens=250,
        visible_tokens=50,
        total_output_tokens=300,
    )
    bm_q2 = ModelBenchmarkResult(
        id="bmr-2",
        benchmark_id="bmk-gemma-test",
        question_id="q2",
        question_text="Primitive type?",
        question_type="mcq",
        model_id="google/gemma-4-e2b",
        parsed_answer="int",
        is_correct=True,
        correctness_score=1.0,
        evaluation_status="ANSWER_CORRECT",
        latency_ms=4500.0,
        reasoning_tokens=150,
        visible_tokens=50,
        total_output_tokens=200,
    )

    exp = MultiModelExperiment(
        id="exp-gemma-analysis",
        name="Gemma Analysis Test",
        question_count=2,
        model_count=1,
        status="completed",
        total_wall_clock_ms=9800.0,
    )
    res_gemma = ExperimentModelResult(
        id="emr-gemma",
        experiment_id="exp-gemma-analysis",
        benchmark_id="bmk-gemma-test",
        model_id="google/gemma-4-e2b",
        display_name="Gemma 4 E2B",
        status="completed",
        effective_accuracy=0.50,
        answer_accuracy=1.0,
        completion_reliability=0.50,
        truncation_rate=0.50,
        average_request_latency_ms=4750.0,
        speed_factor=0.4571,
        overall_score=0.4871,
        overall_rank=1,
        average_reasoning_tokens=200.0,
        average_visible_tokens=50.0,
        average_total_output_tokens=250.0,
        average_tokens_per_second=52.63,
        best_overall=True,
    )

    test_db.add_all([bm, bm_q1, bm_q2, exp, res_gemma])
    test_db.commit()

    analysis = intelligence_service.build_experiment_analysis(exp, test_db)
    assert analysis["experiment_id"] == "exp-gemma-analysis"
    assert len(analysis["model_analysis"]) == 1

    model_an = analysis["model_analysis"][0]
    assert model_an["model_id"] == "google/gemma-4-e2b"

    # Verify reasoning ratio (200 / 50 = 4.0)
    assert model_an["reasoning_efficiency"]["reasoning_to_visible_ratio"] == 4.0
    assert "High reasoning-token consumption" in model_an["reasoning_efficiency"]["observation"]

    # Verify score breakdown components
    sb = model_an["score_breakdown"]
    assert sb["accuracy_component"] == round(0.50 * 0.50, 4) == 0.25
    assert sb["reliability_component"] == round(0.20 * 0.50, 4) == 0.10
    assert sb["calculated_overall_score"] == 0.4871

    # Verify failure summary
    fs = model_an["failure_summary"]
    assert fs["total_attempts"] == 2
    assert fs["counts"]["TRUNCATED_OUTPUT"] == 1
    assert fs["counts"]["ANSWER_CORRECT"] == 1
    assert fs["counts"]["ANSWER_INCORRECT"] == 0

    # Verify question analysis side-by-side distinction
    qa = analysis["question_analysis"]
    assert len(qa) == 2
    q1 = next(q for q in qa if q["question_id"] == "q1")
    gemma_q1 = q1["model_results"]["google/gemma-4-e2b"]
    assert gemma_q1["evaluation_status"] == "TRUNCATED_OUTPUT"
    assert "Truncated" in gemma_q1["status_label"]
    assert "was generated, but output reached token budget" in gemma_q1["distinction_note"]


def test_reasoning_efficiency_zero_visible_tokens(intelligence_service: ExperimentIntelligenceService):
    """Verify zero visible tokens does not throw division by zero."""
    exp = MultiModelExperiment(
        id="exp-zero-vis",
        name="Zero Visible Test",
        question_count=1,
        model_count=1,
        status="completed",
    )
    res = ExperimentModelResult(
        id="emr-zero",
        experiment_id="exp-zero-vis",
        model_id="test-model",
        display_name="Test Model",
        status="completed",
        effective_accuracy=0.0,
        average_reasoning_tokens=100.0,
        average_visible_tokens=0.0,
        average_total_output_tokens=100.0,
    )
    # Test through intelligence service
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = TestingSession()
    session.add_all([exp, res])
    session.commit()

    analysis = intelligence_service.build_experiment_analysis(exp, session)
    m = analysis["model_analysis"][0]
    assert m["reasoning_efficiency"]["reasoning_to_visible_ratio"] == 0.0
    session.close()
