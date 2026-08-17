"""
ExamPilot — Phase 5 Multi-Model Experiments Router API Tests
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.services.benchmark_service import BenchmarkExecutionReport, ModelBenchmarkSummary


def test_get_experiments_models_endpoint(client: TestClient):
    mock_conn = {
        "available": True,
        "active_model": "google/gemma-4-e2b",
        "models": ["google/gemma-4-e2b"],
    }

    with patch("app.services.llm_service.LMStudioProvider.check_connection", new_callable=AsyncMock, return_value=mock_conn):
        response = client.get("/api/experiments/models")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 3
        gemma = next(d for d in data if d["model_id"] == "google/gemma-4-e2b")
        assert gemma["available"] is True
        assert gemma["status"] == "AVAILABLE"


def test_post_run_experiment_and_get_report(client: TestClient):
    mock_conn = {
        "available": True,
        "active_model": "google/gemma-4-e2b",
        "models": ["google/gemma-4-e2b"],
    }

    from app.database import SessionLocal
    from app.models.benchmark import ModelBenchmark

    with SessionLocal() as db:
        existing = db.query(ModelBenchmark).filter(ModelBenchmark.id == "bmk-mock-1").first()
        if not existing:
            bmk = ModelBenchmark(id="bmk-mock-1", name="Mock Benchmark", selected_models=["google/gemma-4-e2b"])
            db.add(bmk)
            db.commit()

    mock_summary = ModelBenchmarkSummary(
        model_id="google/gemma-4-e2b",
        display_name="Gemma 4 E2B",
        total_evaluations=1,
        successful_runs=1,
        failed_runs=0,
        completion_reliability=1.0,
        truncation_rate=0.0,
        answer_accuracy=1.0,
        effective_accuracy=1.0,
        average_score=1.0,
        average_request_latency_ms=1200.0,
        sum_of_request_latencies_ms=1200.0,
        overall_score=0.88,
    )

    mock_report = BenchmarkExecutionReport(
        benchmark_id="bmk-mock-1",
        name="Test Run",
        question_count=1,
        model_count=1,
        selected_models=["google/gemma-4-e2b"],
        total_wall_clock_ms=1300.0,
        total_duration_ms=1300.0,
        sum_of_request_latencies_ms=1200.0,
        average_request_latency_ms=1200.0,
        model_summaries=[mock_summary],
        detailed_results=[{"reasoning_tokens": 100, "visible_tokens": 50, "total_output_tokens": 150}],
    )



    with patch("app.services.llm_service.LMStudioProvider.check_connection", new_callable=AsyncMock, return_value=mock_conn), \
         patch("app.services.benchmark_service.BenchmarkService.execute_benchmark", new_callable=AsyncMock, return_value=mock_report):

        response = client.post("/api/experiments/run", json={
            "name": "Live Test Experiment",
            "model_ids": ["google/gemma-4-e2b", "qwen/qwen3-4b"],
            "question_limit": 1
        })
        assert response.status_code == 200
        exp_data = response.json()
        exp_id = exp_data["experiment_id"]
        assert exp_data["status"] == "completed"
        assert len(exp_data["results"]) == 2

        # Test GET /api/experiments
        list_resp = client.get("/api/experiments")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) >= 1

        # Test GET /api/experiments/history (Phase 6)
        hist_resp = client.get("/api/experiments/history")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()) >= 1
        assert "winner" in hist_resp.json()[0]

        # Test GET /api/experiments/{id}
        get_resp = client.get(f"/api/experiments/{exp_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["experiment_id"] == exp_id

        # Test GET /api/experiments/{id}/results
        res_resp = client.get(f"/api/experiments/{exp_id}/results")
        assert res_resp.status_code == 200
        assert res_resp.json()["experiment_id"] == exp_id
        assert len(res_resp.json()["models"]) == 2

        # Test GET /api/experiments/{id}/comparison (Phase 6)
        comp_resp = client.get(f"/api/experiments/{exp_id}/comparison")
        assert comp_resp.status_code == 200
        comp_data = comp_resp.json()
        assert comp_data["experiment_id"] == exp_id
        assert "winner" in comp_data
        assert "fastest_model" in comp_data
        assert "highest_accuracy_model" in comp_data

        # Test GET /api/experiments/{id}/analysis (Phase 6)
        analysis_resp = client.get(f"/api/experiments/{exp_id}/analysis")
        assert analysis_resp.status_code == 200
        analysis_data = analysis_resp.json()
        assert analysis_data["experiment_id"] == exp_id
        assert len(analysis_data["model_analysis"]) == 2
        gemma_an = next(m for m in analysis_data["model_analysis"] if m["model_id"] == "google/gemma-4-e2b")
        assert "score_breakdown" in gemma_an
        assert "reasoning_efficiency" in gemma_an
        assert "failure_summary" in gemma_an
        assert "0.50" in gemma_an["score_breakdown"]["formula"]

