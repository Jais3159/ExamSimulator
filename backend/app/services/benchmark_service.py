"""
ExamPilot — Multi-Model Benchmark Service

Orchestrates multi-model exam benchmarking, aggregates real measured metrics,
instruments timing stages, evaluates responses deterministically with strict
failure taxonomies, and stores structured benchmark results.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.benchmark import ModelBenchmark, ModelBenchmarkResult
from app.models.question import Question
from app.services.answer_evaluator import AnswerEvaluator, get_answer_evaluator
from app.services.model_runner import ModelRunner, get_model_runner
from app.services.prompt_templates import get_max_tokens_for_type

logger = logging.getLogger(__name__)



class ModelBenchmarkSummary(BaseModel):
    """Aggregated performance metrics for a single model across benchmark questions."""

    model_id: str = Field(..., description="Model identifier")
    display_name: str = Field(..., description="Clean display name")
    total_evaluations: int = Field(default=0, description="Total questions evaluated")
    successful_runs: int = Field(default=0, description="Completed inferences without failure")
    failed_runs: int = Field(default=0, description="Inferences that failed, timed out, or truncated")
    completion_reliability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Ratio of completed non-truncated answers to total attempts",
    )
    truncation_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Ratio of truncated attempts to total attempts",
    )
    answer_accuracy: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Accuracy calculated exclusively on completed answers (correct / completed)",
    )

    effective_accuracy: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Benchmark overall accuracy across all attempts (correct / total)",
    )
    accuracy: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Backward-compatible alias for effective_accuracy",
    )
    average_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Mean evaluation score across all questions")
    sum_of_request_latencies_ms: float = Field(
        default=0.0,
        description="Sum of all model HTTP request latencies",
    )
    average_request_latency_ms: float = Field(
        default=0.0,
        description="Mean latency across all attempted requests",
    )
    successful_request_latency_ms: float | None = Field(
        default=None,
        description="Mean latency across completed successful requests only",
    )
    average_latency_ms: float = Field(
        default=0.0,
        description="Backward-compatible alias for average_request_latency_ms",
    )
    average_tokens_per_second: float | None = Field(default=None, description="Mean generation speed (tok/s)")
    average_confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Mean self-reported confidence")
    overall_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Transparent weighted overall ranking score",
    )
    is_best_accuracy: bool = Field(default=False, description="Leaderboard badge: Best Accuracy")
    is_fastest: bool = Field(default=False, description="Leaderboard badge: Fastest Response")
    is_best_overall: bool = Field(default=False, description="Leaderboard badge: Best Overall")


class BenchmarkExecutionReport(BaseModel):
    """Complete report of a finished benchmark run."""

    benchmark_id: str = Field(..., description="Benchmark identifier")
    name: str = Field(..., description="Benchmark name")
    question_count: int = Field(..., description="Number of questions benchmarked")
    model_count: int = Field(..., description="Number of models tested")
    selected_models: list[str] = Field(default_factory=list, description="Model IDs tested")
    total_wall_clock_ms: float = Field(..., description="Total wall-clock duration in ms")
    total_duration_ms: float = Field(..., description="Alias for total_wall_clock_ms")
    sum_of_request_latencies_ms: float = Field(default=0.0, description="Sum of individual model request latencies")
    total_inference_ms: float = Field(default=0.0, description="Alias for sum_of_request_latencies_ms")
    average_request_latency_ms: float = Field(default=0.0, description="Mean request latency across all attempts")
    successful_request_latency_ms: float | None = Field(default=None, description="Mean latency of completed attempts")
    model_inference_stage_ms: float = Field(default=0.0, description="Wall-clock time spent in model inference stage")
    preparation_ms: float = Field(default=0.0, description="Time spent preparing questions and schemas")
    evaluation_ms: float = Field(default=0.0, description="Time spent running deterministic/rubric evaluation")
    persistence_ms: float = Field(default=0.0, description="Time spent persisting database records")
    orchestration_overhead_ms: float = Field(default=0.0, description="Measured non-inference overhead in ms")
    timing_breakdown: dict[str, float] = Field(
        default_factory=dict,
        description="Instrumented stage breakdown dictionary",
    )
    status: str = Field(default="completed", description="Run status")
    model_summaries: list[ModelBenchmarkSummary] = Field(
        default_factory=list,
        description="Per-model aggregate statistics",
    )
    detailed_results: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Individual question evaluation records",
    )


class BenchmarkService:
    """Orchestrates multi-model benchmarking, timing instrumentation, and metrics computation."""

    def __init__(
        self,
        runner: ModelRunner | None = None,
        evaluator: AnswerEvaluator | None = None,
    ) -> None:
        self.runner = runner or get_model_runner()
        self.evaluator = evaluator or get_answer_evaluator()

    def calculate_summaries(
        self,
        results: list[ModelBenchmarkResult],
    ) -> list[ModelBenchmarkSummary]:
        """
        Compute transparent aggregate metrics from actual measured execution results.

        Separates:
            - answer_accuracy: correct / completed
            - completion_reliability: completed / total
            - effective_accuracy: correct / total

        Latency:
            - average_request_latency_ms includes all measured request attempts.
        """
        by_model: dict[str, list[ModelBenchmarkResult]] = {}
        for r in results:
            by_model.setdefault(r.model_id, []).append(r)

        summaries: list[ModelBenchmarkSummary] = []
        for model_id, model_res_list in by_model.items():
            total = len(model_res_list)

            # Completed answers vs. failed/truncated
            completed_items = [
                r for r in model_res_list if r.evaluation_status in ["ANSWER_CORRECT", "ANSWER_INCORRECT"]
            ]
            completed_count = len(completed_items)
            failed_count = total - completed_count

            # Truncated attempts
            truncated_items = [
                r
                for r in model_res_list
                if r.evaluation_status == "TRUNCATED_OUTPUT"
                or r.failure_reason == "TRUNCATED_OUTPUT"
                or r.finish_reason == "length"
            ]
            truncation_rate = round(len(truncated_items) / total, 4) if total > 0 else 0.0

            # Correct answers
            correct_items = [
                r
                for r in model_res_list
                if r.is_correct or r.evaluation_status == "ANSWER_CORRECT"
            ]
            correct_count = len(correct_items)

            # Three-tier accuracy metrics
            answer_acc = round(correct_count / completed_count, 4) if completed_count > 0 else 0.0
            reliability = round(completed_count / total, 4) if total > 0 else 0.0
            effective_acc = round(correct_count / total, 4) if total > 0 else 0.0

            # Average Score across all evaluations
            scores = [r.correctness_score for r in model_res_list if r.correctness_score is not None]
            avg_score = round(sum(scores) / total, 4) if total > 0 and scores else 0.0

            # Latency metrics: include all requests where latency was measured
            all_latencies = [r.latency_ms for r in model_res_list if r.latency_ms is not None]
            sum_request_lat = round(sum(all_latencies), 2) if all_latencies else 0.0
            avg_request_lat = round(sum_request_lat / len(all_latencies), 2) if all_latencies else 0.0

            succ_latencies = [r.latency_ms for r in completed_items if r.latency_ms is not None]
            succ_avg_lat = round(sum(succ_latencies) / len(succ_latencies), 2) if succ_latencies else None

            # Average Tokens per Second
            tok_speeds = [
                r.tokens_per_second
                for r in model_res_list
                if r.tokens_per_second is not None and r.tokens_per_second > 0
            ]
            avg_tps = round(sum(tok_speeds) / len(tok_speeds), 2) if tok_speeds else None

            # Average Confidence (filtering out None / missing values)
            valid_confidences = [r.confidence for r in completed_items if r.confidence is not None]
            avg_conf = round(sum(valid_confidences) / len(valid_confidences), 3) if valid_confidences else None

            # Continuous hyperbolic decay speed factor
            speed_factor = round(1.0 / (1.0 + (avg_request_lat / 4000.0)), 4) if avg_request_lat > 0 else 0.0
            overall = round(0.50 * effective_acc + 0.30 * speed_factor + 0.20 * reliability, 4)

            clean_name = model_id.split("/")[-1].replace("-", " ").replace("_", " ").title()

            summaries.append(
                ModelBenchmarkSummary(
                    model_id=model_id,
                    display_name=clean_name,
                    total_evaluations=total,
                    successful_runs=completed_count,
                    failed_runs=failed_count,
                    completion_reliability=reliability,
                    truncation_rate=truncation_rate,
                    answer_accuracy=answer_acc,
                    effective_accuracy=effective_acc,
                    accuracy=effective_acc,
                    average_score=avg_score,
                    sum_of_request_latencies_ms=sum_request_lat,
                    average_request_latency_ms=avg_request_lat,
                    successful_request_latency_ms=succ_avg_lat,
                    average_latency_ms=avg_request_lat,
                    average_tokens_per_second=avg_tps,
                    average_confidence=avg_conf,
                    overall_score=overall,
                )
            )


        # Assign leaderboard badges
        if summaries:
            best_acc = max(summaries, key=lambda s: s.effective_accuracy)
            best_acc.is_best_accuracy = True

            successful_summaries = [s for s in summaries if s.successful_runs > 0 and s.average_request_latency_ms > 0]
            if successful_summaries:
                fastest = min(successful_summaries, key=lambda s: s.average_request_latency_ms)
                fastest.is_fastest = True

            best_overall = max(summaries, key=lambda s: s.overall_score)
            best_overall.is_best_overall = True

        return summaries

    async def execute_benchmark(
        self,
        db: Session,
        name: str,
        question_items: list[dict[str, Any] | Question],
        model_ids: list[str],
        description: str | None = None,
        concurrency: int = 1,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> BenchmarkExecutionReport:
        """
        Execute a full multi-model benchmark across questions with explicit stage timing instrumentation.
        """
        wall_clock_start = time.perf_counter()

        # Timing stage accumulators
        stage_prep_ms: float = 0.0
        stage_inference_ms: float = 0.0
        stage_eval_ms: float = 0.0
        stage_persistence_ms: float = 0.0

        # One-time startup health/model verification
        t_health_0 = time.perf_counter()
        await self.runner.provider.check_connection()
        stage_prep_ms += (time.perf_counter() - t_health_0) * 1000

        # Create ModelBenchmark record
        t_db_0 = time.perf_counter()
        benchmark = ModelBenchmark(
            name=name,
            description=description,
            question_count=len(question_items),
            model_count=len(model_ids),
            selected_models=model_ids,
            status="running",
        )
        db.add(benchmark)
        db.commit()
        db.refresh(benchmark)
        stage_persistence_ms += (time.perf_counter() - t_db_0) * 1000

        saved_results: list[ModelBenchmarkResult] = []

        try:
            for q_item in question_items:
                # 1. Question Preparation Stage
                t_prep_0 = time.perf_counter()
                if isinstance(q_item, dict):
                    q_id = q_item.get("id")
                    q_text = q_item.get("question_text", "")
                    q_type = q_item.get("question_type", "mcq")
                    q_options = q_item.get("options")
                    q_correct = q_item.get("correct_answer", "")
                    q_explanation = q_item.get("explanation", "")
                else:
                    q_id = q_item.id
                    q_text = q_item.question_text
                    q_type = q_item.question_type
                    q_options = q_item.options
                    q_correct = q_item.correct_answer
                    q_explanation = q_item.explanation
                stage_prep_ms += (time.perf_counter() - t_prep_0) * 1000

                # 2. Model Inference Stage
                t_infer_0 = time.perf_counter()
                run_summary = await self.runner.run_models(
                    model_ids=model_ids,
                    question_text=q_text,
                    question_id=q_id,
                    question_type=q_type,
                    options=q_options,
                    concurrency=concurrency,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                stage_inference_ms += (time.perf_counter() - t_infer_0) * 1000

                # 3. Answer Evaluation Stage
                t_eval_0 = time.perf_counter()
                evaluated_items: list[tuple[Any, Any, str, str | None]] = []
                for model_res in run_summary.results:
                    if model_res.failure_reason:
                        # Categorical failure occurred (TRUNCATED_OUTPUT, EMPTY_RESPONSE, etc.)
                        eval_res = None
                        eval_status = model_res.failure_reason
                        failure_reason = model_res.failure_reason
                    elif model_res.success and model_res.answer is not None and model_res.answer != "":
                        eval_res = self.evaluator.evaluate(
                            question_type=q_type,
                            model_answer=model_res.answer,
                            correct_answer=q_correct,
                            options=q_options,
                            explanation=q_explanation,
                            question_text=q_text,
                        )
                        eval_status = "ANSWER_CORRECT" if eval_res.is_correct else "ANSWER_INCORRECT"
                        failure_reason = None
                    else:
                        eval_res = None
                        eval_status = "EMPTY_RESPONSE"
                        failure_reason = "EMPTY_RESPONSE"

                    evaluated_items.append((model_res, eval_res, eval_status, failure_reason))
                stage_eval_ms += (time.perf_counter() - t_eval_0) * 1000

                # 4. Database Persistence Stage
                t_db_item = time.perf_counter()
                for model_res, eval_res, eval_status, fail_reason in evaluated_items:
                    bm_result = ModelBenchmarkResult(
                        benchmark_id=benchmark.id,
                        question_id=q_id,
                        question_text=q_text,
                        question_type=q_type,
                        model_id=model_res.model_id,
                        raw_response=model_res.raw_response,
                        parsed_answer=model_res.answer,
                        reasoning=model_res.reasoning,
                        confidence=model_res.confidence,
                        correctness_score=eval_res.score if eval_res else 0.0,
                        is_correct=eval_res.is_correct if eval_res else False,
                        evaluation_status=eval_status,
                        failure_reason=fail_reason,
                        finish_reason=model_res.finish_reason,
                        evaluator_method=eval_res.evaluator_method if eval_res else (fail_reason or "unknown").lower(),
                        rubric_breakdown=eval_res.rubric_breakdown if eval_res else None,
                        latency_ms=model_res.latency_ms,
                        max_tokens_used=model_res.max_tokens_used,
                        prompt_tokens=model_res.prompt_tokens,
                        reasoning_tokens=model_res.reasoning_tokens,
                        visible_tokens=model_res.visible_tokens,
                        total_output_tokens=model_res.total_output_tokens,
                        tokens_generated=model_res.tokens_generated,
                        tokens_per_second=model_res.tokens_per_second,
                        error=model_res.error,
                    )
                    db.add(bm_result)
                    saved_results.append(bm_result)
                stage_persistence_ms += (time.perf_counter() - t_db_item) * 1000

            # Compute timing & aggregate metrics
            t_db_final = time.perf_counter()
            total_wall_clock_ms = round((time.perf_counter() - wall_clock_start) * 1000, 2)
            
            all_latencies = [r.latency_ms for r in saved_results if r.latency_ms is not None]
            sum_request_latencies_ms = round(sum(all_latencies), 2) if all_latencies else 0.0
            avg_request_latency_ms = round(sum_request_latencies_ms / len(all_latencies), 2) if all_latencies else 0.0

            succ_latencies = [
                r.latency_ms
                for r in saved_results
                if r.latency_ms is not None and r.evaluation_status in ["ANSWER_CORRECT", "ANSWER_INCORRECT"]
            ]
            succ_request_latency_ms = round(sum(succ_latencies) / len(succ_latencies), 2) if succ_latencies else None

            orchestration_overhead_ms = round(max(0.0, total_wall_clock_ms - sum_request_latencies_ms), 2)

            summaries = self.calculate_summaries(saved_results)
            primary_sum = summaries[0] if summaries else None

            token_budgets_used = {
                "MCQ": get_max_tokens_for_type("MCQ"),
                "NUMERICAL": get_max_tokens_for_type("NUMERICAL"),
                "SQL": get_max_tokens_for_type("SQL"),
                "THEORY": get_max_tokens_for_type("THEORY"),
                "CODING": get_max_tokens_for_type("CODING"),
            }

            timing_breakdown = {
                "preparation_ms": round(stage_prep_ms, 2),
                "model_inference_stage_ms": round(stage_inference_ms, 2),
                "evaluation_ms": round(stage_eval_ms, 2),
                "persistence_ms": round(stage_persistence_ms, 2),
                "sum_of_request_latencies_ms": sum_request_latencies_ms,
                "orchestration_overhead_ms": orchestration_overhead_ms,
            }

            benchmark.total_duration_ms = total_wall_clock_ms
            benchmark.total_inference_ms = sum_request_latencies_ms
            benchmark.sum_of_request_latencies_ms = sum_request_latencies_ms
            benchmark.average_request_latency_ms = avg_request_latency_ms
            benchmark.successful_request_latency_ms = succ_request_latency_ms
            benchmark.orchestration_overhead_ms = orchestration_overhead_ms
            benchmark.completion_reliability = primary_sum.completion_reliability if primary_sum else 0.0
            benchmark.truncation_rate = primary_sum.truncation_rate if primary_sum else 0.0
            benchmark.answer_accuracy = primary_sum.answer_accuracy if primary_sum else 0.0
            benchmark.effective_accuracy = primary_sum.effective_accuracy if primary_sum else 0.0
            benchmark.token_budgets_used = token_budgets_used
            benchmark.timing_breakdown = timing_breakdown
            benchmark.status = "completed"
            db.commit()
            db.refresh(benchmark)
            stage_persistence_ms += (time.perf_counter() - t_db_final) * 1000

        except Exception as exc:
            logger.error("Benchmark execution failed: %s", exc)
            benchmark.status = "failed"
            db.commit()
            raise

        detailed = [
            {
                "id": r.id,
                "question_id": r.question_id,
                "question_text": r.question_text,
                "question_type": r.question_type,
                "model_id": r.model_id,
                "parsed_answer": r.parsed_answer,
                "reasoning": r.reasoning,
                "confidence": r.confidence,
                "is_correct": r.is_correct,
                "correctness_score": r.correctness_score,
                "evaluation_status": r.evaluation_status,
                "failure_reason": r.failure_reason,
                "finish_reason": r.finish_reason,
                "evaluator_method": r.evaluator_method,
                "rubric_breakdown": r.rubric_breakdown,
                "latency_ms": r.latency_ms,
                "max_tokens_used": r.max_tokens_used,
                "prompt_tokens": r.prompt_tokens,
                "reasoning_tokens": r.reasoning_tokens,
                "visible_tokens": r.visible_tokens,
                "total_output_tokens": r.total_output_tokens,
                "tokens_generated": r.tokens_generated,
                "tokens_per_second": r.tokens_per_second,
                "error": r.error,
            }
            for r in saved_results
        ]


        return BenchmarkExecutionReport(
            benchmark_id=benchmark.id,
            name=benchmark.name,
            question_count=benchmark.question_count,
            model_count=benchmark.model_count,
            selected_models=benchmark.selected_models,
            total_wall_clock_ms=benchmark.total_duration_ms,
            total_duration_ms=benchmark.total_duration_ms,
            sum_of_request_latencies_ms=sum_request_latencies_ms,
            total_inference_ms=sum_request_latencies_ms,
            average_request_latency_ms=avg_request_latency_ms,
            successful_request_latency_ms=succ_request_latency_ms,
            model_inference_stage_ms=round(stage_inference_ms, 2),
            preparation_ms=round(stage_prep_ms, 2),
            evaluation_ms=round(stage_eval_ms, 2),
            persistence_ms=round(stage_persistence_ms, 2),
            orchestration_overhead_ms=orchestration_overhead_ms,
            timing_breakdown=timing_breakdown,
            status=benchmark.status,
            model_summaries=summaries,
            detailed_results=detailed,
        )


_benchmark_service_instance: BenchmarkService | None = None


def get_benchmark_service() -> BenchmarkService:
    """Singleton getter for BenchmarkService."""
    global _benchmark_service_instance
    if _benchmark_service_instance is None:
        _benchmark_service_instance = BenchmarkService()
    return _benchmark_service_instance
