"""
ExamPilot — Experiment Intelligence & Multi-Model Analysis Service

Provides transparent, deterministic analytics, reasoning efficiency metrics,
question-by-question comparative breakdowns, and failure taxonomy distributions
from persisted benchmark and experiment records.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session

from app.models.benchmark import ModelBenchmark, ModelBenchmarkResult
from app.models.experiment import ExperimentModelResult, MultiModelExperiment

logger = logging.getLogger(__name__)


class ExperimentIntelligenceService:
    """Computes deterministic analytical breakdowns from persisted experiment data."""

    def build_experiment_history(self, db: Session, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve completed experiments ordered newest first."""
        experiments = (
            db.query(MultiModelExperiment)
            .order_by(MultiModelExperiment.created_at.desc())
            .limit(limit)
            .all()
        )

        history_items = []
        for exp in experiments:
            models_summary = []
            winner_summary = None

            for r in exp.results:
                m_info = {
                    "model_id": r.model_id,
                    "display_name": r.display_name,
                    "status": r.status,
                    "overall_score": r.overall_score,
                    "effective_accuracy": r.effective_accuracy,
                    "completion_reliability": r.completion_reliability,
                    "truncation_rate": r.truncation_rate,
                    "average_request_latency_ms": r.average_request_latency_ms,
                    "overall_rank": r.overall_rank,
                    "best_overall": r.best_overall,
                }
                models_summary.append(m_info)
                if r.best_overall and r.status == "completed":
                    winner_summary = m_info

            # If no single winner with best_overall flag, pick rank 1 completed
            if not winner_summary and models_summary:
                completed = [m for m in models_summary if m["status"] == "completed"]
                if completed:
                    winner_summary = sorted(completed, key=lambda x: x.get("overall_rank", 999))[0]

            history_items.append({
                "experiment_id": exp.id,
                "name": exp.name,
                "created_at": exp.created_at.isoformat() if exp.created_at else "",
                "question_count": exp.question_count,
                "model_count": exp.model_count,
                "models_requested": exp.models_requested or [],
                "models_available": exp.models_available or [],
                "status": exp.status,
                "total_wall_clock_ms": exp.total_wall_clock_ms,
                "models": models_summary,
                "winner": winner_summary,
            })

        return history_items

    def build_experiment_comparison(self, experiment: MultiModelExperiment, db: Session) -> dict[str, Any]:
        """Build normalized comparison payload with top performers per dimension."""
        results_data = []
        for r in experiment.results:
            results_data.append({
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
            })

        completed_results = [r for r in results_data if r["status"] == "completed"]

        # Top performers
        winner = [r for r in completed_results if r.get("best_overall")]
        if not winner and completed_results:
            winner = [sorted(completed_results, key=lambda x: x.get("overall_rank", 999))[0]]

        highest_acc = [r for r in completed_results if r.get("best_accuracy")]
        if not highest_acc and completed_results:
            max_acc = max(r["effective_accuracy"] for r in completed_results)
            highest_acc = [r for r in completed_results if r["effective_accuracy"] == max_acc]

        most_reliable = [r for r in completed_results if r.get("best_reliability")]
        if not most_reliable and completed_results:
            max_rel = max(r["completion_reliability"] for r in completed_results)
            most_reliable = [r for r in completed_results if r["completion_reliability"] == max_rel]

        fastest = [r for r in completed_results if r.get("best_speed")]
        if not fastest and completed_results:
            valid_spd = [r for r in completed_results if r["average_request_latency_ms"] > 0]
            if valid_spd:
                min_lat = min(r["average_request_latency_ms"] for r in valid_spd)
                fastest = [r for r in valid_spd if r["average_request_latency_ms"] == min_lat]

        lowest_trunc = []
        if completed_results:
            min_trunc = min(r["truncation_rate"] for r in completed_results)
            lowest_trunc = [r for r in completed_results if r["truncation_rate"] == min_trunc]

        return {
            "experiment_id": experiment.id,
            "name": experiment.name,
            "created_at": experiment.created_at.isoformat() if experiment.created_at else "",
            "question_count": experiment.question_count,
            "model_count": experiment.model_count,
            "models_requested": experiment.models_requested or [],
            "models_available": experiment.models_available or [],
            "concurrency": experiment.concurrency,
            "status": experiment.status,
            "total_wall_clock_ms": experiment.total_wall_clock_ms,
            "winner": winner[0] if len(winner) == 1 else winner,
            "highest_accuracy_model": highest_acc[0] if len(highest_acc) == 1 else highest_acc,
            "most_reliable_model": most_reliable[0] if len(most_reliable) == 1 else most_reliable,
            "fastest_model": fastest[0] if len(fastest) == 1 else fastest,
            "lowest_truncation_model": lowest_trunc[0] if len(lowest_trunc) == 1 else lowest_trunc,
            "results": results_data,
        }

    def build_experiment_analysis(self, experiment: MultiModelExperiment, db: Session) -> dict[str, Any]:
        """
        Build deep, deterministic analysis containing failure distributions,
        reasoning-to-visible token ratios, score equation breakdowns, and
        side-by-side question comparisons.
        """
        # 1. Fetch underlying benchmark results for each model
        benchmark_map: dict[str, ModelBenchmark] = {}
        for r in experiment.results:
            if r.benchmark_id:
                bm = db.query(ModelBenchmark).filter(ModelBenchmark.id == r.benchmark_id).first()
                if bm:
                    benchmark_map[r.model_id] = bm

        # 2. Build model-level analysis
        model_analysis_list = []
        for r in experiment.results:
            bm = benchmark_map.get(r.model_id)
            bm_results = bm.results if bm else []

            # 2a. Failure summary & distribution
            total_attempts = len(bm_results) if bm_results else (experiment.question_count if r.status == "completed" else 0)
            status_counts: dict[str, int] = {
                "ANSWER_CORRECT": 0,
                "ANSWER_INCORRECT": 0,
                "TRUNCATED_OUTPUT": 0,
                "EMPTY_RESPONSE": 0,
                "MALFORMED_OUTPUT": 0,
                "TIMEOUT": 0,
                "PROVIDER_ERROR": 0,
            }
            status_questions: dict[str, list[str]] = {k: [] for k in status_counts}

            for q_res in bm_results:
                cat = q_res.evaluation_status or "ANSWER_INCORRECT"
                if cat not in status_counts:
                    status_counts[cat] = 0
                    status_questions[cat] = []
                status_counts[cat] += 1
                status_questions[cat].append(q_res.question_id)

            failure_distribution = []
            for cat, count in status_counts.items():
                if count > 0:
                    pct = round((count / total_attempts) * 100, 1) if total_attempts > 0 else 0.0
                    failure_distribution.append({
                        "category": cat,
                        "count": count,
                        "percentage": pct,
                        "question_ids": status_questions.get(cat, []),
                    })

            # 2b. Reasoning efficiency
            avg_reasoning = r.average_reasoning_tokens or 0.0
            avg_visible = r.average_visible_tokens or 0.0
            avg_total = r.average_total_output_tokens or 0.0
            tok_sec = r.average_tokens_per_second or 0.0

            if avg_visible > 0:
                reasoning_to_visible_ratio = round(avg_reasoning / avg_visible, 2)
            else:
                reasoning_to_visible_ratio = 0.0

            if reasoning_to_visible_ratio >= 3.0:
                reasoning_obs = "High reasoning-token consumption relative to visible output (reasoning consumes substantial token budget)."
            elif reasoning_to_visible_ratio >= 1.0:
                reasoning_obs = "Moderate reasoning-token overhead relative to visible answer output."
            elif avg_reasoning > 0:
                reasoning_obs = "Concise reasoning with efficient visible output production."
            else:
                reasoning_obs = "Minimal or zero internal reasoning token overhead."

            # 2c. Latency & throughput analysis
            lat_ms = r.average_request_latency_ms or 0.0
            spd_fac = r.speed_factor or 0.0

            # 2d. Deterministic strengths & weaknesses
            strengths = []
            weaknesses = []

            if r.status == "completed":
                if r.answer_accuracy >= 1.0:
                    strengths.append("100% answer accuracy on completed questions")
                elif r.answer_accuracy >= 0.80:
                    strengths.append(f"High answer accuracy on completed questions ({r.answer_accuracy * 100:.0f}%)")

                if r.truncation_rate == 0.0:
                    strengths.append("Zero output truncation across all test questions")

                if r.completion_reliability >= 1.0:
                    strengths.append("100% completion reliability without timeout or format failures")

                if tok_sec >= 50.0:
                    strengths.append(f"High generation throughput ({tok_sec:.1f} tokens/sec)")

                if spd_fac >= 0.40:
                    strengths.append(f"Strong speed factor ({spd_fac:.4f}) with fast request latency ({round(lat_ms)} ms)")

                if r.best_overall:
                    strengths.append("Overall top-performing model across all evaluated benchmark dimensions")

                # Weaknesses
                if r.truncation_rate >= 0.50:
                    weaknesses.append(
                        f"High output truncation rate ({r.truncation_rate * 100:.0f}%) due to reasoning token budget exhaustion"
                    )
                elif r.truncation_rate > 0.0:
                    weaknesses.append(f"Occasional output truncation ({r.truncation_rate * 100:.0f}%)")

                if r.completion_reliability < 0.50:
                    weaknesses.append(
                        f"Low completion reliability ({r.completion_reliability * 100:.0f}%) primarily caused by truncated responses"
                    )

                if tok_sec > 0 and tok_sec < 20.0:
                    weaknesses.append(f"Lower generation throughput ({tok_sec:.1f} tokens/sec)")

                if r.effective_accuracy < 0.50:
                    weaknesses.append(f"Low effective accuracy ({r.effective_accuracy * 100:.0f}%)")
            elif r.status == "failed":
                weaknesses.append(f"Model encountered runtime execution error: {r.error or 'Unknown failure'}")
            elif r.status == "not_loaded":
                weaknesses.append("Model is not currently loaded in LM Studio")

            # 2e. Score Breakdown
            eff_acc = r.effective_accuracy
            comp_rel = r.completion_reliability
            score = r.overall_score

            acc_component = round(0.50 * eff_acc, 4)
            spd_component = round(0.30 * spd_fac, 4)
            rel_component = round(0.20 * comp_rel, 4)

            formatted_eq = (
                f"0.50 × {eff_acc:.4f} (Accuracy) + 0.30 × {spd_fac:.4f} (Speed) + "
                f"0.20 × {comp_rel:.4f} (Reliability) = {score:.4f}"
            )

            # 2f. Deterministic Textual Interpretation
            if r.status == "completed":
                if r.truncation_rate >= 0.60 and r.answer_accuracy >= 0.80:
                    interp = (
                        f"{r.display_name} generated correct answers ({r.answer_accuracy * 100:.0f}% accuracy on completed queries) "
                        f"and demonstrated high throughput ({tok_sec:.1f} tok/s), but suffered from a "
                        f"{r.truncation_rate * 100:.0f}% truncation rate due to reasoning token overhead under frozen token budgets. "
                        f"This lowered completion reliability to {comp_rel * 100:.0f}% and effective accuracy to {eff_acc * 100:.0f}%."
                    )
                elif r.effective_accuracy >= 0.80 and r.truncation_rate == 0.0:
                    interp = (
                        f"{r.display_name} achieved excellent effective accuracy ({eff_acc * 100:.0f}%) and complete reliability "
                        f"({comp_rel * 100:.0f}%) with zero output truncation, maintaining an efficient reasoning footprint "
                        f"({avg_reasoning:.1f} avg reasoning tokens) and stable response latency ({round(lat_ms)} ms)."
                    )
                else:
                    interp = (
                        f"{r.display_name} achieved an overall score of {score:.4f} with {eff_acc * 100:.0f}% effective accuracy, "
                        f"{comp_rel * 100:.0f}% reliability, and {r.truncation_rate * 100:.0f}% truncation rate."
                    )
            elif r.status == "not_loaded":
                interp = f"{r.display_name} was configured as a candidate model but is not currently loaded in local LM Studio."
            else:
                interp = f"{r.display_name} encountered an execution failure during testing: {r.error}."

            model_analysis_list.append({
                "model_id": r.model_id,
                "display_name": r.display_name,
                "status": r.status,
                "overall_score": r.overall_score,
                "overall_rank": r.overall_rank,
                "effective_accuracy": r.effective_accuracy,
                "answer_accuracy": r.answer_accuracy,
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
                "strengths": strengths,
                "weaknesses": weaknesses,
                "failure_summary": {
                    "total_attempts": total_attempts,
                    "counts": status_counts,
                    "distribution": failure_distribution,
                },
                "reasoning_efficiency": {
                    "average_reasoning_tokens": avg_reasoning,
                    "average_visible_tokens": avg_visible,
                    "average_total_output_tokens": avg_total,
                    "average_tokens_per_second": tok_sec,
                    "reasoning_to_visible_ratio": reasoning_to_visible_ratio,
                    "observation": reasoning_obs,
                },
                "latency_analysis": {
                    "average_request_latency_ms": lat_ms,
                    "successful_request_latency_ms": r.successful_request_latency_ms,
                    "speed_factor": spd_fac,
                    "total_inference_ms": r.total_inference_ms,
                    "orchestration_overhead_ms": r.orchestration_overhead_ms,
                    "note": "Lower latency yields higher speed factors (Speed Factor = 1 / (1 + Latency / 4000)).",
                },
                "score_breakdown": {
                    "formula": "overall_score = 0.50 * effective_accuracy + 0.30 * speed_factor + 0.20 * completion_reliability",
                    "effective_accuracy_weight": 0.50,
                    "effective_accuracy_value": eff_acc,
                    "accuracy_component": acc_component,
                    "speed_factor_weight": 0.30,
                    "speed_factor_value": spd_fac,
                    "speed_component": spd_component,
                    "completion_reliability_weight": 0.20,
                    "completion_reliability_value": comp_rel,
                    "reliability_component": rel_component,
                    "calculated_overall_score": score,
                    "formatted_equation": formatted_eq,
                },
                "interpretation": interp,
                "error": r.error,
            })

        # 3. Build side-by-side question-by-question analysis
        # Collect all questions across benchmarks
        question_dict: dict[str, dict[str, Any]] = {}

        for r in experiment.results:
            bm = benchmark_map.get(r.model_id)
            if not bm:
                continue

            for q_res in bm.results:
                q_id = q_res.question_id
                if q_id not in question_dict:
                    question_dict[q_id] = {
                        "question_id": q_id,
                        "question_text": q_res.question_text,
                        "question_type": q_res.question_type,
                        "model_results": {},
                    }

                # Format human readable status label & distinction note
                status_label = q_res.evaluation_status
                distinction_note = None

                if q_res.evaluation_status == "ANSWER_CORRECT":
                    status_label = "Correct"
                elif q_res.evaluation_status == "TRUNCATED_OUTPUT":
                    status_label = "Truncated (Token Budget Reached)"
                    if q_res.parsed_answer:
                        distinction_note = (
                            f"Answer '{q_res.parsed_answer}' was generated, but output reached token budget before structured JSON completed."
                        )
                    else:
                        distinction_note = "Model hit token budget before output could be structured."
                elif q_res.evaluation_status == "ANSWER_INCORRECT":
                    status_label = "Incorrect Answer"
                elif q_res.evaluation_status == "EMPTY_RESPONSE":
                    status_label = "Empty Response"
                elif q_res.evaluation_status == "MALFORMED_OUTPUT":
                    status_label = "Malformed Output"
                elif q_res.evaluation_status == "TIMEOUT":
                    status_label = "Request Timed Out"

                question_dict[q_id]["model_results"][r.model_id] = {
                    "model_id": r.model_id,
                    "display_name": r.display_name,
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
                    "status_label": status_label,
                    "distinction_note": distinction_note,
                }

        question_analysis_list = list(question_dict.values())

        # Determine winner info
        completed_analyses = [m for m in model_analysis_list if m["status"] == "completed"]
        winner_info = None
        if completed_analyses:
            sorted_by_rank = sorted(completed_analyses, key=lambda x: x.get("overall_rank", 999))
            top = sorted_by_rank[0]
            winner_info = {
                "model_id": top["model_id"],
                "display_name": top["display_name"],
                "overall_score": top["overall_score"],
                "effective_accuracy": top["effective_accuracy"],
                "completion_reliability": top["completion_reliability"],
                "speed_factor": top["latency_analysis"]["speed_factor"],
                "reason": (
                    f"Highest overall benchmark score ({top['overall_score']:.4f}) with "
                    f"{top['effective_accuracy'] * 100:.0f}% effective accuracy and "
                    f"{top['completion_reliability'] * 100:.0f}% completion reliability."
                ),
            }

        return {
            "experiment_id": experiment.id,
            "name": experiment.name,
            "created_at": experiment.created_at.isoformat() if experiment.created_at else "",
            "question_count": experiment.question_count,
            "model_count": experiment.model_count,
            "status": experiment.status,
            "total_wall_clock_ms": experiment.total_wall_clock_ms,
            "winner": winner_info,
            "model_analysis": model_analysis_list,
            "question_analysis": question_analysis_list,
        }


_intelligence_service_instance: ExperimentIntelligenceService | None = None


def get_experiment_intelligence_service() -> ExperimentIntelligenceService:
    """Singleton getter for ExperimentIntelligenceService."""
    global _intelligence_service_instance
    if _intelligence_service_instance is None:
        _intelligence_service_instance = ExperimentIntelligenceService()
    return _intelligence_service_instance
