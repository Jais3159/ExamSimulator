"""
ExamPilot — Model Comparison Engine

Computes authoritative rankings and badges across multi-model benchmark results
using strictly frozen benchmark metrics.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def compute_standard_ranks(items: list[dict[str, Any]], key_fn, reverse: bool = True) -> list[int]:
    """
    Compute standard competition rankings (1, 2, 2, 4) for a list of items based on key_fn.
    reverse=True means higher key value is better (Rank 1).
    reverse=False means lower key value is better (Rank 1).
    """
    if not items:
        return []

    # Sort indexed items
    indexed = list(enumerate(items))
    sorted_items = sorted(indexed, key=lambda x: key_fn(x[1]), reverse=reverse)

    ranks = [0] * len(items)
    current_rank = 1

    for i, (orig_idx, item) in enumerate(sorted_items):
        if i > 0:
            prev_orig_idx, prev_item = sorted_items[i - 1]
            if key_fn(item) != key_fn(prev_item):
                current_rank = i + 1
        ranks[orig_idx] = current_rank

    return ranks


class ComparisonService:
    """Computes transparent relative rankings and badges across multi-model benchmark results."""

    def compare_results(self, model_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Rank and annotate model results based on frozen benchmark metrics.

        Produces:
            1. accuracy_rank (effective_accuracy DESC)
            2. reliability_rank (completion_reliability DESC)
            3. speed_rank (average_request_latency_ms ASC among valid latencies)
            4. truncation_rank (truncation_rate ASC)
            5. overall_rank (overall_score DESC)
            6. Badges: best_overall, best_accuracy, best_reliability, best_speed
        """
        if not model_results:
            return []

        results = [dict(r) for r in model_results]
        n = len(results)

        # 1. Effective Accuracy Rank (higher is better)
        acc_ranks = compute_standard_ranks(
            results,
            key_fn=lambda r: (
                r.get("effective_accuracy", 0.0),
                r.get("answer_accuracy", 0.0),
                r.get("average_score", 0.0),
            ),
            reverse=True,
        )

        # 2. Completion Reliability Rank (higher is better)
        rel_ranks = compute_standard_ranks(
            results,
            key_fn=lambda r: r.get("completion_reliability", 0.0),
            reverse=True,
        )

        # 3. Speed Rank (lower latency is better; treat 0 or None as very large)
        speed_ranks = compute_standard_ranks(
            results,
            key_fn=lambda r: (
                r.get("average_request_latency_ms")
                if r.get("average_request_latency_ms") and r.get("average_request_latency_ms") > 0
                else 1e9
            ),
            reverse=False,
        )

        # 4. Truncation Rank (lower truncation rate is better)
        trunc_ranks = compute_standard_ranks(
            results,
            key_fn=lambda r: r.get("truncation_rate", 0.0),
            reverse=False,
        )

        # 5. Overall Rank (higher overall_score is better)
        overall_ranks = compute_standard_ranks(
            results,
            key_fn=lambda r: (
                r.get("overall_score", 0.0),
                r.get("effective_accuracy", 0.0),
                -(r.get("average_request_latency_ms", 1e9) or 1e9),
            ),
            reverse=True,
        )

        # Assign computed ranks
        for idx, res in enumerate(results):
            res["accuracy_rank"] = acc_ranks[idx]
            res["reliability_rank"] = rel_ranks[idx]
            res["speed_rank"] = speed_ranks[idx]
            res["truncation_rank"] = trunc_ranks[idx]
            res["overall_rank"] = overall_ranks[idx]

            # Default badges
            res["best_accuracy"] = False
            res["best_reliability"] = False
            res["best_speed"] = False
            res["best_overall"] = False

        # Assign Badges based on top rankings (no fabrication)
        completed_results = [r for r in results if r.get("status") != "not_loaded"]
        if completed_results:
            max_acc = max(r.get("effective_accuracy", 0.0) for r in completed_results)
            if max_acc > 0:
                for r in completed_results:
                    if r.get("effective_accuracy", 0.0) == max_acc:
                        r["best_accuracy"] = True

            max_rel = max(r.get("completion_reliability", 0.0) for r in completed_results)
            if max_rel > 0:
                for r in completed_results:
                    if r.get("completion_reliability", 0.0) == max_rel:
                        r["best_reliability"] = True

            valid_speeds = [
                r for r in completed_results
                if r.get("average_request_latency_ms") and r.get("average_request_latency_ms") > 0
            ]
            if valid_speeds:
                min_lat = min(r.get("average_request_latency_ms") for r in valid_speeds)
                for r in valid_speeds:
                    if r.get("average_request_latency_ms") == min_lat:
                        r["best_speed"] = True

            max_overall = max(r.get("overall_score", 0.0) for r in completed_results)
            if max_overall > 0:
                for r in completed_results:
                    if r.get("overall_score", 0.0) == max_overall:
                        r["best_overall"] = True

        # Sort by overall_rank ascending (Rank 1 first)
        results.sort(key=lambda r: (r.get("overall_rank", 999), r.get("display_name", "")))
        return results


_comparison_service_instance: ComparisonService | None = None


def get_comparison_service() -> ComparisonService:
    """Singleton getter for ComparisonService."""
    global _comparison_service_instance
    if _comparison_service_instance is None:
        _comparison_service_instance = ComparisonService()
    return _comparison_service_instance
