"""
ExamPilot — Multi-Model Runner Service

Orchestrates sequential or concurrent execution of standardized examination
prompts across multiple local LLMs via LM Studio, capturing latency, reasoning
tokens, throughput, and structured outputs with independent fault isolation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from app.services.llm_service import LMStudioProvider, get_llm_provider
from app.services.prompt_templates import (
    build_json_schema_for_type,
    build_standard_prompt,
    extract_and_parse_json,
    get_max_tokens_for_type,
)

logger = logging.getLogger(__name__)


class ModelExecutionResult(BaseModel):
    """Execution metrics and structured response for a single model run."""

    model_id: str = Field(..., description="ID of the model that executed the prompt")
    success: bool = Field(..., description="Whether inference completed without fatal error")
    raw_response: str | None = Field(default=None, description="Raw text response from the model")
    parsed_response: dict[str, Any] = Field(
        default_factory=dict,
        description="Parsed JSON payload (answer, reasoning, confidence, etc.)",
    )
    answer: str | None = Field(default=None, description="Extracted answer string")
    reasoning: str | None = Field(default=None, description="Extracted step-by-step reasoning")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Self-reported model confidence")
    latency_ms: float | None = Field(default=None, description="Round-trip latency in milliseconds")
    max_tokens_used: int | None = Field(default=None, description="Configured token budget applied for this prompt")
    prompt_tokens: int | None = Field(default=None, description="Prompt token count")
    reasoning_tokens: int | None = Field(default=None, description="Model internal thinking token count")
    visible_tokens: int | None = Field(default=None, description="User-facing answer token count")
    total_output_tokens: int | None = Field(default=None, description="Total completion token count")
    tokens_generated: int | None = Field(default=None, description="Alias for total_output_tokens")
    tokens_per_second: float | None = Field(default=None, description="Generation speed (tok/s)")
    finish_reason: str | None = Field(default=None, description="Completion finish reason ('stop', 'length', etc.)")
    failure_reason: str | None = Field(
        default=None,
        description="Categorical failure reason ('TRUNCATED_OUTPUT', 'EMPTY_RESPONSE', 'MALFORMED_OUTPUT', 'TIMEOUT', 'PROVIDER_ERROR')",
    )
    error: str | None = Field(default=None, description="Error message if model failed")



class MultiModelRunSummary(BaseModel):
    """Aggregated report of a multi-model execution run on a question."""

    question_id: str | None = Field(default=None, description="Optional question identifier")
    question_text: str = Field(..., description="Question text evaluated")
    question_type: str = Field(default="MCQ", description="Question category")
    models_requested: list[str] = Field(default_factory=list, description="All requested model IDs")
    successful_models: list[str] = Field(default_factory=list, description="Models that succeeded")
    failed_models: list[str] = Field(default_factory=list, description="Models that encountered errors")
    total_duration_ms: float = Field(..., description="Total wall-clock duration of the run")
    results: list[ModelExecutionResult] = Field(
        default_factory=list,
        description="Per-model execution details",
    )


class ModelRunner:
    """Runs questions against one or multiple local LLMs with resource-safe execution."""

    def __init__(self, provider: LMStudioProvider | None = None) -> None:
        self.provider = provider or get_llm_provider()

    async def run_single_model(
        self,
        model_id: str,
        question_text: str,
        question_type: str = "MCQ",
        options: list[str] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ModelExecutionResult:
        """
        Execute a standardized prompt against a single model and extract structured metrics.
        """
        effective_max_tokens = max_tokens if max_tokens is not None else get_max_tokens_for_type(question_type)
        system_prompt, user_prompt = build_standard_prompt(
            question_type=question_type,
            question_text=question_text,
            options=options,
        )
        response_schema = build_json_schema_for_type(question_type)

        try:
            res = await self.provider.send_prompt(
                prompt=user_prompt,
                model=model_id,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=effective_max_tokens,
                response_format=response_schema,
            )

            latency_ms = res.get("latency_ms")
            prompt_tokens = res.get("prompt_tokens")
            reasoning_tokens = res.get("reasoning_tokens")
            visible_tokens = res.get("visible_tokens")
            total_output_tokens = res.get("total_output_tokens")
            tokens_generated = res.get("tokens_generated") or total_output_tokens
            tokens_per_sec = res.get("tokens_per_second")
            finish_reason = res.get("finish_reason")
            raw_text = res.get("response")

            if res.get("success"):
                if finish_reason == "length" and (not raw_text or not raw_text.strip()):
                    return ModelExecutionResult(
                        model_id=model_id,
                        success=False,
                        raw_response=raw_text,
                        parsed_response={},
                        answer=None,
                        reasoning=None,
                        confidence=None,
                        latency_ms=latency_ms,
                        max_tokens_used=effective_max_tokens,
                        prompt_tokens=prompt_tokens,
                        reasoning_tokens=reasoning_tokens,
                        visible_tokens=visible_tokens,
                        total_output_tokens=total_output_tokens,
                        tokens_generated=tokens_generated,
                        tokens_per_second=tokens_per_sec,
                        finish_reason=finish_reason,
                        failure_reason="TRUNCATED_OUTPUT",
                        error="Response truncated due to max_tokens limit before answer could be emitted.",
                    )

                if not raw_text or not raw_text.strip():
                    return ModelExecutionResult(
                        model_id=model_id,
                        success=False,
                        raw_response=raw_text,
                        parsed_response={},
                        answer=None,
                        reasoning=None,
                        confidence=None,
                        latency_ms=latency_ms,
                        max_tokens_used=effective_max_tokens,
                        prompt_tokens=prompt_tokens,
                        reasoning_tokens=reasoning_tokens,
                        visible_tokens=visible_tokens,
                        total_output_tokens=total_output_tokens,
                        tokens_generated=tokens_generated,
                        tokens_per_second=tokens_per_sec,
                        finish_reason=finish_reason,
                        failure_reason="EMPTY_RESPONSE",
                        error="Empty response content received from model.",
                    )

                parsed = extract_and_parse_json(raw_text)

                answer = parsed.get("answer")
                if not answer and "query" in parsed:
                    answer = parsed.get("query")
                elif not answer and "code" in parsed:
                    answer = parsed.get("code")
                elif not answer:
                    answer = raw_text

                reasoning = (
                    parsed.get("reasoning")
                    or parsed.get("explanation")
                    or parsed.get("approach")
                    or (", ".join(parsed.get("key_points", [])) if "key_points" in parsed else None)
                )

                raw_conf = parsed.get("confidence")
                conf_float: float | None = None
                if raw_conf is not None:
                    try:
                        conf_float = max(0.0, min(1.0, float(raw_conf)))
                    except (ValueError, TypeError):
                        conf_float = None

                failure_reason: str | None = None
                if finish_reason == "length":
                    failure_reason = "TRUNCATED_OUTPUT"
                elif not parsed.get("parsed"):
                    failure_reason = "MALFORMED_OUTPUT"

                return ModelExecutionResult(
                    model_id=model_id,
                    success=True,
                    raw_response=raw_text,
                    parsed_response=parsed,
                    answer=str(answer).strip() if answer else "",
                    reasoning=str(reasoning).strip() if reasoning else None,
                    confidence=conf_float,
                    latency_ms=latency_ms,
                    max_tokens_used=effective_max_tokens,
                    prompt_tokens=prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    visible_tokens=visible_tokens,
                    total_output_tokens=total_output_tokens,
                    tokens_generated=tokens_generated,
                    tokens_per_second=tokens_per_sec,
                    finish_reason=finish_reason,
                    failure_reason=failure_reason,
                    error=None,
                )
            else:
                err_msg = res.get("error") or "Unknown inference error"
                err_lower = err_msg.lower()
                failure_reason = "PROVIDER_ERROR"
                if "timed out" in err_lower or "timeout" in err_lower:
                    failure_reason = "TIMEOUT"

                return ModelExecutionResult(
                    model_id=model_id,
                    success=False,
                    raw_response=None,
                    parsed_response={},
                    answer=None,
                    reasoning=None,
                    confidence=None,
                    latency_ms=latency_ms,
                    max_tokens_used=effective_max_tokens,
                    prompt_tokens=prompt_tokens,
                    reasoning_tokens=reasoning_tokens,
                    visible_tokens=visible_tokens,
                    total_output_tokens=total_output_tokens,
                    tokens_generated=tokens_generated,
                    tokens_per_second=tokens_per_sec,
                    finish_reason=finish_reason,
                    failure_reason=failure_reason,
                    error=err_msg,
                )

        except Exception as exc:
            logger.error("Exception occurred while running model %s: %s", model_id, exc)
            return ModelExecutionResult(
                model_id=model_id,
                success=False,
                raw_response=None,
                parsed_response={},
                answer=None,
                reasoning=None,
                confidence=None,
                latency_ms=None,
                max_tokens_used=effective_max_tokens,
                prompt_tokens=None,
                reasoning_tokens=None,
                visible_tokens=None,
                total_output_tokens=None,
                tokens_generated=None,
                tokens_per_second=None,
                finish_reason=None,
                failure_reason="PROVIDER_ERROR",
                error=str(exc),
            )


    async def run_models(
        self,
        model_ids: list[str],
        question_text: str,
        question_id: str | None = None,
        question_type: str = "MCQ",
        options: list[str] | None = None,
        concurrency: int = 1,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> MultiModelRunSummary:
        """
        Execute the standardized question prompt across multiple models.

        Args:
            model_ids: List of model identifiers to test
            question_text: Question content
            question_id: Optional ID for tracking
            question_type: Question classification (MCQ, THEORY, CODING, SQL)
            options: Optional MCQ options list
            concurrency: Number of parallel models (default: 1 for local RAM/VRAM safety)
            temperature: Sampling temperature
            max_tokens: Max tokens limit

        Returns:
            MultiModelRunSummary with results from all models
        """
        start_time = time.perf_counter()
        results: list[ModelExecutionResult] = []

        if not model_ids:
            active_model = await self.provider.get_active_model()
            model_ids = [active_model] if active_model else ["default-model"]

        if concurrency <= 1:
            for m_id in model_ids:
                res = await self.run_single_model(
                    model_id=m_id,
                    question_text=question_text,
                    question_type=question_type,
                    options=options,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                results.append(res)
        else:
            sem = asyncio.Semaphore(concurrency)

            async def _worker(m_id: str):
                async with sem:
                    return await self.run_single_model(
                        model_id=m_id,
                        question_text=question_text,
                        question_type=question_type,
                        options=options,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )

            tasks = [_worker(m_id) for m_id in model_ids]
            results = await asyncio.gather(*tasks)

        total_duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        successful = [r.model_id for r in results if r.success]
        failed = [r.model_id for r in results if not r.success]

        return MultiModelRunSummary(
            question_id=question_id,
            question_text=question_text,
            question_type=question_type,
            models_requested=model_ids,
            successful_models=successful,
            failed_models=failed,
            total_duration_ms=total_duration_ms,
            results=results,
        )


_runner_instance: ModelRunner | None = None


def get_model_runner() -> ModelRunner:
    """Singleton getter for ModelRunner."""
    global _runner_instance
    if _runner_instance is None:
        _runner_instance = ModelRunner()
    return _runner_instance
