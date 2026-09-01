"""
ExamPilot — Direct Question Answering Router

Provides lightweight POST /api/answer endpoint for direct practice question solving
via local LM Studio without triggering benchmark runs or database persistence.
Supports MCQ, CODING, DEBUGGING, OUTPUT_PREDICTION, SQL, NUMERICAL, and THEORY.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

from app.services.llm_service import LMStudioProvider, get_llm_provider
from app.services.prompt_templates import (
    build_json_schema_for_type,
    build_standard_prompt,
    clean_code_answer,
    extract_and_parse_json,
    get_max_tokens_for_type,
)
from app.services.question_intelligence import get_question_classifier

router = APIRouter(prefix="/api/answer", tags=["Answer Solver"])


class AnswerRequest(BaseModel):
    """Payload for submitting a single question to solve."""

    question: str = Field(..., min_length=1, description="Question text to solve")
    options: list[str] | None = Field(default=None, description="Optional MCQ options")
    model_id: str | None = Field(default=None, description="Optional target model ID")


class AnswerResponse(BaseModel):
    """Clean structured answer response."""

    answer: str
    explanation: str
    confidence: float
    model_id: str
    latency_ms: float
    question_type: str = Field(default="THEORY", description="Detected question category")


@router.post("", response_model=AnswerResponse)
async def get_question_answer(
    payload: AnswerRequest,
    provider: LMStudioProvider = Depends(get_llm_provider),
) -> AnswerResponse:
    """
    Solve a user-provided exam question using local LM Studio inference.
    Determines the question category before generating the answer.
    Does NOT record benchmark metrics or write to database.
    """
    question_text = payload.question.strip()
    if not question_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question text cannot be empty.",
        )

    # Clean options
    clean_options = None
    if payload.options:
        opts = [str(o).strip() for o in payload.options if o and str(o).strip()]
        if len(opts) >= 2:
            clean_options = opts

    # Determine target model — use settings directly to avoid extra /models HTTP call
    target_model = payload.model_id
    if not target_model:
        target_model = provider.settings.LM_STUDIO_MODEL or "default"

    # Step 1: Detect question category before generating the answer
    classifier = get_question_classifier()
    classification = classifier.classify_deterministic(question_text, clean_options)
    q_type = classification.type if classification else "THEORY"

    # Step 2: Build standardized prompt & schema
    sys_prompt, user_prompt = build_standard_prompt(
        question_type=q_type,
        question_text=question_text,
        options=clean_options,
    )
    is_coding = q_type == "CODING"
    # Plain text generation for CODING only (no response_format/json_schema); JSON schema for other types
    schema = None if is_coding else build_json_schema_for_type(q_type)
    token_budget = get_max_tokens_for_type(q_type)
    if q_type in ["CODING", "DEBUGGING"]:
        token_budget = max(token_budget, 4096)

    # Step 2b: Type-specific generation parameters for speed & quality
    settings = provider.settings
    if q_type in ["MCQ", "NUMERICAL"]:
        temperature = 0.0  # Deterministic for factual MCQs
        request_timeout = float(settings.LM_STUDIO_TIMEOUT_MCQ)
    elif is_coding or q_type == "DEBUGGING":
        temperature = 0.2
        request_timeout = float(settings.LM_STUDIO_TIMEOUT)
    else:
        temperature = 0.3
        request_timeout = float(settings.LM_STUDIO_TIMEOUT)

    # Step 3 & 4: Execution via LM Studio with automatic CODING retry
    from app.services.prompt_templates import (
        build_coding_retry_prompt,
        detect_incomplete_code,
        validate_coding_requirements_coverage,
    )
    from app.services.question_intelligence import detect_programming_language

    max_attempts = 2 if is_coding else 1
    lang = detect_programming_language(question_text) if is_coding else None

    final_ans = ""
    final_conf = 1.0
    final_exp = ""
    last_validation_reason = "Incomplete response"
    total_latency_ms = 0.0

    for attempt in range(1, max_attempts + 1):
        current_user_prompt = user_prompt if attempt == 1 else build_coding_retry_prompt(question_text)
        current_budget = token_budget

        # On retry, escalate token budget if previous attempt hit the limit
        if attempt > 1:
            current_budget = max(token_budget, 12288)

        result = await provider.send_prompt(
            prompt=current_user_prompt,
            model=target_model,
            system_prompt=sys_prompt,
            temperature=temperature,
            max_tokens=current_budget,
            response_format=schema,
            timeout_override=request_timeout,
        )

        finish_reason = result.get("finish_reason", "stop")
        latency_ms = result.get("latency_ms", 0.0)
        total_latency_ms += latency_ms
        tokens_used = result.get("total_output_tokens") or result.get("tokens_generated") or result.get("tokens_used")

        if not result.get("success"):
            err_msg = result.get("error", "Unknown error")
            if "Cannot connect to LM Studio" in err_msg or "ConnectError" in err_msg:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"LM Studio is unavailable at {provider.base_url}. Please ensure the local server is running.",
                )
            elif "timed out" in err_msg.lower():
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Request to LM Studio timed out. Please try again.",
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Inference failed on model '{target_model}': {err_msg}",
                )

        raw_response = result.get("response", "") or ""

        # Check finish_reason="length" — model ran out of tokens
        # For coding, this strongly indicates truncated code — trigger retry
        if is_coding and finish_reason == "length" and attempt < max_attempts:
            logger.warning(
                "Coding attempt %d/%d hit token limit (finish_reason=length, tokens=%s). Retrying with higher budget...",
                attempt, max_attempts, str(tokens_used),
            )
            last_validation_reason = "Token budget exhausted (finish_reason=length)"
            continue

        if is_coding:
            # Plain-text extraction for CODING: do NOT call extract_and_parse_json()
            raw_ans = clean_code_answer(raw_response, strip_comments=False)
            conf_val = 1.0
            exp = ""
        else:
            parsed = extract_and_parse_json(raw_response, question_type=q_type)
            raw_ans = str(parsed.get("answer", "")).strip()
            conf_val = parsed.get("confidence")
            exp = str(parsed.get("reasoning", "") or parsed.get("explanation", "")).strip()

            # Empty answer protection for structured responses
            if not raw_ans:
                cleaned_raw = raw_response.strip()
                if cleaned_raw:
                    code_match = re.search(r"```(?:[a-zA-Z0-9_\-+]+)?\s*([\s\S]*?)\s*```", cleaned_raw)
                    if code_match:
                        raw_ans = clean_code_answer(code_match.group(1))
                    else:
                        raw_ans = clean_code_answer(cleaned_raw) if q_type in ["DEBUGGING", "SQL"] else cleaned_raw

        if not raw_ans:
            is_incomplete = True
            validation_reason = "Model generated an empty answer"
            ans_to_use = ""
        elif is_coding:
            is_incomplete, validation_reason = detect_incomplete_code(raw_ans, lang)
            if not is_incomplete:
                cleaned_ans = clean_code_answer(raw_ans, strip_comments=True)
                is_incomplete, validation_reason = detect_incomplete_code(cleaned_ans, lang)
                ans_to_use = cleaned_ans
            else:
                ans_to_use = raw_ans

            # Requirement coverage validation for CODING tasks
            if not is_incomplete:
                req_ok, req_reason = validate_coding_requirements_coverage(ans_to_use, question_text, lang)
                if not req_ok:
                    is_incomplete = True
                    validation_reason = req_reason
        else:
            is_incomplete = False
            validation_reason = "PASSED"
            ans_to_use = clean_code_answer(raw_ans) if q_type in ["DEBUGGING", "SQL"] else raw_ans

        validation_result = "FAILED" if is_incomplete else "PASSED"

        logger.info(
            "Generation Attempt | type=%s | attempt=%d | finish_reason=%s | tokens=%s | len=%d | validation=%s | reason=%s",
            q_type,
            attempt,
            finish_reason,
            str(tokens_used),
            len(raw_ans),
            validation_result,
            validation_reason,
        )

        if not is_incomplete:
            final_ans = ans_to_use
            final_conf = 1.0 if is_coding else max(0.0, min(1.0, float(conf_val if conf_val is not None else 1.0)))
            final_exp = "" if is_coding else (exp or ("Complete executable solution." if q_type in ["DEBUGGING", "SQL"] else "Model solution provided."))
            break
        else:
            last_validation_reason = validation_reason
            if attempt < max_attempts:
                logger.warning(
                    "Attempt %d/%d for model '%s' failed validation (%s). Retrying with correction prompt...",
                    attempt,
                    max_attempts,
                    target_model,
                    validation_reason,
                )
                continue
            else:
                logger.warning(
                    "All %d attempt(s) for model '%s' failed validation (%s). Rejecting with 502.",
                    max_attempts,
                    target_model,
                    validation_reason,
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Model '{target_model}' returned an incomplete coding solution ({last_validation_reason}). Please retry.",
                )

    return AnswerResponse(
        answer=final_ans,
        explanation=final_exp,
        confidence=final_conf,
        model_id=target_model,
        latency_ms=total_latency_ms,
        question_type=q_type,
    )

