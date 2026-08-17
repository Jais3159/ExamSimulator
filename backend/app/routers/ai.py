"""
ExamPilot — AI Router

Provides endpoints to verify LM Studio connection, list models, and run test completions.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.schemas.ai import AIModelsResponse, AIStatusResponse, AITestRequest, AITestResponse
from app.services.llm_service import LMStudioProvider, get_llm_provider

router = APIRouter(prefix="/api/ai", tags=["AI"])


@router.get("/status", response_model=AIStatusResponse)
async def get_ai_status(
    settings: Settings = Depends(get_settings),
    provider: LMStudioProvider = Depends(get_llm_provider),
) -> AIStatusResponse:
    """
    Check connectivity with LM Studio, discover models, and identify the active model.
    Always returns HTTP 200 with structured status information.
    """
    conn_info = await provider.check_connection()
    is_available = conn_info["available"]
    active_model = conn_info["active_model"]
    models = conn_info.get("models", [])

    if is_available:
        if active_model:
            message = f"Connected to LM Studio. Active model: {active_model}"
        else:
            message = "Connected to LM Studio, but no models are currently loaded."
    else:
        message = conn_info.get("error") or f"Cannot connect to LM Studio at {settings.LM_STUDIO_BASE_URL}"

    return AIStatusResponse(
        available=is_available,
        base_url=settings.LM_STUDIO_BASE_URL,
        model=active_model,
        models=models,
        message=message,
    )


@router.get("/models", response_model=AIModelsResponse)
async def get_ai_models(
    provider: LMStudioProvider = Depends(get_llm_provider),
) -> AIModelsResponse:
    """
    Retrieve all loaded models and structured metadata from the local LM Studio instance.
    """
    conn_info = await provider.check_connection()
    details = await provider.get_model_details()
    return AIModelsResponse(
        models=conn_info.get("models", []),
        active_model=conn_info.get("active_model"),
        model_details=details,
    )


@router.post("/test", response_model=AITestResponse)
async def post_ai_test(
    body: AITestRequest,
    provider: LMStudioProvider = Depends(get_llm_provider),
) -> AITestResponse:
    """
    Send a test prompt to LM Studio with optional model, system prompt, temperature, and token limit.
    Always returns HTTP 200 with success status and details.
    """
    target_model = body.model
    if not target_model:
        target_model = await provider.get_active_model()

    result = await provider.send_prompt(
        prompt=body.prompt,
        model=target_model,
        system_prompt=body.system_prompt,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
    )

    return AITestResponse(
        success=result["success"],
        model=result["model"],
        response=result["response"],
        latency_ms=result["latency_ms"],
        tokens_generated=result.get("tokens_generated"),
        tokens_per_second=result.get("tokens_per_second"),
        error=result.get("error"),
    )


