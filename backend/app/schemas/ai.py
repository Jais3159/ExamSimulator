"""
ExamPilot — AI Schemas

Pydantic schemas for LM Studio status and test prompt endpoints.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    """Abstraction for a discovered local model."""

    model_id: str = Field(..., description="Unique model identifier, e.g., google/gemma-4-e2b")
    display_name: str = Field(..., description="Human-readable model name")
    provider: str = Field(default="lm-studio", description="Provider identifier")
    available: bool = Field(default=True, description="Whether the model is ready for inference")
    context_length: int | None = Field(default=None, description="Context window length if reported")
    capabilities: list[str] = Field(
        default_factory=lambda: ["chat", "completions"],
        description="Supported capabilities",
    )


class AIStatusResponse(BaseModel):
    """Response schema for GET /api/ai/status."""

    available: bool = Field(..., description="Whether LM Studio is reachable")
    base_url: str = Field(..., description="Configured LM Studio base URL")
    model: str | None = Field(default=None, description="Active or detected model name")
    models: list[str] = Field(default_factory=list, description="All models discovered in LM Studio")
    message: str = Field(..., description="Human-readable status message")


class AIModelsResponse(BaseModel):
    """Response schema for GET /api/ai/models."""

    models: list[str] = Field(default_factory=list, description="List of loaded model IDs")
    active_model: str | None = Field(default=None, description="Currently selected or active model")
    model_details: list[ModelInfo] = Field(
        default_factory=list,
        description="Structured metadata for each loaded model",
    )



class AITestRequest(BaseModel):
    """Request schema for POST /api/ai/test."""

    prompt: str = Field(
        default="What is inheritance in Java?",
        min_length=1,
        description="Prompt to send to LM Studio",
    )
    model: str | None = Field(
        default=None,
        description="Optional model ID override to target a specific loaded model",
    )
    system_prompt: str | None = Field(
        default=None,
        description="Optional system prompt instructions for behavior/persona",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature between 0.0 and 2.0",
    )
    max_tokens: int | None = Field(
        default=None,
        gt=0,
        description="Optional maximum token limit for completion",
    )


class AITestResponse(BaseModel):
    """Response schema for POST /api/ai/test."""

    success: bool = Field(..., description="Whether the prompt was successfully answered")
    model: str | None = Field(default=None, description="Model used for completion")
    response: str | None = Field(default=None, description="Model response text")
    latency_ms: float | None = Field(default=None, description="Response time in milliseconds")
    tokens_generated: int | None = Field(default=None, description="Number of tokens generated in completion")
    tokens_per_second: float | None = Field(default=None, description="Calculated generation speed (tok/s)")
    error: str | None = Field(default=None, description="Error message if prompt failed")


