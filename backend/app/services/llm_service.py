"""
ExamPilot — LLM Service Layer

Handles communication with LM Studio's local OpenAI-compatible API.
Centralises connection testing, model discovery, and prompt execution.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LMStudioProvider:
    """Provider for local LM Studio LLM server via OpenAI-compatible endpoints."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def base_url(self) -> str:
        """Normalized LM Studio API base URL (e.g. http://localhost:1234/v1)."""
        return self.settings.LM_STUDIO_BASE_URL.rstrip("/")

    @property
    def timeout(self) -> float:
        """Timeout in seconds for LM Studio requests."""
        return float(self.settings.LM_STUDIO_TIMEOUT)

    async def check_connection(self) -> dict[str, Any]:
        """
        Check if LM Studio is reachable by querying GET /models.

        Returns:
            dict containing:
                - available (bool): True if server responded successfully
                - models (list[str]): List of loaded model IDs
                - active_model (str | None): Configured model or first available model
                - error (str | None): Error description if connection failed
        """
        url = f"{self.base_url}/models"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url)

                if resp.status_code == 200:
                    data = resp.json()
                    model_items = data.get("data", [])
                    models = [
                        item["id"]
                        for item in model_items
                        if isinstance(item, dict) and "id" in item
                    ]

                    # Use configured model if specified and valid, otherwise take first available
                    active_model: str | None = None
                    if self.settings.LM_STUDIO_MODEL:
                        active_model = self.settings.LM_STUDIO_MODEL
                    elif models:
                        active_model = models[0]

                    return {
                        "available": True,
                        "models": models,
                        "active_model": active_model,
                        "error": None,
                    }
                else:
                    return {
                        "available": False,
                        "models": [],
                        "active_model": None,
                        "error": f"LM Studio returned HTTP {resp.status_code}: {resp.text}",
                    }

        except httpx.ConnectError:
            return {
                "available": False,
                "models": [],
                "active_model": None,
                "error": f"Cannot connect to LM Studio at {self.base_url}. Ensure the local server is started.",
            }
        except httpx.TimeoutException:
            return {
                "available": False,
                "models": [],
                "active_model": None,
                "error": f"Connection to LM Studio timed out after {self.timeout}s.",
            }
        except Exception as exc:
            logger.error("Unexpected error during LM Studio connection check: %s", exc)
            return {
                "available": False,
                "models": [],
                "active_model": None,
                "error": str(exc),
            }

    async def get_models(self) -> list[str]:
        """
        Retrieve list of loaded models from LM Studio.

        Returns:
            list[str]: Model IDs available on the server.
        """
        info = await self.check_connection()
        return info.get("models", [])

    async def get_model_details(self) -> list[dict[str, Any]]:
        """
        Retrieve structured metadata for all loaded models from LM Studio.

        Returns:
            list[dict]: List of model details (model_id, display_name, provider, etc.)
        """
        url = f"{self.base_url}/models"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    model_items = data.get("data", [])
                    details: list[dict[str, Any]] = []
                    for item in model_items:
                        if isinstance(item, dict) and "id" in item:
                            m_id = item["id"]
                            # Clean display name: e.g. "google/gemma-4-e2b" -> "Gemma 4 E2B"
                            name_part = m_id.split("/")[-1].replace("-", " ").replace("_", " ").title()
                            details.append({
                                "model_id": m_id,
                                "display_name": name_part,
                                "provider": "lm-studio",
                                "available": True,
                                "context_length": item.get("context_length"),
                                "capabilities": ["chat", "completions"],
                            })
                    return details
        except Exception as exc:
            logger.warning("Failed to fetch detailed model metadata: %s", exc)

        # Fallback to model IDs list
        model_ids = await self.get_models()
        return [
            {
                "model_id": mid,
                "display_name": mid.split("/")[-1].replace("-", " ").title(),
                "provider": "lm-studio",
                "available": True,
                "context_length": None,
                "capabilities": ["chat", "completions"],
            }
            for mid in model_ids
        ]

    async def get_active_model(self) -> str | None:
        """
        Return the configured model name or the first detected model.

        Returns:
            str | None: Name of active model, or None if no models available.
        """
        info = await self.check_connection()
        return info.get("active_model")

    async def send_prompt(
        self,
        prompt: str,
        model: str | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        """
        Send a chat completion request to LM Studio and measure round-trip latency & token metrics.
        Portable OpenAI-compatible POST /v1/chat/completions implementation.

        Args:
            prompt: User prompt text.
            model: Optional model override.
            system_prompt: Optional system instructions.
            temperature: Sampling temperature (default: 0.7).
            max_tokens: Optional maximum token limit.
            response_format: Optional structured output response_format (e.g. json_schema).
            timeout_override: Optional per-request timeout in seconds (overrides class-level timeout).

        Returns:
            dict containing:
                - success (bool): True if completion succeeded
                - model (str | None): Model used
                - response (str | None): Generated response text
                - latency_ms (float | None): Request latency in milliseconds
                - prompt_tokens (int | None): Prompt tokens ingested
                - reasoning_tokens (int | None): Model internal thinking tokens
                - visible_tokens (int | None): User-facing answer tokens
                - total_output_tokens (int | None): Total completion tokens generated
                - tokens_generated (int | None): Backward-compatible alias for total_output_tokens
                - tokens_per_second (float | None): Token generation speed
                - finish_reason (str | None): Finish reason ("stop", "length", etc.)
                - usage (dict | None): Raw usage payload from LM Studio
                - error (str | None): Error message on failure
        """
        target_model = model or self.settings.LM_STUDIO_MODEL or "default"

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format

        url = f"{self.base_url}/chat/completions"
        request_timeout = timeout_override if timeout_override is not None else self.timeout
        start_time = time.perf_counter()

        try:
            async with httpx.AsyncClient(timeout=request_timeout) as client:
                resp = await client.post(url, json=payload)
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

                if resp.status_code == 200:
                    data = resp.json()
                    choices = data.get("choices", [])
                    usage = data.get("usage", {})

                    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
                    
                    reasoning_tokens = 0
                    if isinstance(usage, dict):
                        details = usage.get("completion_tokens_details", {})
                        if isinstance(details, dict):
                            reasoning_tokens = details.get("reasoning_tokens", 0)

                    visible_tokens: int | None = None
                    if completion_tokens is not None:
                        visible_tokens = max(0, completion_tokens - (reasoning_tokens or 0))

                    tokens_per_sec: float | None = None
                    if completion_tokens is not None and latency_ms > 0:
                        tokens_per_sec = round(completion_tokens / (latency_ms / 1000.0), 2)

                    if choices and isinstance(choices[0], dict) and "message" in choices[0]:
                        msg = choices[0]["message"]
                        content = msg.get("content", "")
                        finish_reason = choices[0].get("finish_reason", "stop")
                        resp_model = data.get("model") or target_model

                        return {
                            "success": True,
                            "model": resp_model,
                            "response": content,
                            "latency_ms": latency_ms,
                            "prompt_tokens": prompt_tokens,
                            "reasoning_tokens": reasoning_tokens,
                            "visible_tokens": visible_tokens,
                            "total_output_tokens": completion_tokens,
                            "tokens_generated": completion_tokens,
                            "tokens_per_second": tokens_per_sec,
                            "finish_reason": finish_reason,
                            "usage": usage,
                            "error": None,
                        }

                    return {
                        "success": False,
                        "model": target_model,
                        "response": None,
                        "latency_ms": latency_ms,
                        "prompt_tokens": prompt_tokens,
                        "reasoning_tokens": reasoning_tokens,
                        "visible_tokens": visible_tokens,
                        "total_output_tokens": None,
                        "tokens_generated": None,
                        "tokens_per_second": None,
                        "finish_reason": None,
                        "usage": None,
                        "error": "Malformed response received from LM Studio API.",
                    }
                else:
                    return {
                        "success": False,
                        "model": target_model,
                        "response": None,
                        "latency_ms": latency_ms,
                        "prompt_tokens": None,
                        "reasoning_tokens": None,
                        "visible_tokens": None,
                        "total_output_tokens": None,
                        "tokens_generated": None,
                        "tokens_per_second": None,
                        "finish_reason": None,
                        "usage": None,
                        "error": f"LM Studio API returned HTTP {resp.status_code}: {resp.text}",
                    }

        except httpx.ConnectError:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "success": False,
                "model": target_model,
                "response": None,
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "reasoning_tokens": None,
                "visible_tokens": None,
                "total_output_tokens": None,
                "tokens_generated": None,
                "tokens_per_second": None,
                "finish_reason": None,
                "usage": None,
                "error": f"Cannot connect to LM Studio at {self.base_url}. Ensure the local server is started.",
            }
        except httpx.TimeoutException:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return {
                "success": False,
                "model": target_model,
                "response": None,
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "reasoning_tokens": None,
                "visible_tokens": None,
                "total_output_tokens": None,
                "tokens_generated": None,
                "tokens_per_second": None,
                "finish_reason": None,
                "usage": None,
                "error": f"Request to LM Studio timed out after {self.timeout}s.",
            }
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.error("Unexpected error during prompt execution: %s", exc)
            return {
                "success": False,
                "model": target_model,
                "response": None,
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "reasoning_tokens": None,
                "visible_tokens": None,
                "total_output_tokens": None,
                "tokens_generated": None,
                "tokens_per_second": None,
                "finish_reason": None,
                "usage": None,
                "error": str(exc),
            }


_provider_instance: LMStudioProvider | None = None


def get_llm_provider() -> LMStudioProvider:
    """Return a singleton instance of LMStudioProvider."""
    global _provider_instance
    if _provider_instance is None:
        _provider_instance = LMStudioProvider()
    return _provider_instance
