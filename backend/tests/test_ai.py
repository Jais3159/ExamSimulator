"""
ExamPilot — Tests for AI endpoints (/api/ai/status and /api/ai/test)

Tests mock LM Studio's HTTP server using unittest.mock to ensure offline reliability.
"""

from unittest.mock import AsyncMock, patch

import httpx
import pytest


def test_ai_status_connected(client):
    """LM Studio reachable with loaded model returns available: True and model name."""
    mock_resp = httpx.Response(
        status_code=200,
        json={
            "object": "list",
            "data": [
                {"id": "qwen2.5-coder-7b-instruct", "object": "model"},
                {"id": "llama-3.2-3b-instruct", "object": "model"},
            ],
        },
        request=httpx.Request("GET", "http://localhost:1234/v1/models"),
    )

    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_resp

        response = client.get("/api/ai/status")
        assert response.status_code == 200

        data = response.json()
        assert data["available"] is True
        assert data["model"] == "qwen2.5-coder-7b-instruct"
        assert data["models"] == ["qwen2.5-coder-7b-instruct", "llama-3.2-3b-instruct"]
        assert "Connected" in data["message"]
        assert "base_url" in data


def test_ai_models_endpoint(client):
    """GET /api/ai/models returns the list of models and active model."""
    mock_resp = httpx.Response(
        status_code=200,
        json={
            "object": "list",
            "data": [
                {"id": "qwen2.5-coder-7b-instruct", "object": "model"},
                {"id": "mistral-7b-instruct", "object": "model"},
            ],
        },
        request=httpx.Request("GET", "http://localhost:1234/v1/models"),
    )

    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock, return_value=mock_resp):
        response = client.get("/api/ai/models")
        assert response.status_code == 200
        data = response.json()
        assert data["models"] == ["qwen2.5-coder-7b-instruct", "mistral-7b-instruct"]
        assert data["active_model"] == "qwen2.5-coder-7b-instruct"


def test_ai_status_disconnected(client):
    """LM Studio unreachable returns HTTP 200 with available: False."""
    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock) as mock_get:
        mock_get.side_effect = httpx.ConnectError("Connection refused")

        response = client.get("/api/ai/status")
        assert response.status_code == 200

        data = response.json()
        assert data["available"] is False
        assert data["model"] is None
        assert data["models"] == []
        assert "Cannot connect" in data["message"] or "unreachable" in data["message"]


def test_ai_test_prompt_success(client):
    """Sending a prompt returns generated response, active model, and latency."""
    models_resp = httpx.Response(
        status_code=200,
        json={
            "object": "list",
            "data": [{"id": "qwen2.5-coder-7b-instruct", "object": "model"}],
        },
        request=httpx.Request("GET", "http://localhost:1234/v1/models"),
    )

    chat_resp = httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-test-123",
            "object": "chat.completion",
            "model": "qwen2.5-coder-7b-instruct",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Inheritance allows a class to acquire properties from another class.",
                    },
                    "finish_reason": "stop",
                }
            ],
        },
        request=httpx.Request("POST", "http://localhost:1234/v1/chat/completions"),
    )

    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock, return_value=models_resp), \
         patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=chat_resp):

        response = client.post("/api/ai/test", json={"prompt": "What is inheritance in Java?"})
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True
        assert data["model"] == "qwen2.5-coder-7b-instruct"
        assert "Inheritance allows" in data["response"]
        assert isinstance(data["latency_ms"], (int, float))
        assert data["latency_ms"] >= 0
        assert data["error"] is None


def test_ai_test_prompt_with_custom_parameters(client):
    """Test POST /api/ai/test with custom model override, system prompt, temperature, and max_tokens."""
    models_resp = httpx.Response(
        status_code=200,
        json={
            "object": "list",
            "data": [
                {"id": "qwen2.5-coder-7b-instruct", "object": "model"},
                {"id": "llama-3.2-3b-instruct", "object": "model"},
            ],
        },
        request=httpx.Request("GET", "http://localhost:1234/v1/models"),
    )

    chat_resp = httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-test-456",
            "object": "chat.completion",
            "model": "llama-3.2-3b-instruct",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Custom model response.",
                    },
                    "finish_reason": "stop",
                }
            ],
        },
        request=httpx.Request("POST", "http://localhost:1234/v1/chat/completions"),
    )

    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock, return_value=models_resp), \
         patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock, return_value=chat_resp) as mock_post:

        payload = {
            "prompt": "Explain encapsulation",
            "model": "llama-3.2-3b-instruct",
            "system_prompt": "You are an expert Java tutor.",
            "temperature": 0.3,
            "max_tokens": 150,
        }
        response = client.post("/api/ai/test", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True
        assert data["model"] == "llama-3.2-3b-instruct"
        assert data["response"] == "Custom model response."

        # Verify payload sent to httpx post
        called_args, called_kwargs = mock_post.call_args
        sent_json = called_kwargs.get("json", {})
        assert sent_json["model"] == "llama-3.2-3b-instruct"
        assert sent_json["temperature"] == 0.3
        assert sent_json["max_tokens"] == 150
        assert sent_json["messages"][0] == {"role": "system", "content": "You are an expert Java tutor."}
        assert sent_json["messages"][1] == {"role": "user", "content": "Explain encapsulation"}


def test_ai_test_prompt_timeout(client):
    """Timeout during chat completion returns HTTP 200 with success: False and error details."""
    models_resp = httpx.Response(
        status_code=200,
        json={
            "object": "list",
            "data": [{"id": "qwen2.5-coder-7b-instruct", "object": "model"}],
        },
        request=httpx.Request("GET", "http://localhost:1234/v1/models"),
    )

    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock, return_value=models_resp), \
         patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock, side_effect=httpx.TimeoutException("Timed out")):

        response = client.post("/api/ai/test", json={"prompt": "Explain recursion"})
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is False
        assert data["response"] is None
        assert "timed out" in data["error"].lower()


def test_ai_test_prompt_connection_error(client):
    """Connection error during prompt execution returns HTTP 200 with graceful error message."""
    with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock, side_effect=httpx.ConnectError("Connection refused")), \
         patch.object(httpx.AsyncClient, "post", new_callable=AsyncMock, side_effect=httpx.ConnectError("Connection refused")):
        response = client.post("/api/ai/test", json={"prompt": "Test connection failure"})
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is False
        assert data["response"] is None
        assert "connect" in data["error"].lower()


