"""
ExamPilot — Model Runner, Prompt Templates & Structured Output Unit Tests
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app.config import get_settings
from app.services.model_runner import ModelRunner
from app.services.prompt_templates import (
    build_coding_prompt,
    build_json_schema_for_type,
    build_mcq_prompt,
    build_numerical_prompt,
    build_sql_prompt,
    build_standard_prompt,
    build_theory_prompt,
    extract_and_parse_json,
    get_max_tokens_for_type,
)


@pytest.fixture
def runner():
    return ModelRunner()


def test_question_type_token_budgets_configurable():
    """Verify configurable token budgets read dynamically from settings."""
    settings = get_settings()
    assert get_max_tokens_for_type("MCQ") == settings.TOKEN_BUDGET_MCQ
    assert get_max_tokens_for_type("NUMERICAL") == settings.TOKEN_BUDGET_NUMERICAL
    assert get_max_tokens_for_type("SQL") == settings.TOKEN_BUDGET_SQL
    assert get_max_tokens_for_type("THEORY") == settings.TOKEN_BUDGET_THEORY
    assert get_max_tokens_for_type("CODING") == settings.TOKEN_BUDGET_CODING
    assert get_max_tokens_for_type(None) == settings.TOKEN_BUDGET_DEFAULT


def test_build_json_schema_for_types():
    """Verify strict JSON Schema structured output builder for all question types."""
    for q_type in ["MCQ", "THEORY", "SQL", "NUMERICAL", "CODING"]:
        schema_obj = build_json_schema_for_type(q_type)
        assert schema_obj["type"] == "json_schema"
        js = schema_obj["json_schema"]
        assert js["strict"] is True
        assert js["schema"]["type"] == "object"
        assert js["schema"]["additionalProperties"] is False
        assert set(js["schema"]["required"]) == {"confidence", "answer", "reasoning"}
        assert js["schema"]["properties"]["confidence"]["type"] == "number"
        assert js["schema"]["properties"]["answer"]["type"] == "string"
        assert js["schema"]["properties"]["reasoning"]["type"] == "string"


def test_prompt_template_builders():
    """Verify standard prompt builders format question properly."""
    sys_mcq, user_mcq = build_standard_prompt("MCQ", "Which is immutable?", ["String", "StringBuilder"])
    assert "JSON object" in sys_mcq
    assert "Which is immutable?" in user_mcq
    assert "String" in user_mcq
    assert '"confidence":' in user_mcq
    assert '"answer":' in user_mcq

    sys_num, user_num = build_standard_prompt("NUMERICAL", "Calculate 256 - 90 + 40")
    assert '"answer":' in user_num
    assert '"confidence":' in user_num

    sys_code, user_code = build_standard_prompt("CODING", "Write binary search")
    assert "complete executable source code" in sys_code.lower()
    assert "Write binary search" in user_code

    sys_sql, user_sql = build_standard_prompt("SQL", "Select active users")
    assert '"answer":' in user_sql
    assert '"confidence":' in user_sql

    sys_th, user_th = build_standard_prompt("THEORY", "Define encapsulation")
    assert '"answer":' in user_th
    assert '"confidence":' in user_th


def test_extract_and_parse_json_variants():
    """Verify JSON extractor handles raw JSON, markdown fences, and missing confidence."""
    clean = '{"confidence": 0.95, "answer": "String", "reasoning": "Strings cannot be modified."}'
    p1 = extract_and_parse_json(clean)
    assert p1["parsed"] is True
    assert p1["answer"] == "String"
    assert p1["confidence"] == 0.95

    fenced = "```json\n{\n  \"confidence\": 0.9,\n  \"answer\": \"ArrayList\",\n  \"reasoning\": \"Preserves order.\"\n}\n```"
    p2 = extract_and_parse_json(fenced)
    assert p2["parsed"] is True
    assert p2["answer"] == "ArrayList"
    assert p2["confidence"] == 0.9

    invalid = "I cannot fulfill this request."
    p3 = extract_and_parse_json(invalid)
    assert p3["parsed"] is False
    assert p3["confidence"] is None
    assert p3["answer"] == invalid


def test_extract_and_parse_json_java_coding_with_escaped_newlines():
    """Verify Java coding solution with escaped newlines and markdown fences extracts cleanly."""
    raw = """```json
{
  "confidence": 1.0,
  "answer": "import java.util.Arrays;\\n\\npublic class LargestElementFinder {\\n    public static int findLargest(int[] arr) {\\n        int max = arr[0];\\n        for (int i = 1; i < arr.length; i++) {\\n            if (arr[i] > max) max = arr[i];\\n        }\\n        return max;\\n    }\\n}",
  "reasoning": "Iterates through the array and tracks the maximum value."
}
```"""
    parsed = extract_and_parse_json(raw, question_type="CODING")
    assert parsed["parsed"] is True
    assert parsed["confidence"] == 1.0
    assert "public class LargestElementFinder" in parsed["answer"]
    assert "{" not in parsed["answer"][:5]  # Answer should NOT start with JSON brace
    assert "\\n" not in parsed["answer"]  # Escaped newlines should be decoded
    assert "\n" in parsed["answer"]  # Real newlines should be present
    assert "Iterates through the array" in parsed["reasoning"]


def test_extract_and_parse_json_unescaped_literal_newlines():
    """Verify JSON with literal unescaped newlines inside strings parses correctly with strict=False."""
    raw = """{
  "confidence": 1.0,
  "answer": "import numpy as np

def solve():
    arr = np.array([1, 2, 3])
    return arr.sum()",
  "reasoning": "Computes array sum."
}"""
    parsed = extract_and_parse_json(raw, question_type="CODING")
    assert parsed["parsed"] is True
    assert parsed["confidence"] == 1.0
    assert "import numpy as np" in parsed["answer"]
    assert "def solve():" in parsed["answer"]


def test_extract_and_parse_json_plain_code_fallback():
    """Verify plain code surrounded by markdown fences without JSON is handled gracefully."""
    raw = """```java
import java.util.Scanner;

public class Solution {
    public static void main(String[] args) {
        System.out.println("Hello");
    }
}
```"""
    parsed = extract_and_parse_json(raw, question_type="CODING")
    assert parsed["parsed"] is True
    assert "public class Solution" in parsed["answer"]
    assert parsed["confidence"] == 1.0
    assert "```" not in parsed["answer"]


def test_extract_and_parse_json_truncated_json():
    """Verify truncated JSON missing the closing brace is recovered via regex extraction."""
    raw = '{\n  "confidence": 1.0,\n  "answer": "def find_max(nums):\\n    return max(nums)'
    parsed = extract_and_parse_json(raw, question_type="CODING")
    assert parsed["parsed"] is True
    assert "def find_max(nums):" in parsed["answer"]
    assert parsed["confidence"] == 1.0



@pytest.mark.asyncio
async def test_run_single_model_reasoning_tokens_and_stop(runner: ModelRunner):
    """Test extracting reasoning tokens, visible tokens, and normal stop finish reason."""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"confidence": 0.98, "answer": "String", "reasoning": "String is immutable."}',
        "latency_ms": 320.5,
        "prompt_tokens": 45,
        "reasoning_tokens": 120,
        "visible_tokens": 35,
        "total_output_tokens": 155,
        "tokens_generated": 155,
        "tokens_per_second": 109.2,
        "finish_reason": "stop",
        "error": None,
    }

    with patch.object(runner.provider, "send_prompt", new_callable=AsyncMock, return_value=mock_send):
        res = await runner.run_single_model(
            model_id="google/gemma-4-e2b",
            question_text="Which of the following is NOT a primitive data type in Java?",
            question_type="MCQ",
            options=["int", "float", "String", "boolean"],
        )

        assert res.success is True
        assert res.model_id == "google/gemma-4-e2b"
        assert res.answer == "String"
        assert res.reasoning == "String is immutable."
        assert res.confidence == 0.98
        assert res.prompt_tokens == 45
        assert res.reasoning_tokens == 120
        assert res.visible_tokens == 35
        assert res.total_output_tokens == 155
        assert res.tokens_generated == 155
        assert res.finish_reason == "stop"
        assert res.failure_reason is None


@pytest.mark.asyncio
async def test_run_single_model_truncation_length_classification(runner: ModelRunner):
    """Test finish_reason = length maps to TRUNCATED_OUTPUT failure reason."""
    mock_truncated = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": "",  # Entire budget consumed by reasoning
        "latency_ms": 2500.0,
        "prompt_tokens": 40,
        "reasoning_tokens": 150,
        "visible_tokens": 0,
        "total_output_tokens": 150,
        "tokens_generated": 150,
        "tokens_per_second": 60.0,
        "finish_reason": "length",
        "error": None,
    }

    with patch.object(runner.provider, "send_prompt", new_callable=AsyncMock, return_value=mock_truncated):
        res = await runner.run_single_model(
            model_id="google/gemma-4-e2b",
            question_text="Arithmetic: 256 - (15 * 6) + 40",
            question_type="NUMERICAL",
        )

        assert res.success is False
        assert res.failure_reason == "TRUNCATED_OUTPUT"
        assert res.finish_reason == "length"
        assert res.prompt_tokens == 40
        assert res.reasoning_tokens == 150
        assert res.visible_tokens == 0
        assert res.total_output_tokens == 150


@pytest.mark.asyncio
async def test_send_prompt_no_per_prompt_health_check(runner: ModelRunner):
    """Verify send_prompt does not call check_connection on every prompt execution."""
    with patch.object(runner.provider, "check_connection", new_callable=AsyncMock) as mock_check, \
         patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
        
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

        await runner.provider.send_prompt("Hello")
        # Health check must NOT be invoked inside send_prompt
        assert mock_check.call_count == 0


@pytest.mark.asyncio
async def test_run_single_model_max_tokens_used(runner: ModelRunner):
    """Verify max_tokens_used is correctly attached to ModelExecutionResult based on question type."""
    mock_resp = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"confidence": 1.0, "answer": "final", "reasoning": "prevents inheritance"}',
        "latency_ms": 150.0,
        "prompt_tokens": 20,
        "reasoning_tokens": 10,
        "visible_tokens": 15,
        "total_output_tokens": 25,
        "finish_reason": "stop",
    }

    with patch.object(runner.provider, "send_prompt", new_callable=AsyncMock, return_value=mock_resp):
        # MCQ default budget is 350
        res_mcq = await runner.run_single_model("google/gemma-4-e2b", "Keyword for inheritance?", "MCQ")
        assert res_mcq.max_tokens_used == 350

        # SQL default budget is 500
        res_sql = await runner.run_single_model("google/gemma-4-e2b", "Select users", "SQL")
        assert res_sql.max_tokens_used == 500

        # Custom override
        res_custom = await runner.run_single_model("google/gemma-4-e2b", "Select users", "SQL", max_tokens=999)
        assert res_custom.max_tokens_used == 999


def test_detect_incomplete_code():
    """Verify detect_incomplete_code identifies unfinished braces, truncation comments, and unclosed blocks."""
    from app.services.prompt_templates import detect_incomplete_code

    # Complete Java program
    complete_java = "public class A { public static void main(String[] args) { System.out.println(1); } }"
    is_inc, reason = detect_incomplete_code(complete_java, "JAVA")
    assert is_inc is False
    assert reason is None

    # Incomplete Java program missing closing brace
    incomplete_java = "public class A { public static void main(String[] args) { System.out.println(1);"
    is_inc, reason = detect_incomplete_code(incomplete_java, "JAVA")
    assert is_inc is True
    assert "brace" in reason.lower()

    # Java program with placeholder comment
    placeholder_java = "public class A { public static void main(String[] args) { // rest of the code\n } }"
    is_inc, reason = detect_incomplete_code(placeholder_java, "JAVA")
    assert is_inc is True
    assert "placeholder" in reason.lower()

    # Complete Python code
    complete_py = "def solve():\n    return 42\n"
    is_inc, reason = detect_incomplete_code(complete_py, "PYTHON")
    assert is_inc is False

    # Incomplete Python code ending with dangling def
    incomplete_py = "def solve():\n    pass\n\ndef helper():"
    is_inc, reason = detect_incomplete_code(incomplete_py, "PYTHON")
    assert is_inc is True
    assert "prematurely" in reason.lower()

    # Truncated Python code ending on comment section '# 1' with unclosed try block
    truncated_section_py = (
        "import numpy as np\n"
        "import sys\n\n"
        "if __name__ == '__main__':\n"
        "    try:\n"
        "        input_line = sys.stdin.read().strip()\n"
        "        if not input_line:\n"
        "            exit()\n\n"
        "        data = np.array([float(x) for x in input_line.split()])\n\n"
        "        if data.size == 0:\n"
        "            exit()\n\n"
        "        # 1"
    )
    is_inc_trunc, reason_trunc = detect_incomplete_code(truncated_section_py, "PYTHON")
    assert is_inc_trunc is True
    assert reason_trunc is not None

    # Truncated Python code ending in mid-expression: "max_count = np."
    dangling_cases = [
        "max_count = np.",
        "result =",
        "value =",
        "np.",
        "function(",
        "array[",
        "if condition:",
        "for x in",
        "def function(",
    ]
    for expr in dangling_cases:
        is_inc_dangling, reason_dangling = detect_incomplete_code(expr, "PYTHON")
        assert is_inc_dangling is True, f"Failed to detect dangling expression: {expr}"
        assert reason_dangling is not None




