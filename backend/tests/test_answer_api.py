"""
ExamPilot — Direct Question Answering API Tests (POST /api/answer)
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient



def test_post_answer_mcq_success(client: TestClient):
    """Test solving an MCQ question with structured response."""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"confidence": 1.0, "answer": "String", "reasoning": "String is a class reference type, not a primitive type."}',
        "latency_ms": 1250.5,
        "tokens_generated": 45,
        "tokens_per_second": 36.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Which of the following is NOT a primitive data type in Java?",
            "options": ["int", "float", "String", "boolean"],
            "model_id": "google/gemma-4-e2b"
        })

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "String"
        assert "reference type" in data["explanation"]
        assert data["confidence"] == 1.0
        assert data["model_id"] == "google/gemma-4-e2b"
        assert data["latency_ms"] == 1250.5
        assert data["question_type"] == "MCQ"


def test_post_answer_numpy_coding_success(client: TestClient):
    """Test solving a Python NumPy coding question."""
    code_sol = "import numpy as np\n\narr = np.array([10, 20, 30, 40, 50])\nmean = np.mean(arr)\nprint(mean)"
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 0.98,
            "answer": code_sol,
            "reasoning": "Uses np.array to create the ndarray and np.mean to compute the arithmetic average.",
        }),
        "latency_ms": 1420.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write Python code using NumPy to calculate the mean of an array.",
        })

        assert response.status_code == 200
        data = response.json()
        assert "np.mean" in data["answer"]
        assert data["question_type"] == "CODING"
        assert data["confidence"] == 1.0


def test_post_answer_java_coding_json_success(client: TestClient):
    """Test solving a Java array coding question with JSON wrapped in markdown fences."""
    raw_llm_output = """```json
{
  "confidence": 1.0,
  "answer": "import java.util.Arrays;\\n\\npublic class LargestElementFinder {\\n    public static int findLargest(int[] arr) {\\n        if (arr == null || arr.length == 0) throw new IllegalArgumentException();\\n        int max = arr[0];\\n        for (int i = 1; i < arr.length; i++) {\\n            if (arr[i] > max) max = arr[i];\\n        }\\n        return max;\\n    }\\n}",
  "reasoning": "Iterates through array and updates maximum value."
}
```"""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": raw_llm_output,
        "latency_ms": 1500.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Java program to find the largest element in an integer array.",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "CODING"
        assert data["confidence"] == 1.0
        # Answer must be ONLY source code, never the raw JSON string
        assert not data["answer"].startswith("{")
        assert "public class LargestElementFinder" in data["answer"]
        assert "\\n" not in data["answer"]  # Escaped newlines decoded
        assert "\n" in data["answer"]
        assert data["explanation"] == ""


def test_post_answer_plain_code_fallback_success(client: TestClient):
    """Test solving a coding question when model returns plain markdown code without JSON."""
    raw_code = """```java
import java.util.Scanner;

public class Solution {
    public static void main(String[] args) {
        System.out.println("Hello World");
    }
}
```"""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": raw_code,
        "latency_ms": 1200.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Java program to print Hello World.",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "CODING"
        assert "public class Solution" in data["answer"]
        assert "```" not in data["answer"]
        assert data["confidence"] == 1.0



def test_post_answer_debugging_success(client: TestClient):
    """Test solving a debugging question."""
    fixed_code = "def divide(a, b):\n    if b == 0:\n        raise ValueError('Cannot divide by zero')\n    return a / b"
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 0.95,
            "answer": fixed_code,
            "reasoning": "Added explicit check for division by zero before performing division.",
        }),
        "latency_ms": 1100.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Find the error in this code: def divide(a, b): return a / b",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "DEBUGGING"
        assert "division by zero" in data["explanation"]




def test_post_answer_output_prediction_success(client: TestClient):
    """Test solving an output prediction question."""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"confidence": 1.0, "answer": "12", "reasoning": "x++ evaluates to 5 (then x becomes 6), and ++x increments to 7. 5 + 7 = 12."}',
        "latency_ms": 950.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "What is the output of this program?\nint x = 5;\nSystem.out.println(x++ + ++x);",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "12"
        assert data["question_type"] == "OUTPUT_PREDICTION"


def test_post_answer_sql_success(client: TestClient):
    """Test solving a SQL question."""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"confidence": 0.95, "answer": "SELECT name, salary FROM employees WHERE salary > 50000 ORDER BY salary DESC;", "reasoning": "Filters employees with salary > 50000 and sorts in descending order."}',
        "latency_ms": 890.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a SQL query to select all employees with salary over 50000 sorted descending.",
        })

        assert response.status_code == 200
        data = response.json()
        assert "SELECT" in data["answer"]
        assert data["question_type"] == "SQL"


def test_post_answer_privacy_cleaning(client: TestClient):
    """Test that private <think> tags from reasoning models are stripped and never exposed in answer or explanation."""
    mock_send = {
        "success": True,
        "model": "deepseek-r1-distill",
        "response": '<think>Internal confidential reasoning steps...</think>{"confidence": 1.0, "answer": "final", "reasoning": "<think>private thought</think>final keyword prevents inheritance and method overriding."}',
        "latency_ms": 1300.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Which keyword prevents inheritance in Java?",
            "options": ["static", "final", "abstract", "const"],
        })

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "final"
        assert "<think>" not in data["explanation"]
        assert "Internal confidential reasoning" not in data["explanation"]
        assert "prevents inheritance" in data["explanation"]


def test_post_answer_numerical_success(client: TestClient):
    """Test solving a numerical calculation question."""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"confidence": 1.0, "answer": "206", "reasoning": "15 * 6 = 90. 256 - 90 = 166. 166 + 40 = 206."}',
        "latency_ms": 980.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Evaluate 256 - (15 * 6) + 40.",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "206"
        assert data["confidence"] == 1.0
        assert data["question_type"] == "NUMERICAL"


def test_post_answer_empty_question_validation(client: TestClient):
    """Test submitting empty question text returns 422 or 400."""
    response = client.post("/api/answer", json={
        "question": "   ",
    })
    assert response.status_code in [400, 422]


def test_post_answer_connection_error(client: TestClient):
    """Test handling LM Studio connection error gracefully."""
    mock_send = {
        "success": False,
        "model": "google/gemma-4-e2b",
        "response": None,
        "error": "Cannot connect to LM Studio at http://localhost:1234/v1. Ensure the local server is started.",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "What is encapsulation?",
        })
        assert response.status_code == 503
        assert "LM Studio is unavailable" in response.json()["detail"]


def test_post_answer_speeds_problem_regression(client: TestClient):
    """Regression test for speeds over equal distances question without 'write code' keyword."""
    code_sol = (
        "import sys\n\n"
        "def solve():\n"
        "    line = sys.stdin.read().strip()\n"
        "    if not line: return\n"
        "    speeds = [float(x) for x in line.split()]\n"
        "    n = len(speeds)\n"
        "    harmonic_mean = n / sum(1.0 / s for s in speeds)\n"
        "    arithmetic_mean = sum(speeds) / n\n"
        "    print(f'{harmonic_mean:.2f}')\n"
        "    print(f'{arithmetic_mean:.2f}')\n\n"
        "if __name__ == '__main__':\n"
        "    solve()"
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 0.99,
            "answer": code_sol,
            "reasoning": "Computes harmonic mean for constant speed over equal distances and arithmetic mean for comparison.",
        }),
        "latency_ms": 1350.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Speeds over equal distances are given on one line. Find the constant speed giving the same total trip time rounded to 2 decimals. For comparison find the arithmetic average. Input one line of numbers.",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "CODING"
        assert data["confidence"] == 1.0
        assert data["answer"] != ""
        assert "harmonic_mean" in data["answer"] or "speeds" in data["answer"]
        assert data["explanation"] == ""


def test_post_answer_code_outside_json_recovery(client: TestClient):
    """Test recovering code when the model outputs empty answer field but puts code outside JSON."""
    raw_response = (
        '{\n'
        '  "confidence": 1.0,\n'
        '  "answer": "",\n'
        '  "reasoning": "Solution implementation for harmonic speed calculation."\n'
        '}\n'
        '```python\n'
        'speeds = list(map(float, input().split()))\n'
        'h_mean = len(speeds) / sum(1/s for s in speeds)\n'
        'a_mean = sum(speeds) / len(speeds)\n'
        'print(f"{h_mean:.2f}")\n'
        'print(f"{a_mean:.2f}")\n'
        '```'
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": raw_response,
        "latency_ms": 1100.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Speeds over equal distances are given on one line. Find the constant speed giving the same total trip time rounded to 2 decimals. For comparison find the arithmetic average. Input one line of numbers.",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "CODING"
        assert data["answer"] != ""
        assert "h_mean" in data["answer"]
        assert data["confidence"] == 1.0


def test_post_answer_empty_response_protection(client: TestClient):
    """Test that empty model response returns 502 rather than empty 200 AnswerResponse."""
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": "   ",
        "latency_ms": 500.0,
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Calculate 25 * 4 + 10.",
        })
        assert response.status_code == 502
        assert "empty answer" in response.json()["detail"].lower()


def test_post_answer_long_java_coding_complete_solution(client: TestClient):
    """Test solving a long Java coding question requesting 10 separate methods."""
    long_java_code = (
        "import java.util.Arrays;\n\n"
        "public class ArrayOperations {\n"
        "    public static void printArray(int[] arr) {\n"
        "        System.out.println(Arrays.toString(arr));\n"
        "    }\n"
        "    public static int findMax(int[] arr) {\n"
        "        int max = arr[0];\n"
        "        for (int x : arr) if (x > max) max = x;\n"
        "        return max;\n"
        "    }\n"
        "    public static int findMin(int[] arr) {\n"
        "        int min = arr[0];\n"
        "        for (int x : arr) if (x < min) min = x;\n"
        "        return min;\n"
        "    }\n"
        "    public static int calculateSum(int[] arr) {\n"
        "        int sum = 0;\n"
        "        for (int x : arr) sum += x;\n"
        "        return sum;\n"
        "    }\n"
        "    public static double calculateAverage(int[] arr) {\n"
        "        return (double) calculateSum(arr) / arr.length;\n"
        "    }\n"
        "    public static int findSecondLargest(int[] arr) {\n"
        "        int max = Integer.MIN_VALUE, second = Integer.MIN_VALUE;\n"
        "        for (int x : arr) {\n"
        "            if (x > max) { second = max; max = x; }\n"
        "            else if (x > second && x != max) second = x;\n"
        "        }\n"
        "        return second;\n"
        "    }\n"
        "    public static int countEven(int[] arr) {\n"
        "        int count = 0;\n"
        "        for (int x : arr) if (x % 2 == 0) count++;\n"
        "        return count;\n"
        "    }\n"
        "    public static int countOdd(int[] arr) {\n"
        "        return arr.length - countEven(arr);\n"
        "    }\n"
        "    public static void reverseArray(int[] arr) {\n"
        "        int i = 0, j = arr.length - 1;\n"
        "        while (i < j) { int t = arr[i]; arr[i] = arr[j]; arr[j] = t; i++; j--; }\n"
        "    }\n"
        "    public static void printReversed(int[] arr) {\n"
        "        reverseArray(arr);\n"
        "        printArray(arr);\n"
        "    }\n"
        "    public static void main(String[] args) {\n"
        "        int[] numbers = {12, 45, 7, 23, 56, 89, 34};\n"
        "        printArray(numbers);\n"
        "        System.out.println(findMax(numbers));\n"
        "        System.out.println(findMin(numbers));\n"
        "        System.out.println(calculateSum(numbers));\n"
        "        System.out.println(calculateAverage(numbers));\n"
        "        System.out.println(findSecondLargest(numbers));\n"
        "        System.out.println(countEven(numbers));\n"
        "        System.out.println(countOdd(numbers));\n"
        "        printReversed(numbers);\n"
        "    }\n"
        "}"
    )

    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": long_java_code,
            "reasoning": "Complete Java program implementing 10 distinct array operation methods and main method.",
        }),
        "latency_ms": 2100.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": (
                "Write a Java program to perform these operations on an integer array:\n"
                "1. Print the original array.\n"
                "2. Find the largest element.\n"
                "3. Find the smallest element.\n"
                "4. Calculate the sum.\n"
                "5. Calculate the average.\n"
                "6. Find the second largest element.\n"
                "7. Count even numbers.\n"
                "8. Count odd numbers.\n"
                "9. Reverse the array.\n"
                "10. Print the reversed array.\n"
                "Use separate methods for each operation."
            ),
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "CODING"
        assert data["confidence"] == 1.0
        code = data["answer"]
        assert "public class ArrayOperations" in code
        assert "reverseArray" in code
        assert "printReversed" in code
        assert code.strip().endswith("}")


def test_post_answer_truncated_python_code_rejection(client: TestClient):
    """Verify that an incomplete Python response ending at '# 1' is rejected with HTTP 502, not returned as complete code."""
    truncated_python = (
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
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": truncated_python,
            "reasoning": "Incomplete response",
        }),
        "latency_ms": 1500.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a complete Python program using import numpy as np to compute statistics.",
        })

        assert response.status_code == 502
        data = response.json()
        assert "incomplete coding solution" in data["detail"].lower()


def test_post_answer_dangling_expression_rejection(client: TestClient):
    """Verify that a Python response ending with 'max_count = np.' is rejected with HTTP 502."""
    dangling_code = (
        "import numpy as np\n"
        "import sys\n\n"
        "data = [1, 2, 2, 3]\n"
        "max_count = np."
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": dangling_code,
            "reasoning": "Dangling computation",
        }),
        "latency_ms": 1100.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program using import numpy as np to calculate modes.",
        })

        assert response.status_code == 502
        data = response.json()
        assert "incomplete coding solution" in data["detail"].lower()


def test_post_answer_complete_iqr_python_preservation(client: TestClient):
    """Verify that a complete IQR Python answer with unescaped quotes in raw JSON preserves all lines and ending."""
    iqr_code = (
        "import numpy as np\n\n"
        "data_line = input()\n"
        "data = [int(x) for x in data_line.split()]\n\n"
        "if not data:\n"
        '    print("No data provided.")\n'
        "else:\n"
        "    data_array = np.array(data)\n\n"
        "    Q1 = np.percentile(data_array, 25)\n"
        "    Q3 = np.percentile(data_array, 75)\n"
        "    W = Q3 - Q1\n\n"
        "    lower_bound = Q1 - 1.5 * W\n"
        "    upper_bound = Q3 + 1.5 * W\n\n"
        "    unusual_count = 0\n"
        "    normal_count = 0\n\n"
        "    for x in data_array:\n"
        "        if (x < lower_bound) or (x > upper_bound):\n"
        "            unusual_count += 1\n"
        "        else:\n"
        "            normal_count += 1\n\n"
        '    print(f"Unusual values: {unusual_count}")\n'
        '    print(f"Normal values: {normal_count}")'
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": iqr_code,
            "reasoning": "Standard IQR calculation with 1.5 multiplier.",
        }),
        "latency_ms": 1200.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a complete Python program using NumPy to calculate the Interquartile Range (IQR).",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == iqr_code
        assert data["answer"].endswith('print(f"Normal values: {normal_count}")')


def test_detect_incomplete_code_trailing_hash():
    """Test A: Verify that code ending on '#' is detected as incomplete."""
    from app.services.prompt_templates import detect_incomplete_code

    code_hash = (
        'input_line = "101, 102, 103, 104, 105, 106, 107, 108, 109, 110"\n'
        "ticket_numbers = [int(x.strip()) for x in input_line.split(',')]\n\n"
        "#"
    )
    is_inc, reason = detect_incomplete_code(code_hash, "PYTHON")
    assert is_inc is True
    assert "terminates prematurely" in reason.lower()


def test_post_answer_rejects_code_ending_at_hash(client: TestClient):
    """Test A2: Verify that API rejects with 502 when model output ends at '#'."""
    incomplete_hash_code = (
        'input_line = "101, 102, 103, 104, 105, 106, 107, 108, 109, 110"\n'
        "ticket_numbers = [int(x.strip()) for x in input_line.split(',')]\n\n"
        "#"
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": incomplete_hash_code,
            "reasoning": "Incomplete code ending at hash",
        }),
        "latency_ms": 1100.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Input: one line of space-separated numbers. Write Python code to find unusual values.",
        })

        assert response.status_code == 502
        data = response.json()
        assert "incomplete coding solution" in data["detail"].lower()


def test_coding_prompt_enforces_space_separated_stdin():
    """Test B & C: Verify coding system instructions enforce dynamic standard input and complete execution."""
    from app.services.prompt_templates import SystemPrompts, build_coding_prompt

    question = "Input: one line of space-separated numbers. Compute outliers."
    user_prompt = build_coding_prompt(question)
    sys_prompt = SystemPrompts.CODING

    assert "Read input dynamically" in sys_prompt
    assert "Never hardcode sample input" in sys_prompt
    assert "complete executable source code" in sys_prompt.lower()
    assert question in user_prompt


def test_post_answer_iqr_complete_algorithm_components(client: TestClient):
    """Test D: Verify complete IQR solution includes NumPy, space-separated reading, IQR percentiles, bounds, counts, and output."""
    complete_iqr_code = (
        "import numpy as np\n"
        "import sys\n\n"
        "def main():\n"
        "    input_line = sys.stdin.read().strip()\n"
        "    if not input_line:\n"
        '        print("Unusual values: 0")\n'
        '        print("Normal values: 0")\n'
        "        return\n\n"
        "    data = np.array([int(x) for x in input_line.split()])\n"
        "    Q1 = np.percentile(data, 25)\n"
        "    Q3 = np.percentile(data, 75)\n"
        "    IQR = Q3 - Q1\n"
        "    lower_bound = Q1 - 1.5 * IQR\n"
        "    upper_bound = Q3 + 1.5 * IQR\n\n"
        "    unusual_count = np.sum((data < lower_bound) | (data > upper_bound))\n"
        "    normal_count = len(data) - unusual_count\n\n"
        '    print(f"Unusual values: {unusual_count}")\n'
        '    print(f"Normal values: {normal_count}")\n\n'
        'if __name__ == "__main__":\n'
        "    main()"
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": complete_iqr_code,
            "reasoning": "Complete vectorized IQR implementation with NumPy.",
        }),
        "latency_ms": 1300.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Input: one line of space-separated numbers. Write NumPy program to calculate IQR and count unusual/normal values.",
        })

        assert response.status_code == 200
        ans = response.json()["answer"]

        # Component verification
        assert "import numpy" in ans
        assert "input_line" in ans or "sys.stdin" in ans or "input()" in ans
        assert "split()" in ans  # whitespace/space separation
        assert "percentile" in ans and "25" in ans and "75" in ans
        assert "IQR" in ans or "Q3 - Q1" in ans
        assert "1.5 *" in ans or "1.5*" in ans
        assert "unusual_count" in ans
        assert "normal_count" in ans
        assert "Unusual values:" in ans
        assert "Normal values:" in ans
        assert ans.endswith('main()') or ans.endswith('print(f"Normal values: {normal_count}")')


def test_post_answer_coding_strips_comments_and_clears_reasoning(client: TestClient):
    """Verify that comments generated in a CODING response are stripped and reasoning is empty."""
    code_with_comments = (
        "import sys\n"
        "import numpy as np\n\n"
        "# Read the single line of space-separated ticket numbers\n"
        "input_line = sys.stdin.read().strip()\n"
        "if not input_line:\n"
        '    print("Unusual values: 0")\n'
        '    print("Normal values: 0")\n'
        "    sys.exit(0)\n\n"
        "# Calculate Q1 and Q3\n"
        "data = np.array(list(map(float, input_line.split())))\n"
        "Q1 = np.percentile(data, 25)\n"
        "Q3 = np.percentile(data, 75)\n"
        "W = Q3 - Q1\n\n"
        "# Define the outlier fences\n"
        "lower_bound = Q1 - 1.5 * W\n"
        "upper_bound = Q3 + 1.5 * W\n\n"
        "# Determine unusual values\n"
        "unusual_count = np.sum((data < lower_bound) | (data > upper_bound))\n"
        "normal_count = len(data) - unusual_count\n\n"
        'print(f"Unusual values: {unusual_count}")\n'
        'print(f"Normal values: {normal_count}")'
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": code_with_comments,
            "reasoning": "Unwanted explanation text",
        }),
        "latency_ms": 1100.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program using import numpy as np to calculate IQR.",
        })

        assert response.status_code == 200
        data = response.json()
        ans = data["answer"]
        # Must not contain comment lines
        assert "# Read the single line" not in ans
        assert "# Calculate Q1" not in ans
        assert "# Define the outlier fences" not in ans
        # Must retain complete logic
        assert "import numpy as np" in ans
        assert "Q1 = np.percentile(data, 25)" in ans
        assert 'print(f"Normal values: {normal_count}")' in ans
        # Reasoning must be empty for CODING
        assert data["explanation"] == ""


def test_detect_incomplete_code_trailing_is_keyword():
    """Verify that Python code ending with trailing 'is' keyword is detected as incomplete."""
    from app.services.prompt_templates import detect_incomplete_code

    code_trailing_is = (
        "import numpy as np\n"
        "data = np.array([101, 102, 103])\n"
        "lower_bound = 50\n"
        "    is"
    )
    is_inc, reason = detect_incomplete_code(code_trailing_is, "PYTHON")
    assert is_inc is True
    assert "Syntax error" in reason or "trailing keyword" in reason or "terminates prematurely" in reason


def test_post_answer_rejects_code_ending_at_dangling_is(client: TestClient):
    """Verify API returns 502 when model generates code ending at 'is' after all attempts fail."""
    incomplete_code = (
        "import numpy as np\n"
        "data = np.array([101, 102, 103])\n"
        "    is"
    )
    mock_send = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({
            "confidence": 1.0,
            "answer": incomplete_code,
            "reasoning": "",
        }),
        "latency_ms": 1000.0,
        "finish_reason": "stop",
    }

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", new_callable=AsyncMock, return_value=mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program using NumPy to find outliers.",
        })

        assert response.status_code == 502
        data = response.json()
        assert "incomplete coding solution" in data["detail"].lower()


# ==============================================================================
# RETRY LOGIC TESTS (A, B, C, D, E)
# ==============================================================================

def test_post_answer_coding_retry_success_after_first_incomplete(client: TestClient):
    """Test A: First generation incomplete -> second generation complete -> HTTP 200."""
    incomplete_code = 'import numpy as np\nprint(f"{unusual_count} {normal_count")'
    complete_code = (
        "import numpy as np\n"
        "import sys\n"
        "data = np.array(list(map(float, sys.stdin.read().split())))\n"
        "Q1 = np.percentile(data, 25)\n"
        "Q3 = np.percentile(data, 75)\n"
        "W = Q3 - Q1\n"
        "unusual = np.sum((data < Q1 - 1.5 * W) | (data > Q3 + 1.5 * W))\n"
        "normal = len(data) - unusual\n"
        'print(f"Unusual values: {unusual}")\n'
        'print(f"Normal values: {normal}")'
    )

    mock_resp_1 = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({"confidence": 1.0, "answer": incomplete_code, "reasoning": ""}),
        "latency_ms": 900.0,
        "finish_reason": "stop",
        "tokens_used": 150,
    }
    mock_resp_2 = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({"confidence": 1.0, "answer": complete_code, "reasoning": ""}),
        "latency_ms": 1100.0,
        "finish_reason": "stop",
        "tokens_used": 250,
    }

    mock_send = AsyncMock(side_effect=[mock_resp_1, mock_resp_2])
    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program using import numpy as np to compute unusual values from space-separated input.",
        })

        assert response.status_code == 200
        assert mock_send.call_count == 2
        data = response.json()
        assert data["question_type"] == "CODING"
        assert "import numpy as np" in data["answer"]
        assert 'print(f"Normal values: {normal}")' in data["answer"]
        assert data["explanation"] == ""


def test_post_answer_coding_retry_failure_after_both_incomplete(client: TestClient):
    """Test B: First generation incomplete -> second generation incomplete -> HTTP 502."""
    incomplete_code_1 = 'import numpy as np\n    is'
    incomplete_code_2 = 'import numpy as np\nprint(f"{unusual_count} {normal_count")'

    mock_resp_1 = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({"confidence": 1.0, "answer": incomplete_code_1, "reasoning": ""}),
        "latency_ms": 800.0,
        "finish_reason": "stop",
        "tokens_used": 100,
    }
    mock_resp_2 = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({"confidence": 1.0, "answer": incomplete_code_2, "reasoning": ""}),
        "latency_ms": 850.0,
        "finish_reason": "stop",
        "tokens_used": 110,
    }

    mock_send = AsyncMock(side_effect=[mock_resp_1, mock_resp_2])
    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program to find IQR outliers.",
        })

        assert response.status_code == 502
        assert mock_send.call_count == 2
        data = response.json()
        assert "incomplete coding solution" in data["detail"].lower()


def test_post_answer_coding_no_retry_when_first_complete(client: TestClient):
    """Test C: First generation complete -> no retry (1 attempt) -> HTTP 200."""
    complete_code = (
        "import sys\n"
        "import numpy as np\n"
        "nums = [float(x) for x in sys.stdin.read().split()]\n"
        "print(len(nums))"
    )
    mock_resp = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({"confidence": 1.0, "answer": complete_code, "reasoning": ""}),
        "latency_ms": 950.0,
        "finish_reason": "stop",
        "tokens_used": 120,
    }

    mock_send = AsyncMock(return_value=mock_resp)
    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program to count numbers from stdin.",
        })

        assert response.status_code == 200
        assert mock_send.call_count == 1
        data = response.json()
        assert "print(len(nums))" in data["answer"]


def test_build_coding_retry_prompt_preserves_language():
    """Test D: Retry prompt must preserve the original programming language."""
    from app.services.prompt_templates import build_coding_retry_prompt

    java_q = "Write a Java program to reverse a singly linked list using ListNode class."
    java_retry = build_coding_retry_prompt(java_q)
    assert "Target Language: Java" in java_retry
    assert "Problem Statement:" in java_retry
    assert "reverse a singly linked list" in java_retry

    py_q = "Write a Python script using NumPy to simulate a random walk."
    py_retry = build_coding_retry_prompt(py_q)
    assert "Target Language: Python" in py_retry
    assert "simulate a random walk" in py_retry


def test_build_coding_retry_prompt_preserves_io_requirements():
    """Test E: Retry prompt must preserve the original input/output requirements."""
    from app.services.prompt_templates import build_coding_retry_prompt

    q_text = (
        "Input: one line of space-separated daily support-ticket numbers. "
        "Calculate Q1, Q3, and W = Q3 - Q1. Print the number of unusual values and normal values."
    )
    retry_prompt = build_coding_retry_prompt(q_text)

    assert "Problem Statement:\n" + q_text in retry_prompt
    assert "space-separated daily support-ticket numbers" in retry_prompt
    assert "Read input dynamically" in retry_prompt
    assert "Keep it concise" in retry_prompt
    assert "Do not add comments" in retry_prompt
    assert "explanations" in retry_prompt


# ==============================================================================
# PLAIN TEXT CODING PIPELINE & SCHEMA TESTS (1 - 10)
# ==============================================================================

def test_coding_request_does_not_include_response_format(client: TestClient):
    """Test 1: CODING request to LM Studio does NOT include response_format / json_schema."""
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": "import numpy as np\nprint(np.sum([1, 2, 3]))",
        "latency_ms": 300.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program using NumPy to sum an array.",
        })

        assert response.status_code == 200
        assert mock_send.call_count == 1
        # Inspect response_format argument passed to send_prompt
        call_kwargs = mock_send.call_args.kwargs
        assert call_kwargs.get("response_format") is None


def test_coding_request_does_not_call_extract_and_parse_json(client: TestClient):
    """Test 2: CODING request does NOT call extract_and_parse_json()."""
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": "import sys\nprint(sys.stdin.read())",
        "latency_ms": 250.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send), \
         patch("app.services.prompt_templates.extract_and_parse_json") as mock_extract:
        response = client.post("/api/answer", json={
            "question": "Write a Python program to echo stdin.",
        })

        assert response.status_code == 200
        assert mock_extract.call_count == 0


def test_plain_lm_studio_coding_response_extracted_correctly(client: TestClient):
    """Test 3: Plain LM Studio text response is extracted accurately without JSON decoding."""
    raw_plain_text = (
        "import sys\n"
        "import numpy as np\n\n"
        "data = sys.stdin.read().split()\n"
        "if data:\n"
        "    numbers = np.array(data, dtype=int)\n"
        "    print(np.sum(numbers))\n"
    )
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": raw_plain_text,
        "latency_ms": 400.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python program using NumPy to read numbers and print sum.",
        })

        assert response.status_code == 200
        data = response.json()
        assert data["question_type"] == "CODING"
        assert "import numpy as np" in data["answer"]
        assert "print(np.sum(numbers))" in data["answer"]
        assert data["explanation"] == ""
        assert data["confidence"] == 1.0


def test_python_code_containing_double_quotes_preserved(client: TestClient):
    """Test 4: Python code containing double quotes and f-strings is preserved completely."""
    raw_code = (
        "import numpy as np\n"
        'msg = f"Sum is: {np.sum([1, 2, 3])}"\n'
        'pattern = r"^[0-9]+$"\n'
        'print(f"Result: \\"{msg}\\"")'
    )
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": raw_code,
        "latency_ms": 350.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Python script that outputs formatted text with quotes.",
        })

        assert response.status_code == 200
        data = response.json()
        assert 'msg = f"Sum is: {np.sum([1, 2, 3])}"' in data["answer"]
        assert 'pattern = r"^[0-9]+$"' in data["answer"]


def test_java_code_containing_strings_preserved(client: TestClient):
    """Test 5: Java code containing strings and quotes is preserved without escaping issues."""
    raw_java = (
        "import java.util.Scanner;\n\n"
        "public class Solution {\n"
        "    public static void main(String[] args) {\n"
        "        Scanner sc = new Scanner(System.in);\n"
        '        System.out.println("Enter name: \\"Guest\\"");\n'
        "    }\n"
        "}"
    )
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": raw_java,
        "latency_ms": 500.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write a Java class Solution that prints a greeting.",
        })

        assert response.status_code == 200
        data = response.json()
        assert 'System.out.println("Enter name: \\"Guest\\"");' in data["answer"]
        assert "public class Solution" in data["answer"]


def test_markdown_fences_removed_if_present(client: TestClient):
    """Test 6: Markdown fences (```python ... ```) are removed cleanly when returned."""
    fenced_code = "```python\nimport numpy as np\nprint(np.sum([4, 5, 6]))\n```"
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": fenced_code,
        "latency_ms": 300.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write Python program to sum [4, 5, 6].",
        })

        assert response.status_code == 200
        data = response.json()
        assert "```" not in data["answer"]
        assert "import numpy as np" in data["answer"]
        assert "print(np.sum([4, 5, 6]))" in data["answer"]


def test_incomplete_plain_text_code_rejected(client: TestClient):
    """Test 7: Incomplete plain text code is detected and rejected."""
    incomplete_plain = "import numpy as np\nprint(f\"{unusual_count} {normal_count\")"
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": incomplete_plain,
        "latency_ms": 300.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        response = client.post("/api/answer", json={
            "question": "Write Python code using NumPy to calculate IQR outliers.",
        })

        assert response.status_code == 502
        data = response.json()
        assert "incomplete coding solution" in data["detail"].lower()


def test_existing_non_coding_json_schema_behavior_unchanged(client: TestClient):
    """Test 10: Existing non-CODING question types (MCQ, THEORY, SQL, NUMERICAL, DEBUGGING) retain JSON schema."""
    mock_send = AsyncMock(return_value={
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": json.dumps({"confidence": 1.0, "answer": "B", "reasoning": "Option B is correct."}),
        "latency_ms": 200.0,
        "finish_reason": "stop",
    })

    with patch("app.services.llm_service.LMStudioProvider.send_prompt", mock_send):
        # 1. Test MCQ retains response_format
        response = client.post("/api/answer", json={
            "question": "Which sorting algorithm is O(n log n) in the worst case?",
            "options": ["QuickSort", "MergeSort", "BubbleSort", "InsertionSort"],
        })
        assert response.status_code == 200
        call_kwargs = mock_send.call_args.kwargs
        assert call_kwargs.get("response_format") is not None
        assert call_kwargs["response_format"]["type"] == "json_schema"

        # 2. Test THEORY retains response_format
        mock_send.return_value["response"] = json.dumps({
            "confidence": 0.95,
            "answer": "Polymorphism allows objects of different classes to be treated as objects of a common superclass.",
            "reasoning": "Key OOP principle.",
        })
        response = client.post("/api/answer", json={
            "question": "Explain the concept of polymorphism in object-oriented programming.",
        })
        assert response.status_code == 200
        call_kwargs = mock_send.call_args.kwargs
        assert call_kwargs.get("response_format") is not None
        assert call_kwargs["response_format"]["type"] == "json_schema"


# ==============================================================================
# CODING REQUIREMENT-COVERAGE REGRESSION TESTS (1 - 5)
# ==============================================================================

SPEED_QUESTION = (
    "Speeds over equal distances are given on one line. "
    "Find the constant speed giving the same total trip time rounded to 2 decimals. "
    "For comparison find the arithmetic average. "
    "Input: one line of numbers."
)

def test_requirement_coverage_complete_harmonic_and_arithmetic_passes():
    """Test 1: Complete harmonic + arithmetic solution -> passes validation."""
    from app.services.prompt_templates import validate_coding_requirements_coverage

    code = (
        "import sys\n"
        "import numpy as np\n\n"
        "speeds = np.array([float(x) for x in sys.stdin.read().split()])\n"
        "if len(speeds) > 0:\n"
        "    constant_speed = len(speeds) / np.sum(1.0 / speeds)\n"
        "    arithmetic_avg = np.mean(speeds)\n"
        '    print(f"{constant_speed:.2f}")\n'
        '    print(f"{arithmetic_avg:.2f}")\n'
    )
    ok, reason = validate_coding_requirements_coverage(code, SPEED_QUESTION, "Python")
    assert ok is True
    assert reason is None


def test_requirement_coverage_harmonic_only_fails():
    """Test 2: Harmonic only (missing arithmetic average) -> fails validation."""
    from app.services.prompt_templates import validate_coding_requirements_coverage

    code = (
        "import sys\n"
        "import numpy as np\n\n"
        "speeds = np.array([float(x) for x in sys.stdin.read().split()])\n"
        "if len(speeds) > 0:\n"
        "    constant_speed = len(speeds) / np.sum(1.0 / speeds)\n"
        '    print(f"{constant_speed:.2f}")\n'
    )
    ok, reason = validate_coding_requirements_coverage(code, SPEED_QUESTION, "Python")
    assert ok is False
    assert "arithmetic average" in reason.lower()


def test_requirement_coverage_arithmetic_only_fails():
    """Test 3: Arithmetic only (missing harmonic / constant speed) -> fails validation."""
    from app.services.prompt_templates import validate_coding_requirements_coverage

    code = (
        "import sys\n"
        "import numpy as np\n\n"
        "speeds = np.array([float(x) for x in sys.stdin.read().split()])\n"
        "if len(speeds) > 0:\n"
        "    arithmetic_avg = np.mean(speeds)\n"
        '    print(f"{arithmetic_avg:.2f}")\n'
    )
    ok, reason = validate_coding_requirements_coverage(code, SPEED_QUESTION, "Python")
    assert ok is False
    assert "constant speed" in reason.lower() or "harmonic" in reason.lower()


def test_requirement_coverage_both_calculated_one_printed_fails():
    """Test 4: Both calculations present but only one printed -> fails validation."""
    from app.services.prompt_templates import validate_coding_requirements_coverage

    code = (
        "import sys\n"
        "import numpy as np\n\n"
        "speeds = np.array([float(x) for x in sys.stdin.read().split()])\n"
        "if len(speeds) > 0:\n"
        "    constant_speed = len(speeds) / np.sum(1.0 / speeds)\n"
        "    arithmetic_avg = np.mean(speeds)\n"
        '    print(f"{constant_speed:.2f}")\n'
    )
    ok, reason = validate_coding_requirements_coverage(code, SPEED_QUESTION, "Python")
    assert ok is False
    assert "both" in reason.lower() or "one result" in reason.lower()


def test_requirement_coverage_different_variable_names_passes():
    """Test 5: Complete solution with non-standard variable names -> passes validation."""
    from app.services.prompt_templates import validate_coding_requirements_coverage

    code = (
        "import sys\n\n"
        "data = [float(x) for x in sys.stdin.read().split()]\n"
        "n = len(data)\n"
        "if n > 0:\n"
        "    inv_s = sum(1.0 / v for v in data)\n"
        "    ans_a = n / inv_s\n"
        "    ans_b = sum(data) / n\n"
        '    print(f"{ans_a:.2f} {ans_b:.2f}")\n'
    )
    ok, reason = validate_coding_requirements_coverage(code, SPEED_QUESTION, "Python")
    assert ok is True
    assert reason is None










