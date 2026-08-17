"""
ExamPilot — Question Intelligence Engine Unit Tests
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from app.services.question_intelligence import QuestionClassifier


@pytest.fixture
def classifier():
    return QuestionClassifier()


def test_classify_mcq_with_options(classifier: QuestionClassifier):
    """Questions with explicit options list should be classified as MCQ."""
    res = classifier.classify_deterministic(
        question_text="Which of the following is NOT a primitive data type in Java?",
        options=["int", "float", "String", "boolean"],
    )
    assert res is not None
    assert res.type == "MCQ"
    assert res.expected_answer_type == "single_choice"
    assert res.topic == "Data Types & Variables"
    assert res.confidence >= 0.9


def test_classify_mcq_inline_markers(classifier: QuestionClassifier):
    """Questions with inline A) B) C) markers should be recognized as MCQ."""
    text = (
        "What is the output of the program?\n"
        "A) 10\n"
        "B) 20\n"
        "C) Compilation Error\n"
        "D) Runtime Exception"
    )
    res = classifier.classify_deterministic(question_text=text)
    assert res is not None
    assert res.type == "MCQ"
    assert res.expected_answer_type == "single_choice"


def test_classify_sql_query(classifier: QuestionClassifier):
    """Questions asking for SQL syntax or containing SQL clauses should be classified as SQL."""
    res = classifier.classify_deterministic(
        question_text="Write a SQL query to SELECT student_name, grade FROM students INNER JOIN grades ON students.id = grades.student_id WHERE score > 80;"
    )
    assert res is not None
    assert res.type == "SQL"
    assert res.expected_answer_type == "sql_query"
    assert res.topic == "Database & SQL"


def test_classify_coding_problem(classifier: QuestionClassifier):
    """Questions asking for algorithm implementation or functions should be classified as CODING."""
    res = classifier.classify_deterministic(
        question_text="Implement a function in Python: def reverse_linked_list(head): that reverses a singly linked list in O(n) time complexity."
    )
    assert res is not None
    assert res.type == "CODING"
    assert res.expected_answer_type == "code_snippet"


def test_classify_numpy_sde_simulation(classifier: QuestionClassifier):
    """Questions involving NumPy, SDEs, or stochastic simulation should be classified as CODING."""
    res1 = classifier.classify_deterministic(
        question_text="Write Python code using NumPy to simulate a Geometric Brownian Motion path."
    )
    assert res1 is not None
    assert res1.type == "CODING"
    assert res1.topic == "Scientific Computing & Statistics"

    res2 = classifier.classify_deterministic(
        question_text="Using NumPy, solve this SDE dX_t = theta * (mu - X_t) dt + sigma dW_t using Euler-Maruyama."
    )
    assert res2 is not None
    assert res2.type == "CODING"
    assert res2.topic == "Scientific Computing & Statistics"


def test_classify_debugging_question(classifier: QuestionClassifier):
    """Questions asking to find errors or fix bugs should be classified as DEBUGGING."""
    res = classifier.classify_deterministic(
        question_text="Find the error in this code: def divide(a, b): return a / b without zero check."
    )
    assert res is not None
    assert res.type == "DEBUGGING"
    assert res.expected_answer_type == "code_snippet"


def test_classify_output_prediction_question(classifier: QuestionClassifier):
    """Questions asking to predict runtime output without MCQ choices should be classified as OUTPUT_PREDICTION."""
    res = classifier.classify_deterministic(
        question_text="What is the output of this program?\nint x = 5;\nSystem.out.println(x++ + ++x);"
    )
    assert res is not None
    assert res.type == "OUTPUT_PREDICTION"
    assert res.expected_answer_type == "exact_output"


def test_classify_java_cpp_js_coding(classifier: QuestionClassifier):
    """Detect Java, C++, and JavaScript code-writing and constructs."""
    res_java = classifier.classify_deterministic(
        question_text="Implement this algorithm in Java with a public static void main method."
    )
    assert res_java is not None
    assert res_java.type == "CODING"

    res_cpp = classifier.classify_deterministic(
        question_text="#include <stdio.h>\n#include <vector>\nWrite C++ code to find the median in a stream."
    )
    assert res_cpp is not None
    assert res_cpp.type == "CODING"

    res_js = classifier.classify_deterministic(
        question_text="Write a JavaScript program using console.log to debounce an API call."
    )
    assert res_js is not None
    assert res_js.type == "CODING"


def test_classify_pandas_scipy(classifier: QuestionClassifier):
    """Detect pandas and SciPy question patterns."""
    res_pandas = classifier.classify_deterministic(
        question_text="import pandas as pd\nWrite a function to calculate rolling 7-day volatility."
    )
    assert res_pandas is not None
    assert res_pandas.type == "CODING"

    res_scipy = classifier.classify_deterministic(
        question_text="from scipy.integrate import odeint\nWrite Python code to solve the Lorenz attractor system."
    )
    assert res_scipy is not None
    assert res_scipy.type == "CODING"


def test_classify_numerical_question(classifier: QuestionClassifier):
    """Questions involving arithmetic evaluations should be classified as NUMERICAL."""
    res = classifier.classify_deterministic(
        question_text="Calculate the total memory needed if 1024 threads allocate 2MB each."
    )
    assert res is not None
    assert res.type == "NUMERICAL"
    assert res.expected_answer_type == "numeric_value"


def test_classify_theory_question(classifier: QuestionClassifier):
    """Conceptual definitions and explanations should be classified as THEORY."""
    res = classifier.classify_deterministic(
        question_text="Explain the difference between method overloading and method overriding in Java with examples."
    )
    assert res is not None
    assert res.type == "THEORY"
    assert res.expected_answer_type == "explanation"
    assert res.topic == "Object-Oriented Programming"


def test_classify_speeds_problem_without_write_code_keyword(classifier: QuestionClassifier):
    """Competitive programming problem without explicit 'write code' keywords should be classified as CODING."""
    text = (
        "Speeds over equal distances are given on one line. "
        "Find the constant speed giving the same total trip time rounded to 2 decimals. "
        "For comparison find the arithmetic average. Input one line of numbers."
    )
    res = classifier.classify_deterministic(question_text=text)
    assert res is not None
    assert res.type == "CODING"
    assert res.expected_answer_type == "code_snippet"


def test_classify_speeds_problem_with_subtask_bullets(classifier: QuestionClassifier):
    """Programming question with subtasks a. and b. must be CODING, not MCQ."""
    text = (
        "A programming question asks for a solution involving speeds over equal distances:\n"
        "a. finding the single constant speed giving the same total trip time, rounded to 2 decimals\n"
        "b. calculating the ordinary arithmetic average of the speeds, rounded to 2 decimals\n"
        "input: one line of numbers"
    )
    res = classifier.classify_deterministic(question_text=text)
    assert res is not None
    assert res.type == "CODING"


def test_classify_pure_numerical_calculations(classifier: QuestionClassifier):
    """Pure arithmetic expressions and questions without I/O specifications should be NUMERICAL."""
    res1 = classifier.classify_deterministic(question_text="Calculate 25 × 4 + 10.")
    assert res1 is not None
    assert res1.type == "NUMERICAL"
    assert res1.expected_answer_type == "numeric_value"

    res2 = classifier.classify_deterministic(question_text="Evaluate 25 * 4 + 10.")
    assert res2 is not None
    assert res2.type == "NUMERICAL"


def test_detect_programming_language_helper():
    """Verify detect_programming_language correctly identifies target languages."""
    from app.services.question_intelligence import detect_programming_language

    assert detect_programming_language("Write a Java program to find max element in array") == "Java"
    assert detect_programming_language("Write Python code using NumPy to calculate eigenvalues") == "Python"
    assert detect_programming_language("Write C++ code using std::vector to sort numbers") == "C++"
    assert detect_programming_language("Write a C program with printf to reverse string") == "C"
    assert detect_programming_language("Write JavaScript code using console.log to debounce") == "JavaScript"
    assert detect_programming_language("Write a SQL query to SELECT name FROM users") == "SQL"
    assert detect_programming_language("Find the constant speed giving the same total trip time") is None


@pytest.mark.asyncio
async def test_classify_async_llm_fallback(classifier: QuestionClassifier):
    """When deterministic rules are ambiguous, LLM fallback is queried."""
    mock_llm_response = {
        "success": True,
        "model": "google/gemma-4-e2b",
        "response": '{"type": "CODING", "topic": "Algorithms", "difficulty": "hard", "expected_answer_type": "code_snippet"}',
        "latency_ms": 120,
    }

    with patch.object(classifier.provider, "send_prompt", new_callable=AsyncMock, return_value=mock_llm_response):
        res = await classifier.classify(question_text="Short text", use_llm_fallback=True)
        assert res.type == "CODING"
        assert res.classified_by == "llm_fallback"
        assert res.topic == "Algorithms"


def test_classify_exact_numpy_average_speed_regression(classifier: QuestionClassifier):
    """Verify the exact Average Speed equal-distances prompt with (a)/(b) subparts is classified as CODING."""
    from app.services.question_intelligence import detect_programming_language
    text = (
        "Write a Python program using import numpy as np.\n\n"
        "Speeds over equal-distance stretches are given on one line, all positive.\n\n"
        "The program must:\n"
        "(a) Calculate the single constant speed that gives the same total trip time. Round the result to 2 decimal places.\n"
        "(b) Calculate the ordinary arithmetic average of the speeds for comparison. Round it to 2 decimal places.\n\n"
        "Simply averaging the speeds is NOT correct for part (a).\n\n"
        "Input: one line of space-separated numbers.\n\n"
        "Provide complete executable Python code.\n"
        "Do not add comments or explanations."
    )
    res = classifier.classify_deterministic(question_text=text)
    assert res is not None
    assert res.type == "CODING"
    assert res.expected_answer_type == "code_snippet"
    assert detect_programming_language(text) == "Python"


def test_classify_genuine_mcq_with_abcd_options(classifier: QuestionClassifier):
    """Verify genuine multiple-choice question with A) B) C) D) is classified as MCQ."""
    text = (
        "What is the output of the following Java code?\n"
        "A) 10\n"
        "B) 20\n"
        "C) 30\n"
        "D) 40"
    )
    res = classifier.classify_deterministic(question_text=text)
    assert res is not None
    assert res.type == "MCQ"
    assert res.expected_answer_type == "single_choice"


def test_classify_exact_daily_sales_numpy_regression(classifier: QuestionClassifier):
    """Verify the exact Daily Sales shop prompt with (a)/(b) subparts is classified as CODING."""
    from app.services.question_intelligence import detect_programming_language
    text = (
        "Write a Python program using import numpy as np.\n\n"
        "A shop noted how many items it sold on each day. The daily sales are given on one line, separated by spaces.\n\n"
        "(a) Calculate the average number of items sold per day by adding all values and dividing by the number of days. Round the average to 2 decimal places.\n\n"
        "(b) Count how many days the shop sold MORE than that average.\n\n"
        "Input: one line of space-separated numbers.\n\n"
        "Use NumPy for the calculations.\n"
        "Provide complete executable Python code.\n"
        "Do not add comments or explanations."
    )
    res = classifier.classify_deterministic(question_text=text)
    assert res is not None
    assert res.type == "CODING"
    assert res.expected_answer_type == "code_snippet"
    assert detect_programming_language(text) == "Python"


def test_classify_subpart_cases_a_b_c(classifier: QuestionClassifier):
    """Verify Case A, Case B (both CODING) and Case C (genuine MCQ options)."""
    # CASE A
    case_a = "Write a Python program using NumPy. (a) Calculate the average. (b) Count values greater than the average. Input: one line of numbers."
    res_a = classifier.classify_deterministic(question_text=case_a)
    assert res_a is not None
    assert res_a.type == "CODING"

    # CASE B
    case_b = "Write a Python program using NumPy to calculate the median of a dataset."
    res_b = classifier.classify_deterministic(question_text=case_b)
    assert res_b is not None
    assert res_b.type == "CODING"

    # CASE C
    case_c = (
        "What is the correct output?\n"
        "(a) 10\n"
        "(b) 20\n"
        "(c) 30\n"
        "(d) 40"
    )
    res_c = classifier.classify_deterministic(question_text=case_c)
    assert res_c is not None
    assert res_c.type == "MCQ"




