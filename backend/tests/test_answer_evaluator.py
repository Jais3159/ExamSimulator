"""
ExamPilot — Answer Evaluator Unit Tests
"""

from __future__ import annotations

import pytest

from app.services.answer_evaluator import AnswerEvaluator, extract_sql_tables, normalize_sql, normalize_text


@pytest.fixture
def evaluator():
    return AnswerEvaluator()


def test_normalize_text():
    """Verify normalize_text strips punctuation and excessive whitespace."""
    assert normalize_text("  String \n\t") == "string"
    assert normalize_text('"ArrayList"') == "arraylist"
    assert normalize_text("`final`") == "final"


def test_normalize_sql():
    """Verify SQL normalizer strips comments, whitespace, and semicolons."""
    raw = "SELECT name, age\nFROM users\n-- get active\nWHERE active = 1;\n"
    norm = normalize_sql(raw)
    assert norm == "select name, age from users where active = 1"


def test_extract_sql_tables():
    """Verify table extraction from FROM and JOIN clauses."""
    query = "SELECT d.name, COUNT(e.id) FROM employees e JOIN departments d ON e.dept_id = d.id WHERE e.active = 1"
    tables = extract_sql_tables(query)
    assert tables == {"employees", "departments"}


def test_evaluate_mcq_exact_match(evaluator: AnswerEvaluator):
    """Exact normalized string match returns 1.0."""
    res = evaluator.evaluate_mcq(
        model_answer="String",
        correct_answer="String",
        options=["int", "float", "String", "boolean"],
    )
    assert res.is_correct is True
    assert res.score == 1.0
    assert res.evaluator_method == "mcq_exact_match"


def test_evaluate_mcq_letter_and_label_match(evaluator: AnswerEvaluator):
    """Option letter or label (e.g. 'C', 'C)', 'Option C') matches corresponding text."""
    options = ["int", "float", "String", "boolean"]  # String is index 2 -> 'C'

    res_letter = evaluator.evaluate_mcq(model_answer="C", correct_answer="String", options=options)
    assert res_letter.is_correct is True
    assert res_letter.score == 1.0
    assert res_letter.evaluator_method == "mcq_letter_match"

    res_paren = evaluator.evaluate_mcq(model_answer="c)", correct_answer="String", options=options)
    assert res_paren.is_correct is True
    assert res_paren.score == 1.0

    res_combo = evaluator.evaluate_mcq(model_answer="Option C: String", correct_answer="String", options=options)
    assert res_combo.is_correct is True
    assert res_combo.score == 1.0


def test_evaluate_mcq_mismatch(evaluator: AnswerEvaluator):
    """Incorrect option returns 0.0."""
    res = evaluator.evaluate_mcq(
        model_answer="int",
        correct_answer="String",
        options=["int", "float", "String", "boolean"],
    )
    assert res.is_correct is False
    assert res.score == 0.0
    assert res.evaluator_method == "mcq_mismatch"


def test_evaluate_numerical_tolerance(evaluator: AnswerEvaluator):
    """Numerical evaluation accepts answers within tolerance."""
    res_pass = evaluator.evaluate_numerical(model_answer="The result is 42.002 seconds", correct_answer=42.0)
    assert res_pass.is_correct is True
    assert res_pass.score == 1.0

    res_fail = evaluator.evaluate_numerical(model_answer="Total is 50", correct_answer=42.0)
    assert res_fail.is_correct is False
    assert res_fail.score == 0.0


def test_evaluate_sql_matching(evaluator: AnswerEvaluator):
    """SQL evaluator checks exact and structural alignment."""
    expected = "SELECT id, name FROM students WHERE score > 80 ORDER BY score DESC;"
    model = "select id, name from students where score > 80 order by score desc"

    res_exact = evaluator.evaluate_sql(model_answer=model, correct_answer=expected)
    assert res_exact.is_correct is True
    assert res_exact.score == 1.0


def test_evaluate_sql_hallucinated_table_rejection(evaluator: AnswerEvaluator):
    """SQL evaluator rejects queries that introduce unsupported/hallucinated tables."""
    expected = "SELECT department, COUNT(*) FROM employees GROUP BY department HAVING COUNT(*) > 5;"
    hallucinated_model = (
        "SELECT d.department_name, COUNT(e.employee_id) "
        "FROM employees e "
        "JOIN departments d ON e.department_id = d.department_id "
        "GROUP BY d.department_name "
        "HAVING COUNT(e.employee_id) > 5;"
    )

    res = evaluator.evaluate_sql(
        model_answer=hallucinated_model,
        correct_answer=expected,
        question_text="Select department and employee count from employees table where count > 5",
    )

    # Must be rejected because departments table is hallucinated
    assert res.is_correct is False
    assert res.score <= 0.45
    assert res.rubric_breakdown["schema_compatible"] is False
    assert "departments" in res.rubric_breakdown["unsupported_tables"]
    assert "unsupported/hallucinated" in res.feedback


def test_evaluate_theory_rubric_transparent(evaluator: AnswerEvaluator):
    """Theory evaluator calculates separate correctness, relevance, and completeness metrics."""
    correct_explanation = (
        "Polymorphism in Java allows objects to be treated as instances of their parent class. "
        "Method overriding provides runtime polymorphism while method overloading provides compile-time polymorphism."
    )
    model_good_answer = (
        "Polymorphism allows objects to take on multiple forms in Java. Runtime polymorphism is achieved via method "
        "overriding, whereas compile-time polymorphism uses method overloading."
    )

    res = evaluator.evaluate_theory_rubric(
        model_answer=model_good_answer,
        correct_answer="Polymorphism",
        explanation=correct_explanation,
        question_text="Explain polymorphism in Java.",
    )

    assert res.evaluator_method == "theory_rubric"
    assert res.score >= 0.65
    assert res.is_correct is True
    assert "correctness_factor" in res.rubric_breakdown
    assert "relevance_factor" in res.rubric_breakdown
    assert "completeness_factor" in res.rubric_breakdown
    assert res.correctness_score > 0.0
    assert res.relevance_score > 0.0
    assert res.completeness_score > 0.0
