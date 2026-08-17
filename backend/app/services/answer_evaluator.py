"""
ExamPilot — Answer Evaluator Service

Provides transparent, deterministic, and rubric-based evaluation of model
responses against ground-truth examination questions.
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field


class EvaluationResult(BaseModel):
    """Structured evaluation output containing ground-truth correctness and rubric factors."""

    is_correct: bool = Field(..., description="Whether the answer meets ground-truth correctness criteria")
    score: float = Field(..., ge=0.0, le=1.0, description="Overall score normalized between 0.0 and 1.0")
    correctness_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Factual correctness metric")
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Relevance to the question topic")
    completeness_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Coverage of required concepts")
    evaluator_method: str = Field(..., description="The deterministic or rubric method used")
    rubric_breakdown: dict[str, Any] = Field(
        default_factory=dict,
        description="Detailed transparent rubric sub-metrics",
    )
    feedback: str = Field(default="", description="Evaluation summary explanation")


def normalize_text(text: str | None) -> str:
    """Strip punctuation, excessive whitespace, and lower-case text."""
    if not text:
        return ""
    # Replace newlines and tabs with spaces
    cleaned = re.sub(r"\s+", " ", str(text)).strip().lower()
    # Strip leading/trailing quotes and markdown backticks
    cleaned = cleaned.strip("\"'` ")
    return cleaned


def normalize_sql(query: str | None) -> str:
    """Normalize SQL query by removing comments, formatting, quotes, and semicolons."""
    if not query:
        return ""
    q = str(query)
    # Remove block comments /* ... */
    q = re.sub(r"/\*[\s\S]*?\*/", " ", q)
    # Remove line comments -- ...
    q = re.sub(r"--.*$", "", q, flags=re.MULTILINE)
    # Lowercase keywords and normalize whitespace
    q = re.sub(r"\s+", " ", q).strip().lower()
    # Remove trailing semicolon
    q = q.rstrip(";").strip()
    return q


def extract_sql_tables(sql_str: str | None) -> set[str]:
    """
    Extract table names referenced in FROM and JOIN clauses of a SQL query.
    Handles aliases (e.g. `FROM employees e`, `JOIN departments d ON ...`).
    """
    if not sql_str:
        return set()
    cleaned = normalize_sql(sql_str)
    pattern = r"\b(?:from|join)\s+([a-zA-Z_]\w*)(?:\s+(?:as\s+)?[a-zA-Z_]\w*)?"
    matches = re.findall(pattern, cleaned, flags=re.IGNORECASE)
    reserved = {"select", "where", "group", "having", "order", "limit", "set", "values", "dual"}
    return {m.lower() for m in matches if m.lower() not in reserved}


class AnswerEvaluator:
    """Evaluates student and model responses deterministically and transparently."""

    def evaluate_mcq(
        self,
        model_answer: str | None,
        correct_answer: str,
        options: list[str] | None = None,
    ) -> EvaluationResult:
        """
        Evaluate Multiple-Choice Question (MCQ) answers.

        Handles:
        - Exact option text match ("String")
        - Option letter / label match ("A", "A)", "[A]", "Option A")
        - Option label + text combination ("C) ArrayList")
        """
        if not model_answer or not str(model_answer).strip():
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                correctness_score=0.0,
                relevance_score=0.0,
                completeness_score=0.0,
                evaluator_method="mcq_empty_response",
                rubric_breakdown={"match_type": "none", "matched_text": None},
                feedback="No answer was provided.",
            )

        norm_model = normalize_text(model_answer)
        norm_correct = normalize_text(correct_answer)

        # 1. Direct normalized string equality
        if norm_model == norm_correct:
            return EvaluationResult(
                is_correct=True,
                score=1.0,
                correctness_score=1.0,
                relevance_score=1.0,
                completeness_score=1.0,
                evaluator_method="mcq_exact_match",
                rubric_breakdown={"match_type": "exact", "normalized_model": norm_model},
                feedback=f"Exact match for correct answer '{correct_answer}'.",
            )

        # 2. Option Index / Letter Mapping
        correct_option_index: int | None = None
        if options:
            for idx, opt in enumerate(options):
                if normalize_text(opt) == norm_correct:
                    correct_option_index = idx
                    break

        if options and correct_option_index is not None:
            correct_letter = chr(ord("A") + correct_option_index).lower()
            correct_opt_text = normalize_text(options[correct_option_index])

            # Check if model answer is just the letter (e.g. "a", "A)", "option a")
            letter_match = re.search(r"\b([a-z])[\)\.\:]?\b", norm_model)
            if letter_match and letter_match.group(1) == correct_letter:
                return EvaluationResult(
                    is_correct=True,
                    score=1.0,
                    correctness_score=1.0,
                    relevance_score=1.0,
                    completeness_score=1.0,
                    evaluator_method="mcq_letter_match",
                    rubric_breakdown={
                        "match_type": "option_letter",
                        "matched_letter": correct_letter.upper(),
                        "expected_text": options[correct_option_index],
                    },
                    feedback=f"Correctly identified option {correct_letter.upper()}: {options[correct_option_index]}.",
                )

            # Check if correct option text is substring or word in model answer
            if correct_opt_text in norm_model or norm_correct in norm_model:
                # Ensure no conflicting wrong options are selected
                has_conflicting_wrong_option = False
                for idx, opt in enumerate(options):
                    if idx != correct_option_index:
                        wrong_text = normalize_text(opt)
                        wrong_letter = chr(ord("A") + idx).lower()
                        if wrong_text in norm_model or (letter_match and letter_match.group(1) == wrong_letter):
                            has_conflicting_wrong_option = True
                            break

                if not has_conflicting_wrong_option:
                    return EvaluationResult(
                        is_correct=True,
                        score=1.0,
                        correctness_score=1.0,
                        relevance_score=1.0,
                        completeness_score=1.0,
                        evaluator_method="mcq_normalized_substring",
                        rubric_breakdown={"match_type": "normalized_substring", "matched_text": correct_opt_text},
                        feedback=f"Answer contains target option '{correct_answer}' without contradictions.",
                    )

        # Answer is incorrect
        return EvaluationResult(
            is_correct=False,
            score=0.0,
            correctness_score=0.0,
            relevance_score=0.5 if norm_model else 0.0,
            completeness_score=1.0 if norm_model else 0.0,
            evaluator_method="mcq_mismatch",
            rubric_breakdown={
                "match_type": "mismatch",
                "model_answer": model_answer,
                "expected": correct_answer,
            },
            feedback=f"Selected '{model_answer}', expected '{correct_answer}'.",
        )

    def evaluate_numerical(
        self,
        model_answer: str | None,
        correct_answer: str | float | int,
        rel_tol: float = 1e-3,
        abs_tol: float = 0.01,
    ) -> EvaluationResult:
        """
        Evaluate numerical calculation questions with configurable relative and absolute tolerance.
        """
        if not model_answer:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                evaluator_method="numerical_empty",
                feedback="No numerical answer provided.",
            )

        # Parse expected numeric target
        try:
            expected_num = float(correct_answer)
        except (ValueError, TypeError):
            num_match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(correct_answer))
            if num_match:
                expected_num = float(num_match.group(0))
            else:
                expected_num = 0.0

        # Extract all numbers from model answer
        numbers = [
            float(n)
            for n in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(model_answer))
        ]

        if not numbers:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                evaluator_method="numerical_no_number_found",
                feedback=f"No numeric value detected in '{model_answer}'.",
            )

        matched_num: float | None = None
        for n in numbers:
            if math.isclose(n, expected_num, rel_tol=rel_tol, abs_tol=abs_tol):
                matched_num = n
                break

        if matched_num is not None:
            return EvaluationResult(
                is_correct=True,
                score=1.0,
                correctness_score=1.0,
                relevance_score=1.0,
                completeness_score=1.0,
                evaluator_method="numerical_tolerance_match",
                rubric_breakdown={
                    "extracted_value": matched_num,
                    "expected_value": expected_num,
                    "rel_tol": rel_tol,
                    "abs_tol": abs_tol,
                },
                feedback=f"Value {matched_num} matches expected {expected_num} within tolerance.",
            )

        return EvaluationResult(
            is_correct=False,
            score=0.0,
            correctness_score=0.0,
            relevance_score=0.5,
            completeness_score=1.0,
            evaluator_method="numerical_mismatch",
            rubric_breakdown={
                "extracted_values": numbers,
                "expected_value": expected_num,
            },
            feedback=f"Extracted values {numbers} do not match expected {expected_num}.",
        )

    def evaluate_sql(
        self,
        model_answer: str | None,
        correct_answer: str,
        question_text: str | None = None,
        allowed_tables: list[str] | set[str] | None = None,
    ) -> EvaluationResult:
        """
        Evaluate SQL queries using schema compatibility, clause coverage, and keyword alignment.

        Schema validation priority:
        1. Explicitly provided allowed_tables / schema information.
        2. Tables mentioned in question_text (e.g. "... from employees table ...").
        3. Ground-truth SQL query tables as fallback.
        """
        if not model_answer:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                evaluator_method="sql_empty",
                feedback="No SQL query provided.",
            )

        norm_model = normalize_sql(model_answer)
        norm_expected = normalize_sql(correct_answer)

        if norm_model == norm_expected:
            return EvaluationResult(
                is_correct=True,
                score=1.0,
                correctness_score=1.0,
                relevance_score=1.0,
                completeness_score=1.0,
                evaluator_method="sql_exact_normalized_match",
                rubric_breakdown={"match_type": "exact_normalized", "schema_compatible": True},
                feedback="SQL query matches expected specification exactly.",
            )

        # Schema & Table validation
        model_tables = extract_sql_tables(norm_model)
        expected_tables = extract_sql_tables(norm_expected)

        valid_tables: set[str] = set()
        if allowed_tables:
            valid_tables = {t.lower() for t in allowed_tables}
        elif question_text:
            prompt_tables = set(re.findall(r"\b([a-zA-Z_]\w*)\s+table\b", question_text.lower()))
            if prompt_tables:
                valid_tables = prompt_tables | expected_tables
            else:
                valid_tables = expected_tables
        else:
            valid_tables = expected_tables

        unsupported_tables = model_tables - valid_tables if valid_tables else set()
        schema_compatible = len(unsupported_tables) == 0

        # Keyword & Clause tokens
        expected_tokens = set(re.findall(r"\b[a-zA-Z_]\w*\b", norm_expected))
        model_tokens = set(re.findall(r"\b[a-zA-Z_]\w*\b", norm_model))
        token_overlap = len(expected_tokens & model_tokens) / len(expected_tokens) if expected_tokens else 1.0

        essential_clauses = ["select", "from", "where", "join", "group by", "order by", "having"]
        expected_clauses = [c for c in essential_clauses if c in norm_expected]
        matched_clauses = [c for c in expected_clauses if c in norm_model]
        clause_score = len(matched_clauses) / len(expected_clauses) if expected_clauses else 1.0

        expected_aggs = [agg for agg in ["count", "sum", "avg", "min", "max"] if agg in norm_expected]
        matched_aggs = [agg for agg in expected_aggs if agg in norm_model]
        agg_score = len(matched_aggs) / len(expected_aggs) if expected_aggs else 1.0

        raw_score = round(0.40 * token_overlap + 0.35 * clause_score + 0.25 * agg_score, 2)

        if not schema_compatible:
            final_score = min(0.40, round(raw_score * 0.45, 2))
            is_pass = False
            feedback = (
                f"Query references unsupported/hallucinated table(s): {sorted(list(unsupported_tables))}. "
                f"Expected table(s): {sorted(list(valid_tables))}."
            )
        else:
            final_score = raw_score
            is_pass = final_score >= 0.85 and clause_score >= 0.90
            feedback = (
                f"SQL evaluation score: {final_score:.2f} "
                f"(Clauses matched: {len(matched_clauses)}/{len(expected_clauses)}, Tables valid: {sorted(list(model_tables))})."
            )

        return EvaluationResult(
            is_correct=is_pass,
            score=final_score,
            correctness_score=round(clause_score if schema_compatible else 0.0, 2),
            relevance_score=round(token_overlap, 2),
            completeness_score=round(clause_score, 2),
            evaluator_method="sql_schema_aware_rubric",
            rubric_breakdown={
                "schema_compatible": schema_compatible,
                "model_tables": sorted(list(model_tables)),
                "expected_tables": sorted(list(valid_tables)),
                "unsupported_tables": sorted(list(unsupported_tables)),
                "token_overlap": round(token_overlap, 3),
                "clause_score": round(clause_score, 3),
                "matched_clauses": matched_clauses,
                "expected_clauses": expected_clauses,
            },
            feedback=feedback,
        )

    def evaluate_theory_rubric(
        self,
        model_answer: str | None,
        correct_answer: str,
        explanation: str | None = None,
        question_text: str | None = None,
    ) -> EvaluationResult:
        """
        Evaluate theoretical / conceptual answers using a transparent multi-dimensional rubric:
        - Correctness: alignment with expected explanation facts and key concepts
        - Relevance: alignment with question subject matter and keywords
        - Completeness: structural depth, reasoning elaboration, and key concept coverage
        """
        if not model_answer or not str(model_answer).strip():
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                correctness_score=0.0,
                relevance_score=0.0,
                completeness_score=0.0,
                evaluator_method="theory_empty",
                rubric_breakdown={"error": "empty_answer"},
                feedback="No answer provided for theoretical question.",
            )

        answer_text = str(model_answer).strip()
        norm_answer = normalize_text(answer_text)

        reference_text = f"{correct_answer} {explanation or ''}".strip()
        norm_ref = normalize_text(reference_text)

        stop_words = {
            "a", "an", "the", "and", "or", "but", "if", "then", "of", "to", "in",
            "on", "at", "by", "for", "with", "about", "as", "into", "like", "through",
            "after", "over", "between", "out", "against", "during", "without", "before",
            "under", "around", "among", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "can", "could", "will", "would",
            "shall", "should", "may", "might", "must", "it", "its", "this", "that", "these",
            "those", "which", "what", "who", "whom", "whose", "why", "how", "all", "each",
        }

        def get_content_tokens(t: str) -> set[str]:
            tokens = re.findall(r"\b[a-z]{3,}\b", t.lower())
            return {tok for tok in tokens if tok not in stop_words}

        ref_tokens = get_content_tokens(norm_ref)
        ans_tokens = get_content_tokens(norm_answer)
        q_tokens = get_content_tokens(question_text or "")

        if ref_tokens:
            overlap = ref_tokens & ans_tokens
            correctness = min(1.0, len(overlap) / len(ref_tokens))
        else:
            correctness = 0.8

        domain_tokens = ref_tokens | q_tokens
        if domain_tokens:
            relevance = min(1.0, len(domain_tokens & ans_tokens) / max(1, len(ans_tokens) * 0.4))
        else:
            relevance = 0.8
        relevance = max(0.2, min(1.0, relevance))

        word_count = len(answer_text.split())
        if word_count < 10:
            length_factor = 0.4
        elif word_count < 25:
            length_factor = 0.7
        elif word_count < 150:
            length_factor = 1.0
        else:
            length_factor = 0.9

        completeness = round(min(1.0, (correctness * 0.6 + length_factor * 0.4)), 3)
        final_score = round(0.45 * correctness + 0.30 * completeness + 0.25 * relevance, 2)
        is_pass = final_score >= 0.65

        rubric = {
            "correctness_factor": round(correctness, 3),
            "relevance_factor": round(relevance, 3),
            "completeness_factor": round(completeness, 3),
            "word_count": word_count,
            "key_terms_matched": list(ref_tokens & ans_tokens)[:10],
            "key_terms_expected_count": len(ref_tokens),
        }

        return EvaluationResult(
            is_correct=is_pass,
            score=final_score,
            correctness_score=round(correctness, 2),
            relevance_score=round(relevance, 2),
            completeness_score=round(completeness, 2),
            evaluator_method="theory_rubric",
            rubric_breakdown=rubric,
            feedback=(
                f"Rubric evaluation score: {final_score:.2f} "
                f"(Correctness: {correctness:.2f}, Completeness: {completeness:.2f}, Relevance: {relevance:.2f})."
            ),
        )

    def evaluate(
        self,
        question_type: str,
        model_answer: str | None,
        correct_answer: str,
        options: list[str] | None = None,
        explanation: str | None = None,
        question_text: str | None = None,
        allowed_tables: list[str] | set[str] | None = None,
    ) -> EvaluationResult:
        """
        Evaluate any answer dynamically according to its question type.
        """
        qtype = (question_type or "").upper()
        if qtype == "MCQ" or options:
            return self.evaluate_mcq(model_answer, correct_answer, options=options)
        elif qtype == "NUMERICAL":
            return self.evaluate_numerical(model_answer, correct_answer)
        elif qtype == "SQL":
            return self.evaluate_sql(
                model_answer,
                correct_answer,
                question_text=question_text,
                allowed_tables=allowed_tables,
            )
        else:
            return self.evaluate_theory_rubric(
                model_answer=model_answer,
                correct_answer=correct_answer,
                explanation=explanation,
                question_text=question_text,
            )



_evaluator_instance: AnswerEvaluator | None = None


def get_answer_evaluator() -> AnswerEvaluator:
    """Singleton getter for AnswerEvaluator."""
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = AnswerEvaluator()
    return _evaluator_instance
