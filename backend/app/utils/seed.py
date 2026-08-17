"""
ExamPilot — Database Seeder Utility

Seeds initial exams and questions from questions/sample_questions.json.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.models.exam import Exam
from app.models.question import Question

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_FILE = Path(__file__).resolve().parents[3] / "questions" / "sample_questions.json"


def seed_sample_exams(db: Session, questions_file_path: Path | str | None = None) -> int:
    """
    Seed initial exams from JSON file if no exams exist in the database.

    Args:
        db: Active SQLAlchemy Session
        questions_file_path: Optional custom path to questions JSON file

    Returns:
        int: Number of exams seeded.
    """
    existing_count = db.query(Exam).count()
    if existing_count > 0:
        logger.info("Database already contains %d exam(s). Skipping seed.", existing_count)
        return 0

    target_path = Path(questions_file_path) if questions_file_path else DEFAULT_QUESTIONS_FILE
    if not target_path.exists():
        logger.warning("Sample questions file not found at %s. Skipping seed.", target_path)
        return 0

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data: list[dict[str, Any]] = json.load(f)
    except Exception as exc:
        logger.error("Failed to read sample questions JSON: %s", exc)
        return 0

    seeded_exams = 0
    for exam_dict in data:
        exam_id = exam_dict.get("id")
        title = exam_dict.get("title", "Untitled Exam")
        description = exam_dict.get("description", "")
        duration_minutes = exam_dict.get("duration_minutes", 30)
        total_marks = exam_dict.get("total_marks", 20)
        passing_percentage = exam_dict.get("passing_percentage", 60.0)

        exam = Exam(
            id=exam_id,
            title=title,
            description=description,
            duration_minutes=duration_minutes,
            total_marks=total_marks,
            passing_percentage=passing_percentage,
        )

        raw_questions = exam_dict.get("questions", [])
        marks_per_q = total_marks // len(raw_questions) if raw_questions else 4

        for order, q_dict in enumerate(raw_questions):
            q_id = q_dict.get("id")
            question = Question(
                id=q_id,
                exam_id=exam_id,
                question_type=q_dict.get("question_type", "mcq"),
                question_text=q_dict.get("question_text", ""),
                options=q_dict.get("options", []),
                correct_answer=q_dict.get("correct_answer", ""),
                explanation=q_dict.get("explanation", ""),
                topic=q_dict.get("topic", "General"),
                difficulty=q_dict.get("difficulty", "medium"),
                marks=q_dict.get("marks", marks_per_q),
                order=order,
            )
            exam.questions.append(question)

        db.add(exam)
        seeded_exams += 1

    try:
        db.commit()
        logger.info("Successfully seeded %d exam(s) with questions.", seeded_exams)
    except Exception as exc:
        db.rollback()
        logger.error("Failed to commit seeded exams to database: %s", exc)
        return 0

    return seeded_exams
