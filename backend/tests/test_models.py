"""
ExamPilot — Database Models & Seeder Unit Tests
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base
from app.models.attempt import Attempt, AttemptAnswer
from app.models.exam import Exam
from app.models.question import Question
from app.models.result import Result
from app.utils.seed import seed_sample_exams


@pytest.fixture
def test_db():
    """In-memory SQLite database session for unit tests."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()


def test_exam_and_question_creation(test_db: Session):
    """Test creating an Exam with multiple Questions and verifying JSON column serialization."""
    exam = Exam(
        id="exam-test-101",
        title="Python Fundamentals",
        description="Core Python concepts and syntax.",
        duration_minutes=45,
        total_marks=30,
        passing_percentage=70.0,
    )
    q1 = Question(
        id="q101-1",
        exam_id=exam.id,
        question_type="mcq",
        question_text="What is the output of type([])?",
        options=["<class 'tuple'>", "<class 'list'>", "<class 'dict'>", "<class 'set'>"],
        correct_answer="<class 'list'>",
        explanation="[] defines a list literal in Python.",
        topic="Data Types",
        difficulty="easy",
        marks=10,
        order=0,
    )
    exam.questions.append(q1)
    test_db.add(exam)
    test_db.commit()

    saved_exam = test_db.query(Exam).filter(Exam.id == "exam-test-101").first()
    assert saved_exam is not None
    assert saved_exam.title == "Python Fundamentals"
    assert len(saved_exam.questions) == 1

    saved_q = saved_exam.questions[0]
    assert saved_q.id == "q101-1"
    assert saved_q.options == ["<class 'tuple'>", "<class 'list'>", "<class 'dict'>", "<class 'set'>"]
    assert saved_q.correct_answer == "<class 'list'>"
    assert saved_q.topic == "Data Types"


def test_attempt_and_result_creation(test_db: Session):
    """Test creating an Exam Attempt, AttemptAnswers, and Result evaluation."""
    exam = Exam(
        id="exam-test-102",
        title="Web Tech Practice",
        duration_minutes=20,
        total_marks=10,
    )
    q1 = Question(
        id="q102-1",
        exam_id=exam.id,
        question_text="What does CSS stand for?",
        options=["Cascading Style Sheets", "Creative Style System", "Computer Style Syntax"],
        correct_answer="Cascading Style Sheets",
        marks=5,
        order=0,
    )
    exam.questions.append(q1)
    test_db.add(exam)
    test_db.commit()

    # Create student attempt
    attempt = Attempt(
        id="attempt-usr-1",
        exam_id=exam.id,
        user_name="Alice",
        status="submitted",
        time_taken_seconds=320,
    )
    ans1 = AttemptAnswer(
        id="ans-usr-1-1",
        attempt_id=attempt.id,
        question_id=q1.id,
        selected_answer="Cascading Style Sheets",
        is_correct=True,
        marks_awarded=5.0,
        ai_feedback="Correct! Cascading Style Sheets defines layout presentation.",
    )
    attempt.answers.append(ans1)

    result = Result(
        id="res-usr-1",
        attempt_id=attempt.id,
        score=5.0,
        total_marks=5.0,
        percentage=100.0,
        passed=True,
        correct_count=1,
        incorrect_count=0,
        unanswered_count=0,
        topic_breakdown={"Web Basics": {"score": 5.0, "total": 5.0, "percentage": 100.0}},
        ai_summary="Excellent mastery of web foundations.",
    )
    attempt.result = result

    test_db.add(attempt)
    test_db.commit()

    # Query back
    saved_attempt = test_db.query(Attempt).filter(Attempt.id == "attempt-usr-1").first()
    assert saved_attempt is not None
    assert saved_attempt.user_name == "Alice"
    assert len(saved_attempt.answers) == 1
    assert saved_attempt.answers[0].is_correct is True
    assert saved_attempt.result is not None
    assert saved_attempt.result.percentage == 100.0
    assert saved_attempt.result.topic_breakdown["Web Basics"]["percentage"] == 100.0


def test_cascade_delete_exam(test_db: Session):
    """Deleting an exam should cascade and remove related questions, attempts, and answers."""
    exam = Exam(id="exam-del-1", title="Temporary Exam")
    q = Question(
        id="q-del-1",
        exam_id=exam.id,
        question_text="Will this be deleted?",
        correct_answer="Yes",
    )
    exam.questions.append(q)
    test_db.add(exam)
    test_db.commit()

    attempt = Attempt(id="att-del-1", exam_id=exam.id, user_name="Bob")
    test_db.add(attempt)
    test_db.commit()

    assert test_db.query(Question).filter(Question.id == "q-del-1").count() == 1
    assert test_db.query(Attempt).filter(Attempt.id == "att-del-1").count() == 1

    # Delete exam
    test_db.delete(exam)
    test_db.commit()

    assert test_db.query(Exam).filter(Exam.id == "exam-del-1").count() == 0
    assert test_db.query(Question).filter(Question.id == "q-del-1").count() == 0
    assert test_db.query(Attempt).filter(Attempt.id == "att-del-1").count() == 0


def test_seed_sample_exams(test_db: Session, tmp_path: Path):
    """Test the database seeder loads JSON file into SQLite correctly and is idempotent."""
    sample_data = [
        {
            "id": "exam-seeder-test",
            "title": "Seeder Test Exam",
            "description": "A sample exam for seeder test.",
            "duration_minutes": 15,
            "total_marks": 10,
            "questions": [
                {
                    "id": "q-seed-1",
                    "question_type": "mcq",
                    "question_text": "Is seeding working?",
                    "options": ["Yes", "No"],
                    "correct_answer": "Yes",
                    "explanation": "Seeder properly populates DB.",
                    "topic": "DevOps",
                    "difficulty": "easy",
                }
            ],
        }
    ]

    temp_file = tmp_path / "test_questions.json"
    temp_file.write_text(json.dumps(sample_data), encoding="utf-8")

    # Initial seed
    count = seed_sample_exams(test_db, questions_file_path=temp_file)
    assert count == 1

    seeded_exam = test_db.query(Exam).filter(Exam.id == "exam-seeder-test").first()
    assert seeded_exam is not None
    assert len(seeded_exam.questions) == 1
    assert seeded_exam.questions[0].correct_answer == "Yes"

    # Second seed should be idempotent (0 additional records)
    count_second = seed_sample_exams(test_db, questions_file_path=temp_file)
    assert count_second == 0
