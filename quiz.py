"""Interactive MCQ quiz generation, validation, grading, and score persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, field_validator

from database import DatabaseManager
from gemini_client import GeminiClient, GeminiServiceError
from pdf_processor import (
    ProcessedDocument,
    format_chunks_for_prompt,
    sample_representative_chunks,
)
from prompts import build_quiz_generation_prompt


class MCQItem(BaseModel):
    """Validated 4-option multiple choice question."""

    question: str = Field(..., min_length=5)
    options: list[str] = Field(..., min_length=4, max_length=4)
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str = Field(..., min_length=5)

    @field_validator("options")
    @classmethod
    def validate_options(cls, value: list[str]) -> list[str]:
        cleaned = [opt.strip() for opt in value if opt and opt.strip()]
        if len(cleaned) != 4:
            raise ValueError("Each MCQ must contain exactly 4 non-empty options.")
        return cleaned


class QuizPayload(BaseModel):
    """Structured container returned by Gemini."""

    questions: list[MCQItem] = Field(..., min_length=1)


QUIZ_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "correct_index": {"type": "integer", "minimum": 0, "maximum": 3},
                    "explanation": {"type": "string"},
                },
                "required": ["question", "options", "correct_index", "explanation"],
            },
        }
    },
    "required": ["questions"],
}


@dataclass
class GradedQuestion:
    """Result for a single evaluated MCQ."""

    index: int
    question: str
    options: list[str]
    selected_index: int | None
    correct_index: int
    is_correct: bool
    explanation: str


@dataclass
class QuizResult:
    """Complete graded quiz summary."""

    subject: str
    topic: str
    difficulty: str
    source_type: str
    score: int
    total_questions: int
    percentage: float
    items: list[GradedQuestion]


class QuizManager:
    """Handles MCQ generation from topics or PDFs and records quiz attempts."""

    def __init__(self, db: DatabaseManager, gemini: GeminiClient) -> None:
        self.db = db
        self.gemini = gemini

    def generate_quiz(
        self,
        *,
        subject: str,
        topic: str,
        difficulty: str,
        num_questions: int = 5,
        model: str | None = None,
        active_doc: ProcessedDocument | None = None,
    ) -> list[MCQItem]:
        """Generate and validate a set of 4-option MCQs via Gemini structured output."""
        num_questions = max(1, min(int(num_questions), 15))
        clean_topic = topic.strip() or (active_doc.filename if active_doc else subject)

        pdf_excerpts: str | None = None
        if active_doc is not None:
            chunks = sample_representative_chunks(active_doc, max_chunks=6)
            pdf_excerpts = format_chunks_for_prompt(chunks)

        prompt = build_quiz_generation_prompt(
            subject=subject,
            topic=clean_topic,
            difficulty=difficulty,
            num_questions=num_questions,
            pdf_excerpts=pdf_excerpts,
        )
        system_instruction = (
            f"You are an expert {subject} educator designing fair, unambiguous, "
            f"pedagogically rich multiple-choice assessments for {difficulty}-level learners."
        )

        raw_json = self.gemini.generate_structured_json(
            system_instruction=system_instruction,
            prompt=prompt,
            schema=QUIZ_JSON_SCHEMA,
            model=model,
            thinking_level="low",
        )

        try:
            payload = QuizPayload.model_validate(raw_json)
        except Exception as exc:
            raise GeminiServiceError(
                "Generated quiz questions did not match the expected 4-option format. Please retry.",
                error_type="validation_error",
                raw_detail=str(exc),
            ) from exc

        return payload.questions[:num_questions]

    def grade_and_save(
        self,
        *,
        questions: list[MCQItem],
        user_answers: dict[int, int | None],
        conversation_id: str | None,
        subject: str,
        topic: str,
        difficulty: str,
        source_type: str = "topic",
    ) -> QuizResult:
        """Evaluate submitted answers, build explanations, and persist score to SQLite."""
        graded_items: list[GradedQuestion] = []
        score = 0

        for idx, item in enumerate(questions):
            selected = user_answers.get(idx)
            is_correct = selected is not None and selected == item.correct_index
            if is_correct:
                score += 1
            graded_items.append(
                GradedQuestion(
                    index=idx,
                    question=item.question,
                    options=item.options,
                    selected_index=selected,
                    correct_index=item.correct_index,
                    is_correct=is_correct,
                    explanation=item.explanation,
                )
            )

        total = len(questions)
        percentage = round((score / total) * 100.0, 1) if total > 0 else 0.0

        details = [
            {
                "question": g.question,
                "selected_index": g.selected_index,
                "correct_index": g.correct_index,
                "is_correct": g.is_correct,
            }
            for g in graded_items
        ]
        self.db.save_quiz_attempt(
            conversation_id=conversation_id,
            subject=subject,
            topic=topic,
            difficulty=difficulty,
            source_type=source_type,
            score=score,
            total_questions=total,
            details=details,
        )

        return QuizResult(
            subject=subject,
            topic=topic,
            difficulty=difficulty,
            source_type=source_type,
            score=score,
            total_questions=total,
            percentage=percentage,
            items=graded_items,
        )
