"""Core tutoring orchestration: prompts, context replay, PDF grounding, and regeneration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterator, Literal

from config import MAX_CHAT_HISTORY_MESSAGES
from database import DatabaseManager
from gemini_client import GeminiClient
from pdf_processor import (
    ProcessedDocument,
    format_chunks_for_prompt,
    retrieve_relevant_chunks,
    sample_representative_chunks,
)
from prompts import build_pdf_action_prompt, build_tutor_system_prompt


@dataclass
class TutorSettings:
    """Active learning configuration for a tutoring session."""

    subject: str = "Mathematics"
    learning_mode: str = "Learn Mode"
    difficulty: str = "Intermediate"
    academic_level: str = "Undergraduate / B.Tech / B.Sc"
    explanation_style: str = "Balanced & Intuitive"
    exam_mark_format: str = "5 Marks"
    model: str = "gemini-3.5-flash-lite"


def generate_conversation_title(first_message: str, subject: str) -> str:
    """Derive a concise, readable conversation title from the first prompt."""
    cleaned = re.sub(r"\s+", " ", first_message).strip()
    if not cleaned:
        return f"{subject} Session"
    words = cleaned.split(" ")
    snippet = " ".join(words[:7])
    if len(words) > 7 or len(snippet) > 48:
        snippet = snippet[:48].rstrip(" ,.;:!?") + "..."
    return snippet


class TutorService:
    """Coordinates Gemini responses, SQLite history, and PDF context."""

    def __init__(self, db: DatabaseManager, gemini: GeminiClient) -> None:
        self.db = db
        self.gemini = gemini

    @staticmethod
    def _thinking_level_for_settings(settings: TutorSettings) -> str:
        # Use deeper reasoning for advanced/exam/code tasks on Gemini 4 models,
        # and fast low latency on 3.5-flash-lite or beginner quick answers.
        if "flash-lite" in settings.model:
            return "low"
        if settings.difficulty == "Advanced" or settings.learning_mode in (
            "Exam Preparation Mode",
            "Code Learning Mode",
        ):
            return "medium"
        return "low"

    @staticmethod
    def _augment_with_pdf(
        user_prompt: str,
        active_doc: ProcessedDocument | None,
    ) -> tuple[str, list[int]]:
        """Inject top-K relevant PDF chunks into the prompt when a document is active."""
        if active_doc is None:
            return user_prompt, []

        chunks = retrieve_relevant_chunks(active_doc, user_prompt)
        formatted = format_chunks_for_prompt(chunks)
        pages = sorted({p for c in chunks for p in range(c.page_start, c.page_end + 1)})

        augmented = (
            f"[UPLOADED PDF CONTEXT]\n"
            f"Document: {active_doc.filename} ({active_doc.page_count} pages)\n\n"
            f"{formatted}\n\n"
            f"[STUDENT QUESTION]\n{user_prompt}"
        )
        return augmented, pages

    @staticmethod
    def _build_steps_payload(
        history_messages: list[dict[str, Any]],
        current_prompt: str,
    ) -> list[dict[str, Any]]:
        """Convert persisted SQLite messages + current turn into Interactions API Step objects."""
        recent = history_messages[-MAX_CHAT_HISTORY_MESSAGES:]
        steps: list[dict[str, Any]] = []
        for msg in recent:
            step_type = "user_input" if msg["role"] == "user" else "model_output"
            content_text = (msg.get("content") or "").strip()
            if not content_text:
                continue
            steps.append(
                {
                    "type": step_type,
                    "content": [{"type": "text", "text": content_text}],
                }
            )
        steps.append(
            {
                "type": "user_input",
                "content": [{"type": "text", "text": current_prompt}],
            }
        )
        return steps

    def stream_chat_turn(
        self,
        *,
        conversation_id: str,
        user_message: str,
        settings: TutorSettings,
        active_doc: ProcessedDocument | None = None,
        persist_user_message: bool = True,
    ) -> Iterator[str]:
        """Persist user turn (optional), stream Gemini reply, and save assistant response."""
        clean_prompt = user_message.strip()
        if not clean_prompt:
            raise ValueError("Please enter a question or message before sending.")

        prior_history = self.db.get_messages(conversation_id)

        if persist_user_message:
            # Auto-title new conversations on first message
            conv = self.db.get_conversation(conversation_id)
            if conv and len(prior_history) == 0 and conv["title"].startswith("New "):
                self.db.rename_conversation(
                    conversation_id,
                    generate_conversation_title(clean_prompt, settings.subject),
                )
            self.db.add_message(
                conversation_id=conversation_id,
                role="user",
                content=clean_prompt,
                subject=settings.subject,
                learning_mode=settings.learning_mode,
            )

        augmented_prompt, cited_pages = self._augment_with_pdf(clean_prompt, active_doc)
        steps_input = self._build_steps_payload(prior_history, augmented_prompt)
        system_instruction = build_tutor_system_prompt(
            subject=settings.subject,
            learning_mode=settings.learning_mode,
            difficulty=settings.difficulty,
            academic_level=settings.academic_level,
            explanation_style=settings.explanation_style,
            exam_mark_format=settings.exam_mark_format,
            has_pdf_context=active_doc is not None,
        )

        collected: list[str] = []
        for delta in self.gemini.stream_text(
            system_instruction=system_instruction,
            contents=steps_input,
            model=settings.model,
            thinking_level=self._thinking_level_for_settings(settings),
        ):
            collected.append(delta)
            yield delta

        full_response = "".join(collected).strip()
        if full_response:
            metadata: dict[str, Any] = {
                "difficulty": settings.difficulty,
                "model": settings.model,
            }
            if settings.learning_mode == "Exam Preparation Mode":
                metadata["exam_mark_format"] = settings.exam_mark_format
            if active_doc is not None:
                metadata["pdf_filename"] = active_doc.filename
                metadata["pdf_pages"] = cited_pages

            self.db.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=full_response,
                subject=settings.subject,
                learning_mode=settings.learning_mode,
                metadata=metadata,
            )

    def generate_chat_turn(
        self,
        *,
        conversation_id: str,
        user_message: str,
        settings: TutorSettings,
        active_doc: ProcessedDocument | None = None,
    ) -> str:
        """Non-streaming version of `stream_chat_turn` for tests and programmatic calls."""
        return "".join(
            self.stream_chat_turn(
                conversation_id=conversation_id,
                user_message=user_message,
                settings=settings,
                active_doc=active_doc,
                persist_user_message=True,
            )
        )

    def regenerate_last_response(
        self,
        *,
        conversation_id: str,
        settings: TutorSettings,
        active_doc: ProcessedDocument | None = None,
    ) -> Iterator[str]:
        """Delete the last assistant reply and regenerate a fresh answer for the last user message."""
        messages = self.db.get_messages(conversation_id)
        if not messages:
            raise ValueError("There are no messages in this conversation to regenerate.")

        if messages[-1]["role"] == "assistant":
            self.db.delete_last_assistant_message(conversation_id)
            messages = self.db.get_messages(conversation_id)

        last_user = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if not last_user:
            raise ValueError("No user prompt found to regenerate a response for.")

        # Prior history excludes the last user message so it isn't duplicated
        idx_last_user = len(messages) - 1 - next(
            i for i, m in enumerate(reversed(messages)) if m["id"] == last_user["id"]
        )
        prior_history = messages[:idx_last_user]

        augmented_prompt, cited_pages = self._augment_with_pdf(last_user["content"], active_doc)
        steps_input = self._build_steps_payload(prior_history, augmented_prompt)
        system_instruction = build_tutor_system_prompt(
            subject=settings.subject,
            learning_mode=settings.learning_mode,
            difficulty=settings.difficulty,
            academic_level=settings.academic_level,
            explanation_style=settings.explanation_style,
            exam_mark_format=settings.exam_mark_format,
            has_pdf_context=active_doc is not None,
        )

        collected: list[str] = []
        for delta in self.gemini.stream_text(
            system_instruction=system_instruction,
            contents=steps_input,
            model=settings.model,
            thinking_level=self._thinking_level_for_settings(settings),
        ):
            collected.append(delta)
            yield delta

        full_response = "".join(collected).strip()
        if full_response:
            metadata: dict[str, Any] = {
                "difficulty": settings.difficulty,
                "model": settings.model,
                "regenerated": True,
            }
            if active_doc is not None:
                metadata["pdf_filename"] = active_doc.filename
                metadata["pdf_pages"] = cited_pages
            self.db.add_message(
                conversation_id=conversation_id,
                role="assistant",
                content=full_response,
                subject=settings.subject,
                learning_mode=settings.learning_mode,
                metadata=metadata,
            )

    def run_pdf_study_action(
        self,
        *,
        action: Literal["summarize", "topics", "revision_notes"],
        conversation_id: str,
        doc: ProcessedDocument,
        settings: TutorSettings,
    ) -> str:
        """Execute a structured PDF study action (summary, topics, revision notes) and save to chat."""
        chunks = sample_representative_chunks(doc)
        excerpts = format_chunks_for_prompt(chunks)

        action_titles = {
            "summarize": f"Summarize PDF: {doc.filename}",
            "topics": f"Extract Important Topics: {doc.filename}",
            "revision_notes": f"Generate Revision Notes: {doc.filename}",
        }
        user_label = action_titles[action]

        prompt = build_pdf_action_prompt(
            action,
            filename=doc.filename,
            excerpts=excerpts,
            difficulty=settings.difficulty,
            subject=settings.subject,
        )
        system_instruction = build_tutor_system_prompt(
            subject=settings.subject,
            learning_mode="Learn Mode",
            difficulty=settings.difficulty,
            academic_level=settings.academic_level,
            explanation_style=settings.explanation_style,
            has_pdf_context=True,
        )

        response_text, _ = self.gemini.generate_text(
            system_instruction=system_instruction,
            contents=prompt,
            model=settings.model,
            thinking_level=self._thinking_level_for_settings(settings),
        )

        self.db.add_message(
            conversation_id=conversation_id,
            role="user",
            content=user_label,
            subject=settings.subject,
            learning_mode=settings.learning_mode,
            metadata={"pdf_action": action, "pdf_filename": doc.filename},
        )
        self.db.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=response_text,
            subject=settings.subject,
            learning_mode=settings.learning_mode,
            metadata={"pdf_action": action, "pdf_filename": doc.filename},
        )
        if action == "summarize":
            self.db.save_document_record(
                doc_id=doc.doc_id,
                conversation_id=conversation_id,
                filename=doc.filename,
                page_count=doc.page_count,
                char_count=doc.char_count,
                chunk_count=doc.chunk_count,
                summary=response_text[:1500],
            )
        return response_text
