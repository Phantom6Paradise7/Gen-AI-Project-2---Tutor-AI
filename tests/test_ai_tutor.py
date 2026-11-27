"""Comprehensive validation suite for AI Tutor."""

from __future__ import annotations

import compileall
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

from google.genai import _interactions_errors as ix_errors
import httpx2 as httpx

from config import BASE_DIR, SUBJECTS, LEARNING_MODES, get_config
from database import DatabaseManager
from gemini_client import GeminiClient, GeminiServiceError, map_gemini_exception
from pdf_processor import (
    PDFProcessingError,
    ProcessedDocument,
    extract_pdf,
    format_chunks_for_prompt,
    retrieve_relevant_chunks,
)
from prompts import build_tutor_system_prompt, get_suggested_questions
from quiz import MCQItem, QuizManager
from tutor import TutorService, TutorSettings


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Construct a valid multi-page uncompressed PDF with real text streams for testing."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    kid_refs = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kid_refs}] /Count {len(pages)} >>\nendobj\n".encode("ascii")
    )

    font_obj_num = 3 + len(pages) * 2
    for i, text in enumerate(pages):
        page_num = 3 + i * 2
        content_num = page_num + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> /Contents {content_num} 0 R >>\nendobj\n".encode(
                "ascii"
            )
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        )

    objects.append(
        f"{font_obj_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode(
            "ascii"
        )
    )

    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return buf.getvalue()


class TestBuildAndImports(unittest.TestCase):
    def test_compile_all_python_files(self) -> None:
        py_files = [
            p for p in Path(BASE_DIR).rglob("*.py")
            if "venv" not in p.parts and "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 12)
        for p in py_files:
            self.assertTrue(compileall.compile_file(str(p), quiet=1), f"Compile failed: {p}")

    def test_required_subjects_and_modes(self) -> None:
        self.assertIn("Mathematics", SUBJECTS)
        self.assertIn("C++ Programming", SUBJECTS)
        self.assertIn("Other", SUBJECTS)
        self.assertEqual(len(LEARNING_MODES), 6)


class TestDatabasePersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_tutor.db"
        self.db = DatabaseManager(self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_conversation_lifecycle(self) -> None:
        conv = self.db.create_conversation(
            title="Calculus Review",
            subject="Mathematics",
            learning_mode="Learn Mode",
            difficulty="Beginner",
        )
        self.assertEqual(conv["title"], "Calculus Review")
        self.assertTrue(self.db.rename_conversation(conv["id"], "Derivatives Mastery"))
        loaded = self.db.get_conversation(conv["id"])
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["title"], "Derivatives Mastery")  # type: ignore[index]

        self.db.add_message(conv["id"], "user", "What is a derivative?", subject="Mathematics")
        self.db.add_message(conv["id"], "assistant", "It measures instantaneous rate of change.")
        msgs = self.db.get_messages(conv["id"])
        self.assertEqual(len(msgs), 2)

        # Regenerate support
        self.assertTrue(self.db.delete_last_assistant_message(conv["id"]))
        self.assertEqual(len(self.db.get_messages(conv["id"])), 1)

        # Clear chat support
        self.assertTrue(self.db.clear_conversation_messages(conv["id"]))
        self.assertEqual(len(self.db.get_messages(conv["id"])), 0)

        # Delete conversation
        self.assertTrue(self.db.delete_conversation(conv["id"]))
        self.assertIsNone(self.db.get_conversation(conv["id"]))

    def test_quiz_and_dashboard_stats(self) -> None:
        conv = self.db.create_conversation(subject="Python Programming")
        self.db.add_message(conv["id"], "user", "Explain generators", subject="Python Programming")
        self.db.save_quiz_attempt(
            conversation_id=conv["id"],
            subject="Python Programming",
            topic="Generators",
            difficulty="Intermediate",
            source_type="topic",
            score=4,
            total_questions=5,
            details=[{"question": "Q1", "is_correct": True}],
        )
        stats = self.db.get_dashboard_stats()
        self.assertEqual(stats["total_conversations"], 1)
        self.assertEqual(stats["total_quizzes"], 1)
        self.assertEqual(stats["average_quiz_score"], 80.0)


class TestPDFProcessing(unittest.TestCase):
    def test_extract_chunk_and_retrieve(self) -> None:
        pdf_bytes = _build_minimal_pdf(
            [
                "Page one covers Newton second law F equals m times a and inertia.",
                "Page two explains Ohm law V equals I times R and electric circuits.",
                "Page three introduces binary search trees and logarithmic lookup.",
            ]
        )
        doc = extract_pdf(pdf_bytes, filename="physics_cs.pdf")
        self.assertEqual(doc.page_count, 3)
        self.assertGreaterEqual(doc.chunk_count, 1)

        chunks = retrieve_relevant_chunks(doc, "Newton inertia force", top_k=2)
        self.assertTrue(any("Newton" in c.text for c in chunks))
        formatted = format_chunks_for_prompt(chunks)
        self.assertIn("Excerpt", formatted)

    def test_pdf_validation_errors(self) -> None:
        with self.assertRaises(PDFProcessingError):
            extract_pdf(b"not a pdf", filename="notes.txt")
        with self.assertRaises(PDFProcessingError):
            extract_pdf(b"", filename="empty.pdf")
        with self.assertRaises(PDFProcessingError):
            extract_pdf(b"%PDF-1.4 corrupted garbage", filename="broken.pdf")


class TestPromptsAndErrorHandling(unittest.TestCase):
    def test_prompts_reflect_subject_mode_level_and_pdf(self) -> None:
        prompt = build_tutor_system_prompt(
            subject="Quantum Computing",
            learning_mode="Exam Preparation Mode",
            difficulty="Advanced",
            academic_level="Postgraduate",
            explanation_style="Deep Technical & First-Principles",
            exam_mark_format="7 Marks",
            has_pdf_context=True,
        )
        self.assertIn("Quantum Computing", prompt)
        self.assertIn("7 Marks", prompt)
        self.assertIn("Advanced", prompt)
        self.assertIn("From Uploaded Document", prompt)
        self.assertGreaterEqual(len(get_suggested_questions("Mathematics", "Learn Mode")), 3)

    def test_gemini_error_mapping(self) -> None:
        client = GeminiClient(api_key="", model="gemini-3.5-flash-lite")
        with self.assertRaises(GeminiServiceError) as ctx_missing:
            client.generate_text(system_instruction="hi", contents="hello")
        self.assertEqual(ctx_missing.exception.error_type, "missing_key")

        req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")
        resp_401 = httpx.Response(401, request=req)
        err_401 = map_gemini_exception(
            ix_errors.AuthenticationError("Unauthorized", response=resp_401, body={}),
            "gemini-3.5-flash-lite",
        )
        self.assertEqual(err_401.error_type, "auth")

        resp_429 = httpx.Response(429, request=req)
        err_429 = map_gemini_exception(
            ix_errors.RateLimitError("Quota exceeded", response=resp_429, body={}),
            "gemini-4-argon",
        )
        self.assertEqual(err_429.error_type, "quota")

        resp_503 = httpx.Response(503, request=req)
        err_503 = map_gemini_exception(
            ix_errors.InternalServerError("High demand", response=resp_503, body={}),
            "gemini-4-hydrogen",
        )
        self.assertEqual(err_503.error_type, "unavailable")

        err_net = map_gemini_exception(
            ix_errors.APIConnectionError(request=req),
            "gemini-3.5-flash-lite",
        )
        self.assertEqual(err_net.error_type, "network")

    def test_quiz_grading_mocked(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        try:
            db = DatabaseManager(Path(tmp.name) / "q.db")
            mock_gemini = MagicMock(spec=GeminiClient)
            qm = QuizManager(db, mock_gemini)
            questions = [
                MCQItem(
                    question="What is the time complexity of binary search?",
                    options=["O(1)", "O(log n)", "O(n)", "O(n log n)"],
                    correct_index=1,
                    explanation="Each comparison halves the search space.",
                )
            ]
            result = qm.grade_and_save(
                questions=questions,
                user_answers={0: 1},
                conversation_id=None,
                subject="Data Structures and Algorithms",
                topic="Binary Search",
                difficulty="Beginner",
            )
            self.assertEqual(result.score, 1)
            self.assertEqual(result.percentage, 100.0)
            self.assertEqual(len(db.get_quiz_history()), 1)
        finally:
            tmp.cleanup()


class TestStreamlitUI(unittest.TestCase):
    def test_app_renders_and_navigates(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()
        self.assertFalse(at.exception, f"App raised exception on load: {at.exception}")

        # Switch to Quiz Lab and Dashboard via main_nav_radio
        at.radio(key="main_nav_radio").set_value("🎯 Quiz Lab").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Interactive Quiz Lab" in md.value for md in at.markdown))

        at.radio(key="main_nav_radio").set_value("📊 Dashboard").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Learning Progress Dashboard" in md.value for md in at.markdown))

        # Test empty chat input guard back in Chat view
        at.radio(key="main_nav_radio").set_value("💬 Tutor Chat").run()
        at.chat_input(key="main_chat_input").set_value("   ").run()
        self.assertTrue(any("non-empty" in w.value.lower() for w in at.warning))


@unittest.skipUnless(
    os.getenv("RUN_LIVE_GEMINI_TESTS") == "1",
    "Set RUN_LIVE_GEMINI_TESTS=1 to run live Gemini API integration tests.",
)
class TestLiveGeminiIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = get_config()
        self.assertTrue(self.cfg.has_api_key, "Valid GEMINI_API_KEY required in .env")
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(Path(self.tmp_dir.name) / "live.db")
        self.gemini = GeminiClient(api_key=self.cfg.api_key, model=self.cfg.model)
        self.tutor = TutorService(self.db, self.gemini)
        self.quiz = QuizManager(self.db, self.gemini)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_live_connectivity_and_multiturn_and_pdf_and_quiz(self) -> None:
        ok, msg = self.gemini.health_check(self.cfg.model)
        self.assertTrue(ok, msg)

        conv = self.db.create_conversation(subject="Physics", learning_mode="Doubt-Solving Mode")
        settings = TutorSettings(
            subject="Physics",
            learning_mode="Doubt-Solving Mode",
            difficulty="Beginner",
            model=self.cfg.model,
        )
        reply1 = self.tutor.generate_chat_turn(
            conversation_id=conv["id"],
            user_message="Why does an object in circular motion accelerate even at constant speed?",
            settings=settings,
        )
        self.assertGreater(len(reply1), 40)

        # Follow-up verifies multi-turn context replay
        reply2 = self.tutor.generate_chat_turn(
            conversation_id=conv["id"],
            user_message="What is the direction of that acceleration called?",
            settings=settings,
        )
        self.assertIn("centripetal", reply2.lower())

        # PDF Q&A
        pdf_bytes = _build_minimal_pdf(
            ["Project Orion uses a specialized flux capacitor rated at 42 megawatts."]
        )
        doc: ProcessedDocument = extract_pdf(pdf_bytes, filename="orion_spec.pdf")
        pdf_reply = self.tutor.generate_chat_turn(
            conversation_id=conv["id"],
            user_message="According to the uploaded PDF, what is Project Orion rated at?",
            settings=settings,
            active_doc=doc,
        )
        self.assertIn("42", pdf_reply)

        # Quiz generation + grading
        mcqs = self.quiz.generate_quiz(
            subject="Python Programming",
            topic="Lists and Dictionaries",
            difficulty="Beginner",
            num_questions=3,
            model=self.cfg.model,
        )
        self.assertEqual(len(mcqs), 3)
        graded = self.quiz.grade_and_save(
            questions=mcqs,
            user_answers={0: mcqs[0].correct_index, 1: mcqs[1].correct_index, 2: 0},
            conversation_id=conv["id"],
            subject="Python Programming",
            topic="Lists and Dictionaries",
            difficulty="Beginner",
        )
        self.assertGreaterEqual(graded.score, 2)


if __name__ == "__main__":
    unittest.main()
