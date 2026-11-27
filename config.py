"""Configuration management for AI Tutor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
CSS_PATH = ASSETS_DIR / "style.css"
DB_PATH = DATA_DIR / "ai_tutor.db"

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables from .env without overriding externally set env vars
load_dotenv(BASE_DIR / ".env", override=False)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"

SUPPORTED_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
]

SUBJECTS = [
    "Mathematics",
    "Physics",
    "Chemistry",
    "Computer Science",
    "Python Programming",
    "C Programming",
    "C++ Programming",
    "Data Structures and Algorithms",
    "Database Management Systems",
    "Operating Systems",
    "Computer Networks",
    "Engineering Subjects",
    "General Knowledge",
    "Other",
]

LEARNING_MODES = {
    "Learn Mode": {
        "short": "Learn",
        "icon": "📘",
        "description": "Build concepts from first principles with terminology, intuition, examples, and summaries.",
    },
    "Doubt-Solving Mode": {
        "short": "Doubt-Solving",
        "icon": "💡",
        "description": "Step-by-step explanations of tricky questions, formulas, and common misconceptions.",
    },
    "Exam Preparation Mode": {
        "short": "Exam Prep",
        "icon": "📝",
        "description": "Structured 2, 5, and 7-mark exam answers with headings, diagrams, derivations, and conclusions.",
    },
    "Practice Mode": {
        "short": "Practice",
        "icon": "🏋️",
        "description": "Interactive practice problems with progressive hints, answer evaluation, and mistake feedback.",
    },
    "Quiz Mode": {
        "short": "Quiz",
        "icon": "🎯",
        "description": "Interactive 4-option MCQs with instant grading, explanations, and score tracking.",
    },
    "Code Learning Mode": {
        "short": "Code Lab",
        "icon": "💻",
        "description": "Programming instruction, Python/C/C++ debugging, error diagnosis, and Big-O complexity analysis.",
    },
}

EXAM_MARK_FORMATS = ["2 Marks", "5 Marks", "7 Marks"]

DIFFICULTY_LEVELS = ["Beginner", "Intermediate", "Advanced"]

ACADEMIC_LEVELS = [
    "High School",
    "Undergraduate / B.Tech / B.Sc",
    "Postgraduate",
    "Competitive Exams",
    "Self-Learner / Professional",
]

EXPLANATION_STYLES = [
    "Balanced & Intuitive",
    "Socratic (Guided Discovery)",
    "Visual & Analogy-Rich",
    "Concise & Exam-Focused",
    "Deep Technical & First-Principles",
]

# PDF processing configuration
PDF_CHUNK_SIZE = 2800
PDF_CHUNK_OVERLAP = 350
PDF_MAX_CHUNKS_PER_QUERY = 5
PDF_MAX_SUMMARY_CHUNKS = 8
PDF_MAX_FILE_SIZE_MB = 25

# Conversation context window
MAX_CHAT_HISTORY_MESSAGES = 14


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration."""

    api_key: str
    model: str
    db_path: Path

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key and self.api_key != "YOUR_API_KEY")


def get_config() -> AppConfig:
    """Load and return current environment configuration."""
    load_dotenv(BASE_DIR / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    return AppConfig(
        api_key=api_key,
        model=model,
        db_path=DB_PATH,
    )
