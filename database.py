"""SQLite persistence layer for conversations, messages, quiz scores, and PDF metadata."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH


class DatabaseError(Exception):
    """Raised when a SQLite persistence operation fails."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Manages SQLite schema initialization and CRUD operations."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def init_db(self) -> None:
        """Create required database tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    subject TEXT NOT NULL DEFAULT 'Mathematics',
                    learning_mode TEXT NOT NULL DEFAULT 'Learn Mode',
                    difficulty TEXT NOT NULL DEFAULT 'Intermediate',
                    academic_level TEXT NOT NULL DEFAULT 'Undergraduate / B.Tech / B.Sc',
                    explanation_style TEXT NOT NULL DEFAULT 'Balanced & Intuitive',
                    last_interaction_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    subject TEXT,
                    learning_mode TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, id);

                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    subject TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'topic',
                    score INTEGER NOT NULL,
                    total_questions INTEGER NOT NULL,
                    percentage REAL NOT NULL,
                    details_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    summary TEXT,
                    topics_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Conversation CRUD
    # ------------------------------------------------------------------

    def create_conversation(
        self,
        title: str = "New Learning Session",
        subject: str = "Mathematics",
        learning_mode: str = "Learn Mode",
        difficulty: str = "Intermediate",
        academic_level: str = "Undergraduate / B.Tech / B.Sc",
        explanation_style: str = "Balanced & Intuitive",
    ) -> dict[str, Any]:
        """Create and persist a new conversation."""
        conv_id = str(uuid.uuid4())
        now = _utc_now()
        clean_title = (title or "New Learning Session").strip()[:120]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    id, title, subject, learning_mode, difficulty,
                    academic_level, explanation_style, last_interaction_id,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    conv_id,
                    clean_title,
                    subject,
                    learning_mode,
                    difficulty,
                    academic_level,
                    explanation_style,
                    now,
                    now,
                ),
            )
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def list_conversations(self) -> list[dict[str, Any]]:
        """Return all conversations ordered by most recently updated."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.*,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch a single conversation by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def rename_conversation(self, conversation_id: str, new_title: str) -> bool:
        """Rename an existing conversation."""
        clean_title = new_title.strip()[:120]
        if not clean_title:
            return False
        now = _utc_now()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, now, conversation_id),
            )
            return cursor.rowcount > 0

    def update_conversation_settings(
        self,
        conversation_id: str,
        *,
        subject: str | None = None,
        learning_mode: str | None = None,
        difficulty: str | None = None,
        academic_level: str | None = None,
        explanation_style: str | None = None,
        last_interaction_id: str | None = None,
        clear_interaction_id: bool = False,
    ) -> bool:
        """Update metadata settings for a conversation."""
        updates: list[str] = []
        params: list[Any] = []

        if subject is not None:
            updates.append("subject = ?")
            params.append(subject)
        if learning_mode is not None:
            updates.append("learning_mode = ?")
            params.append(learning_mode)
        if difficulty is not None:
            updates.append("difficulty = ?")
            params.append(difficulty)
        if academic_level is not None:
            updates.append("academic_level = ?")
            params.append(academic_level)
        if explanation_style is not None:
            updates.append("explanation_style = ?")
            params.append(explanation_style)
        if clear_interaction_id:
            updates.append("last_interaction_id = NULL")
        elif last_interaction_id is not None:
            updates.append("last_interaction_id = ?")
            params.append(last_interaction_id)

        if not updates:
            return False

        updates.append("updated_at = ?")
        params.append(_utc_now())
        params.append(conversation_id)

        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            return cursor.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and cascade-delete its messages."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Message CRUD
    # ------------------------------------------------------------------

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        subject: str | None = None,
        learning_mode: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append a chat message to a conversation and update its timestamp."""
        now = _utc_now()
        metadata_json = json.dumps(metadata) if metadata else None
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, subject,
                    learning_mode, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    subject,
                    learning_mode,
                    metadata_json,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            return int(cursor.lastrowid)

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        """Retrieve ordered messages for a conversation."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if item.get("metadata_json"):
                try:
                    item["metadata"] = json.loads(item["metadata_json"])
                except json.JSONDecodeError:
                    item["metadata"] = {}
            else:
                item["metadata"] = {}
            messages.append(item)
        return messages

    def delete_last_assistant_message(self, conversation_id: str) -> bool:
        """Remove the most recent assistant message for response regeneration."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, role FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            if not row or row["role"] != "assistant":
                return False
            conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
            conn.execute(
                "UPDATE conversations SET updated_at = ?, last_interaction_id = NULL WHERE id = ?",
                (_utc_now(), conversation_id),
            )
            return True

    def clear_conversation_messages(self, conversation_id: str) -> bool:
        """Delete all messages in a conversation while keeping the conversation record."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            cursor = conn.execute(
                "UPDATE conversations SET updated_at = ?, last_interaction_id = NULL WHERE id = ?",
                (_utc_now(), conversation_id),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Quiz Persistence
    # ------------------------------------------------------------------

    def save_quiz_attempt(
        self,
        *,
        conversation_id: str | None,
        subject: str,
        topic: str,
        difficulty: str,
        source_type: str,
        score: int,
        total_questions: int,
        details: list[dict[str, Any]] | None = None,
    ) -> int:
        """Record a completed quiz attempt and its score."""
        percentage = round((score / total_questions) * 100.0, 1) if total_questions > 0 else 0.0
        details_json = json.dumps(details) if details else None
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO quiz_attempts (
                    conversation_id, subject, topic, difficulty, source_type,
                    score, total_questions, percentage, details_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    subject,
                    topic,
                    difficulty,
                    source_type,
                    score,
                    total_questions,
                    percentage,
                    details_json,
                    _utc_now(),
                ),
            )
            return int(cursor.lastrowid)

    def get_quiz_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve recent quiz attempts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM quiz_attempts
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if item.get("details_json"):
                try:
                    item["details"] = json.loads(item["details_json"])
                except json.JSONDecodeError:
                    item["details"] = []
            else:
                item["details"] = []
            results.append(item)
        return results

    # ------------------------------------------------------------------
    # PDF Document Metadata
    # ------------------------------------------------------------------

    def save_document_record(
        self,
        *,
        doc_id: str,
        conversation_id: str | None,
        filename: str,
        page_count: int,
        char_count: int,
        chunk_count: int,
        summary: str | None = None,
        topics: list[str] | None = None,
    ) -> None:
        """Persist extracted PDF metadata for analytics and tracking."""
        topics_json = json.dumps(topics) if topics else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    id, conversation_id, filename, page_count, char_count,
                    chunk_count, summary, topics_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    conversation_id,
                    filename,
                    page_count,
                    char_count,
                    chunk_count,
                    summary,
                    topics_json,
                    _utc_now(),
                ),
            )

    def list_documents(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return uploaded PDF document metadata records."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Analytics & Dashboard
    # ------------------------------------------------------------------

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Compute aggregate learning analytics for the dashboard."""
        with self._connect() as conn:
            conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            user_msg_count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE role = 'user'"
            ).fetchone()[0]
            quiz_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS quiz_count,
                    COALESCE(AVG(percentage), 0.0) AS avg_score,
                    COALESCE(MAX(percentage), 0.0) AS best_score
                FROM quiz_attempts
                """
            ).fetchone()
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

            subject_rows = conn.execute(
                """
                SELECT COALESCE(subject, 'General') AS subject, COUNT(*) AS count
                FROM messages
                WHERE role = 'user'
                GROUP BY COALESCE(subject, 'General')
                ORDER BY count DESC
                LIMIT 10
                """
            ).fetchall()

            mode_rows = conn.execute(
                """
                SELECT COALESCE(learning_mode, 'Learn Mode') AS learning_mode, COUNT(*) AS count
                FROM messages
                WHERE role = 'user'
                GROUP BY COALESCE(learning_mode, 'Learn Mode')
                ORDER BY count DESC
                """
            ).fetchall()

            recent_quizzes = conn.execute(
                """
                SELECT id, subject, topic, difficulty, score, total_questions, percentage, created_at
                FROM quiz_attempts
                ORDER BY id DESC
                LIMIT 10
                """
            ).fetchall()

        return {
            "total_conversations": int(conv_count),
            "total_messages": int(msg_count),
            "total_questions_asked": int(user_msg_count),
            "total_quizzes": int(quiz_row["quiz_count"]),
            "average_quiz_score": round(float(quiz_row["avg_score"]), 1),
            "best_quiz_score": round(float(quiz_row["best_score"]), 1),
            "total_documents": int(doc_count),
            "subject_breakdown": [dict(r) for r in subject_rows],
            "mode_breakdown": [dict(r) for r in mode_rows],
            "recent_quizzes": [dict(r) for r in recent_quizzes],
        }
