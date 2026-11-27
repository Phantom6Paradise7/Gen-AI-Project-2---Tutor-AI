"""Learning analytics dashboard reading persisted SQLite progress."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database import DatabaseError, DatabaseManager


def render_dashboard(db: DatabaseManager) -> None:
    """Render the student progress & analytics dashboard."""
    st.markdown("### 📊 Learning Progress Dashboard")
    st.caption(
        "Live analytics across your tutoring sessions, subjects, quiz scores, and uploaded PDFs."
    )

    try:
        stats = db.get_dashboard_stats()
        docs = db.list_documents(limit=15)
    except DatabaseError as exc:
        st.error(f"Could not load dashboard metrics: {exc}")
        return

    # Top KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Study Sessions</div>
                <div class="metric-value">{stats['total_conversations']}</div>
                <div class="metric-sub">{stats['total_questions_asked']} questions asked</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Quizzes Taken</div>
                <div class="metric-value">{stats['total_quizzes']}</div>
                <div class="metric-sub">Best score: {stats['best_quiz_score']}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Avg Quiz Score</div>
                <div class="metric-value">{stats['average_quiz_score']}%</div>
                <div class="metric-sub">Tracked in SQLite</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">PDFs Studied</div>
                <div class="metric-value">{stats['total_documents']}</div>
                <div class="metric-sub">{stats['total_messages']} total messages</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 📚 Questions by Subject")
        if stats["subject_breakdown"]:
            df_sub = pd.DataFrame(stats["subject_breakdown"]).set_index("subject")
            st.bar_chart(df_sub["count"], color="#3b82f6")
        else:
            st.info("Ask questions in the Tutor Chat to see your subject breakdown.")

    with col_right:
        st.markdown("#### 🧠 Learning Mode Usage")
        if stats["mode_breakdown"]:
            df_mode = pd.DataFrame(stats["mode_breakdown"]).set_index("learning_mode")
            st.bar_chart(df_mode["count"], color="#8b5cf6")
        else:
            st.info("Switch between Learn, Exam Prep, Practice, and Code modes to track habits.")

    st.markdown("#### 🎯 Recent Quiz Attempts")
    if stats["recent_quizzes"]:
        df_quiz = pd.DataFrame(stats["recent_quizzes"])
        df_quiz = df_quiz[
            ["created_at", "subject", "topic", "difficulty", "score", "total_questions", "percentage"]
        ].rename(
            columns={
                "created_at": "Timestamp (UTC)",
                "subject": "Subject",
                "topic": "Topic",
                "difficulty": "Level",
                "score": "Score",
                "total_questions": "Total",
                "percentage": "Accuracy %",
            }
        )
        st.dataframe(df_quiz, use_container_width=True, hide_index=True)
    else:
        st.info("No quizzes completed yet. Head to the **Quiz Lab** tab to test yourself!")

    if docs:
        st.markdown("#### 📄 Uploaded Study Documents")
        df_docs = pd.DataFrame(docs)[
            ["filename", "page_count", "chunk_count", "char_count", "created_at"]
        ].rename(
            columns={
                "filename": "Filename",
                "page_count": "Pages",
                "chunk_count": "Chunks",
                "char_count": "Characters",
                "created_at": "Uploaded (UTC)",
            }
        )
        st.dataframe(df_docs, use_container_width=True, hide_index=True)
