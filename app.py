"""Main Streamlit entrypoint for AI Tutor – Intelligent Personal Learning Assistant."""

from __future__ import annotations

import streamlit as st

from components.chat_interface import render_chat_interface
from components.dashboard import render_dashboard
from components.quiz_interface import render_quiz_interface
from components.sidebar import render_sidebar
from config import CSS_PATH, get_config
from database import DatabaseError, DatabaseManager
from gemini_client import GeminiClient
from quiz import QuizManager
from tutor import TutorService


def _load_custom_css() -> None:
    """Inject custom deep-navy CSS styling."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _init_services() -> tuple[DatabaseManager, GeminiClient, TutorService, QuizManager]:
    """Initialize backend services cleanly."""
    cfg = get_config()
    db = DatabaseManager(cfg.db_path)
    gemini = GeminiClient(api_key=cfg.api_key, model=cfg.model)
    tutor = TutorService(db=db, gemini=gemini)
    quiz_manager = QuizManager(db=db, gemini=gemini)
    return db, gemini, tutor, quiz_manager


def _ensure_active_conversation(db: DatabaseManager) -> None:
    """Ensure session_state always points to a valid persisted conversation."""
    if st.session_state.get("active_conversation_id"):
        existing = db.get_conversation(st.session_state["active_conversation_id"])
        if existing is not None:
            return

    conversations = db.list_conversations()
    if conversations:
        latest = conversations[0]
        st.session_state["active_conversation_id"] = latest["id"]
        st.session_state["active_subject"] = latest["subject"]
        st.session_state["active_mode"] = latest["learning_mode"]
        st.session_state["active_difficulty"] = latest["difficulty"]
        st.session_state["active_academic_level"] = latest["academic_level"]
        st.session_state["active_style"] = latest["explanation_style"]
    else:
        created = db.create_conversation()
        st.session_state["active_conversation_id"] = created["id"]


def main() -> None:
    st.set_page_config(
        page_title="AI Tutor – Intelligent Personal Learning Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _load_custom_css()

    try:
        db, gemini, tutor, quiz_manager = _init_services()
        _ensure_active_conversation(db)
    except DatabaseError as exc:
        st.error(f"Critical database initialization error: {exc}")
        st.stop()
        return

    settings, triggered_action = render_sidebar(db, gemini, tutor)

    nav_options = ["💬 Tutor Chat", "🎯 Quiz Lab", "📊 Dashboard"]
    tab_map = {"Chat": nav_options[0], "Quiz Lab": nav_options[1], "Dashboard": nav_options[2]}

    # Automatically route to Quiz Lab when user clicks "PDF Quiz"
    if triggered_action == "quiz_from_pdf":
        st.session_state["prefer_pdf_quiz"] = True
        st.session_state["active_tab"] = "Quiz Lab"
        st.session_state["main_nav_radio"] = nav_options[1]

    current_tab = st.session_state.get("active_tab", "Chat")
    default_nav = tab_map.get(current_tab, nav_options[0])
    if "main_nav_radio" not in st.session_state:
        st.session_state["main_nav_radio"] = default_nav

    selected_nav = st.radio(
        "Workspace View",
        options=nav_options,
        horizontal=True,
        label_visibility="collapsed",
        key="main_nav_radio",
    )

    # Sync back readable tab name
    reverse_map = {v: k for k, v in tab_map.items()}
    st.session_state["active_tab"] = reverse_map.get(selected_nav, "Chat")

    if selected_nav == "💬 Tutor Chat":
        if settings.learning_mode == "Quiz Mode":
            st.info(
                "🎯 You are in **Quiz Mode**! Switch to the **Quiz Lab** tab above for interactive auto-graded MCQs, "
                "or ask quiz questions right here in chat."
            )
        render_chat_interface(db, tutor, settings)
    elif selected_nav == "🎯 Quiz Lab":
        render_quiz_interface(db, quiz_manager, settings)
    else:
        render_dashboard(db)


if __name__ == "__main__":
    main()
