"""Sidebar navigation, learning controls, PDF upload, and conversation history."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import (
    ACADEMIC_LEVELS,
    DIFFICULTY_LEVELS,
    EXAM_MARK_FORMATS,
    EXPLANATION_STYLES,
    LEARNING_MODES,
    SUBJECTS,
    SUPPORTED_GEMINI_MODELS,
    get_config,
)
from database import DatabaseError, DatabaseManager
from gemini_client import GeminiClient, GeminiServiceError
from pdf_processor import PDFProcessingError, extract_pdf
from tutor import TutorService, TutorSettings


def _clear_widget_setting_keys() -> None:
    """Clear bound sidebar widget keys so newly loaded conversation settings take effect."""
    for key in (
        "sidebar_subject_select",
        "sidebar_custom_subject",
        "sidebar_mode_select",
        "sidebar_exam_marks",
        "sidebar_difficulty",
        "sidebar_academic_level",
        "sidebar_style",
    ):
        st.session_state.pop(key, None)


def _sync_settings_to_db(db: DatabaseManager, conv_id: str, settings: TutorSettings) -> None:
    """Persist sidebar setting changes onto the active conversation."""
    try:
        db.update_conversation_settings(
            conv_id,
            subject=settings.subject,
            learning_mode=settings.learning_mode,
            difficulty=settings.difficulty,
            academic_level=settings.academic_level,
            explanation_style=settings.explanation_style,
        )
    except DatabaseError as exc:
        st.sidebar.warning(f"Could not save session settings: {exc}")


def render_sidebar(
    db: DatabaseManager,
    gemini: GeminiClient,
    tutor: TutorService,
) -> tuple[TutorSettings, str | None]:
    """Render sidebar controls and return `(active_settings, triggered_pdf_action)`."""
    cfg = get_config()
    triggered_action: str | None = None

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.2rem 0 0.7rem 0;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #f8fafc;">
                    🎓 AI Tutor
                </div>
                <div style="font-size: 0.78rem; color: #94a3b8;">
                    Intelligent Personal Learning Assistant
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # API Key status indicator (never exposes key value)
        if cfg.has_api_key:
            st.caption("🟢 Gemini API key loaded from `.env`")
        else:
            st.error("🔴 `GEMINI_API_KEY` missing in `.env`. Add your key to enable AI responses.")

        # New Chat button
        col_new, col_test = st.columns([1.2, 1])
        with col_new:
            if st.button("➕ New Chat", use_container_width=True, type="primary"):
                new_conv = db.create_conversation(
                    title="New Learning Session",
                    subject=st.session_state.get("active_subject", "Mathematics"),
                    learning_mode=st.session_state.get("active_mode", "Learn Mode"),
                    difficulty=st.session_state.get("active_difficulty", "Intermediate"),
                    academic_level=st.session_state.get(
                        "active_academic_level", ACADEMIC_LEVELS[1]
                    ),
                    explanation_style=st.session_state.get(
                        "active_style", EXPLANATION_STYLES[0]
                    ),
                )
                st.session_state["active_conversation_id"] = new_conv["id"]
                st.session_state["active_tab"] = "Chat"
                st.session_state["main_nav_radio"] = "💬 Tutor Chat"
                _clear_widget_setting_keys()
                st.rerun()

        with col_test:
            if st.button("🔌 Test API", use_container_width=True):
                with st.spinner("Checking..."):
                    ok, msg = gemini.health_check(
                        model=st.session_state.get("active_model", cfg.model)
                    )
                st.session_state["api_health_feedback"] = (ok, msg)

        if "api_health_feedback" in st.session_state:
            ok, msg = st.session_state.pop("api_health_feedback")
            if ok:
                st.success(msg)
            else:
                st.error(msg)

        st.divider()

        # ------------------------------------------------------------------
        # Subject Selection (with Custom Subject Support)
        # ------------------------------------------------------------------
        st.markdown("### 📚 Subject & Mode")

        current_subject = st.session_state.get("active_subject", "Mathematics")
        is_custom = current_subject not in SUBJECTS
        select_default = "Other" if is_custom else current_subject

        selected_subject_choice = st.selectbox(
            "Subject",
            options=SUBJECTS,
            index=SUBJECTS.index(select_default),
            key="sidebar_subject_select",
        )

        if selected_subject_choice == "Other":
            custom_subject = st.text_input(
                "Enter custom subject",
                value=current_subject if is_custom else "",
                placeholder="e.g., Quantum Computing, Organic Synthesis...",
                key="sidebar_custom_subject",
            ).strip()
            active_subject = custom_subject or "Other"
        else:
            active_subject = selected_subject_choice

        # Learning Mode
        mode_names = list(LEARNING_MODES.keys())
        current_mode = st.session_state.get("active_mode", "Learn Mode")
        if current_mode not in mode_names:
            current_mode = "Learn Mode"

        active_mode = st.selectbox(
            "Learning Mode",
            options=mode_names,
            index=mode_names.index(current_mode),
            format_func=lambda m: f"{LEARNING_MODES[m]['icon']} {m}",
            key="sidebar_mode_select",
        )
        st.caption(LEARNING_MODES[active_mode]["description"])

        exam_mark_format = st.session_state.get("exam_mark_format", "5 Marks")
        if active_mode == "Exam Preparation Mode":
            exam_mark_format = st.radio(
                "Exam Answer Format",
                options=EXAM_MARK_FORMATS,
                index=EXAM_MARK_FORMATS.index(exam_mark_format)
                if exam_mark_format in EXAM_MARK_FORMATS
                else 1,
                horizontal=True,
                key="sidebar_exam_marks",
            )

        # ------------------------------------------------------------------
        # Personalization
        # ------------------------------------------------------------------
        with st.expander("🎯 Personalization & Model", expanded=False):
            current_diff = st.session_state.get("active_difficulty", "Intermediate")
            active_difficulty = st.select_slider(
                "Depth & Complexity",
                options=DIFFICULTY_LEVELS,
                value=current_diff if current_diff in DIFFICULTY_LEVELS else "Intermediate",
                key="sidebar_difficulty",
            )

            current_acad = st.session_state.get("active_academic_level", ACADEMIC_LEVELS[1])
            active_academic_level = st.selectbox(
                "Academic Level",
                options=ACADEMIC_LEVELS,
                index=ACADEMIC_LEVELS.index(current_acad)
                if current_acad in ACADEMIC_LEVELS
                else 1,
                key="sidebar_academic_level",
            )

            current_style = st.session_state.get("active_style", EXPLANATION_STYLES[0])
            active_style = st.selectbox(
                "Explanation Style",
                options=EXPLANATION_STYLES,
                index=EXPLANATION_STYLES.index(current_style)
                if current_style in EXPLANATION_STYLES
                else 0,
                key="sidebar_style",
            )

            model_options = list(dict.fromkeys([cfg.model, *SUPPORTED_GEMINI_MODELS]))
            current_model = st.session_state.get("active_model", cfg.model)
            if current_model not in model_options:
                model_options.insert(0, current_model)
            active_model = st.selectbox(
                "Gemini Model",
                options=model_options,
                index=model_options.index(current_model),
                key="sidebar_model",
                help="Defaults to GEMINI_MODEL from .env. Switch here anytime.",
            )

        # Persist updated settings into session_state & active DB conversation
        prev_tuple = (
            st.session_state.get("active_subject"),
            st.session_state.get("active_mode"),
            st.session_state.get("active_difficulty"),
            st.session_state.get("active_academic_level"),
            st.session_state.get("active_style"),
        )
        new_tuple = (
            active_subject,
            active_mode,
            active_difficulty,
            active_academic_level,
            active_style,
        )
        st.session_state["active_subject"] = active_subject
        st.session_state["active_mode"] = active_mode
        st.session_state["active_difficulty"] = active_difficulty
        st.session_state["active_academic_level"] = active_academic_level
        st.session_state["active_style"] = active_style
        st.session_state["exam_mark_format"] = exam_mark_format
        st.session_state["active_model"] = active_model

        active_conv_id = st.session_state.get("active_conversation_id")
        settings = TutorSettings(
            subject=active_subject,
            learning_mode=active_mode,
            difficulty=active_difficulty,
            academic_level=active_academic_level,
            explanation_style=active_style,
            exam_mark_format=exam_mark_format,
            model=active_model,
        )

        if active_conv_id and prev_tuple != new_tuple:
            _sync_settings_to_db(db, active_conv_id, settings)

        st.divider()

        # ------------------------------------------------------------------
        # PDF Document Learning
        # ------------------------------------------------------------------
        st.markdown("### 📄 PDF Document Study")
        uploaded_file = st.file_uploader(
            "Upload study notes or textbook (PDF)",
            type=["pdf"],
            accept_multiple_files=False,
            key="pdf_uploader_widget",
        )

        if uploaded_file is not None:
            current_doc = st.session_state.get("active_pdf_doc")
            file_signature = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("loaded_pdf_signature") != file_signature:
                try:
                    with st.spinner(f"Extracting text from {uploaded_file.name}..."):
                        doc = extract_pdf(uploaded_file.getvalue(), filename=uploaded_file.name)
                    st.session_state["active_pdf_doc"] = doc
                    st.session_state["loaded_pdf_signature"] = file_signature
                    try:
                        db.save_document_record(
                            doc_id=doc.doc_id,
                            conversation_id=active_conv_id,
                            filename=doc.filename,
                            page_count=doc.page_count,
                            char_count=doc.char_count,
                            chunk_count=doc.chunk_count,
                        )
                    except DatabaseError:
                        pass
                    st.success(
                        f"Loaded **{doc.filename}** ({doc.page_count} pages, {doc.chunk_count} chunks)"
                    )
                except PDFProcessingError as exc:
                    st.error(str(exc))

        active_doc = st.session_state.get("active_pdf_doc")
        if active_doc is not None:
            st.info(
                f"📎 Active PDF: **{active_doc.filename}**\n\n"
                f"{active_doc.page_count} pages · {active_doc.chunk_count} chunks"
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("📝 Summarize", use_container_width=True):
                    triggered_action = "summarize"
                if st.button("🗒️ Notes", use_container_width=True):
                    triggered_action = "revision_notes"
            with c2:
                if st.button("📌 Topics", use_container_width=True):
                    triggered_action = "topics"
                if st.button("🎯 PDF Quiz", use_container_width=True):
                    triggered_action = "quiz_from_pdf"

            if st.button("❌ Remove PDF Context", use_container_width=True):
                st.session_state.pop("active_pdf_doc", None)
                st.session_state.pop("loaded_pdf_signature", None)
                st.rerun()

        st.divider()

        # ------------------------------------------------------------------
        # Conversation History
        # ------------------------------------------------------------------
        st.markdown("### 💬 Conversation History")
        try:
            conversations = db.list_conversations()
        except DatabaseError as exc:
            st.error(str(exc))
            conversations = []

        if not conversations:
            st.caption("No saved conversations yet.")
        else:
            for conv in conversations:
                is_active = conv["id"] == active_conv_id
                prefix = "▶ " if is_active else ""
                label = f"{prefix}{conv['title']}"
                btn_type = "primary" if is_active else "secondary"
                if st.button(
                    label,
                    key=f"conv_select_{conv['id']}",
                    use_container_width=True,
                    type=btn_type,
                    help=f"{conv['subject']} · {conv['learning_mode']} ({conv['message_count']} msgs)",
                ):
                    st.session_state["active_conversation_id"] = conv["id"]
                    st.session_state["active_subject"] = conv["subject"]
                    st.session_state["active_mode"] = conv["learning_mode"]
                    st.session_state["active_difficulty"] = conv["difficulty"]
                    st.session_state["active_academic_level"] = conv["academic_level"]
                    st.session_state["active_style"] = conv["explanation_style"]
                    st.session_state["active_tab"] = "Chat"
                    st.session_state["main_nav_radio"] = "💬 Tutor Chat"
                    _clear_widget_setting_keys()
                    st.rerun()

            if active_conv_id:
                active_conv = next(
                    (c for c in conversations if c["id"] == active_conv_id), None
                )
                if active_conv:
                    with st.expander("⚙️ Manage Current Chat", expanded=False):
                        new_name = st.text_input(
                            "Rename conversation",
                            value=active_conv["title"],
                            key=f"rename_input_{active_conv_id}",
                        )
                        rc1, rc2 = st.columns(2)
                        with rc1:
                            if st.button("💾 Rename", use_container_width=True):
                                if new_name.strip():
                                    db.rename_conversation(active_conv_id, new_name.strip())
                                    st.rerun()
                                else:
                                    st.warning("Title cannot be empty.")
                        with rc2:
                            if st.button("🗑️ Delete", use_container_width=True):
                                db.delete_conversation(active_conv_id)
                                remaining = db.list_conversations()
                                if remaining:
                                    nxt = remaining[0]
                                    st.session_state["active_conversation_id"] = nxt["id"]
                                    st.session_state["active_subject"] = nxt["subject"]
                                    st.session_state["active_mode"] = nxt["learning_mode"]
                                    st.session_state["active_difficulty"] = nxt["difficulty"]
                                else:
                                    created = db.create_conversation()
                                    st.session_state["active_conversation_id"] = created["id"]
                                _clear_widget_setting_keys()
                                st.rerun()

    # Handle immediate PDF study action triggered from sidebar
    if triggered_action in ("summarize", "topics", "revision_notes") and active_doc is not None and active_conv_id:
        try:
            with st.spinner("Analyzing PDF with Gemini..."):
                tutor.run_pdf_study_action(
                    action=triggered_action,  # type: ignore[arg-type]
                    conversation_id=active_conv_id,
                    doc=active_doc,
                    settings=settings,
                )
            st.rerun()
        except GeminiServiceError as exc:
            st.session_state["chat_error_banner"] = exc.user_message
        except Exception as exc:
            st.session_state["chat_error_banner"] = f"Could not process PDF action: {exc}"

    return settings, triggered_action
