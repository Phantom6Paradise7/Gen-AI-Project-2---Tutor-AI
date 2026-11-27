"""Chat interface with streaming responses, copy buttons, regenerate, clear, and suggestions."""

from __future__ import annotations

import html
import json
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from config import LEARNING_MODES
from database import DatabaseError, DatabaseManager
from gemini_client import GeminiServiceError
from prompts import get_suggested_questions
from tutor import TutorService, TutorSettings


def _render_copy_button(text: str, key_suffix: str) -> None:
    """Render a working client-side clipboard copy button for an assistant message."""
    payload = json.dumps(text)
    btn_id = f"copy-btn-{key_suffix}"
    components.html(
        f"""
        <div style="margin: 0; padding: 0; display: flex; align-items: center;">
            <button id="{btn_id}" style="
                background: rgba(30, 41, 59, 0.85);
                color: #cbd5e1;
                border: 1px solid rgba(148, 163, 184, 0.25);
                border-radius: 7px;
                padding: 4px 11px;
                font-size: 12px;
                font-family: Inter, -apple-system, sans-serif;
                font-weight: 500;
                cursor: pointer;
                transition: all 0.15s ease;
            " onmouseover="this.style.borderColor='#3b82f6'; this.style.color='#fff';"
               onmouseout="this.style.borderColor='rgba(148,163,184,0.25)'; this.style.color='#cbd5e1';">
                📋 Copy response
            </button>
        </div>
        <script>
            (function() {{
                const btn = document.getElementById("{btn_id}");
                const text = {payload};
                if (!btn) return;
                btn.addEventListener("click", async function() {{
                    let copied = false;
                    try {{
                        if (navigator.clipboard && window.isSecureContext) {{
                            await navigator.clipboard.writeText(text);
                            copied = true;
                        }}
                    }} catch (e) {{}}
                    if (!copied) {{
                        const ta = document.createElement("textarea");
                        ta.value = text;
                        ta.style.position = "fixed";
                        ta.style.left = "-9999px";
                        document.body.appendChild(ta);
                        ta.select();
                        try {{
                            copied = document.execCommand("copy");
                        }} catch (e) {{}}
                        document.body.removeChild(ta);
                    }}
                    btn.innerText = copied ? "✓ Copied!" : "⚠ Select & copy manually";
                    btn.style.borderColor = copied ? "#10b981" : "#f59e0b";
                    btn.style.color = copied ? "#6ee7b7" : "#fcd34d";
                    setTimeout(() => {{
                        btn.innerText = "📋 Copy response";
                        btn.style.borderColor = "rgba(148, 163, 184, 0.25)";
                        btn.style.color = "#cbd5e1";
                    }}, 2000);
                }});
            }})();
        </script>
        """,
        height=36,
    )


def _execute_tutor_turn(
    tutor: TutorService,
    conversation_id: str,
    prompt: str,
    settings: TutorSettings,
    active_doc: Any,
) -> None:
    """Display user bubble and stream AI tutor response into chat."""
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            with st.spinner("Thinking through the explanation..."):
                stream_gen = tutor.stream_chat_turn(
                    conversation_id=conversation_id,
                    user_message=prompt,
                    settings=settings,
                    active_doc=active_doc,
                    persist_user_message=True,
                )
                st.write_stream(stream_gen)
        except ValueError as exc:
            st.warning(str(exc))
            return
        except GeminiServiceError as exc:
            st.session_state["chat_error_banner"] = exc.user_message
            st.error(exc.user_message)
            return
        except DatabaseError as exc:
            st.session_state["chat_error_banner"] = str(exc)
            st.error(str(exc))
            return
        except Exception as exc:
            msg = f"An unexpected error occurred while generating a response: {exc}"
            st.session_state["chat_error_banner"] = msg
            st.error(msg)
            return

    st.rerun()


def _execute_regenerate(
    tutor: TutorService,
    conversation_id: str,
    settings: TutorSettings,
    active_doc: Any,
) -> None:
    """Regenerate the most recent assistant response."""
    with st.chat_message("assistant", avatar="🤖"):
        try:
            with st.spinner("Regenerating a fresh explanation..."):
                stream_gen = tutor.regenerate_last_response(
                    conversation_id=conversation_id,
                    settings=settings,
                    active_doc=active_doc,
                )
                st.write_stream(stream_gen)
        except ValueError as exc:
            st.warning(str(exc))
            return
        except GeminiServiceError as exc:
            st.session_state["chat_error_banner"] = exc.user_message
            st.error(exc.user_message)
            return
        except Exception as exc:
            msg = f"Failed to regenerate response: {exc}"
            st.session_state["chat_error_banner"] = msg
            st.error(msg)
            return

    st.rerun()


def render_chat_interface(
    db: DatabaseManager,
    tutor: TutorService,
    settings: TutorSettings,
) -> None:
    """Render the main interactive tutoring chat view."""
    conv_id = st.session_state.get("active_conversation_id")
    if not conv_id:
        st.error("No active conversation found. Click 'New Chat' in the sidebar.")
        return

    try:
        conv = db.get_conversation(conv_id)
        messages = db.get_messages(conv_id)
    except DatabaseError as exc:
        st.error(f"Database error while loading conversation: {exc}")
        return

    if not conv:
        st.warning("Selected conversation was not found. Creating a fresh session.")
        created = db.create_conversation()
        st.session_state["active_conversation_id"] = created["id"]
        st.rerun()
        return

    active_doc = st.session_state.get("active_pdf_doc")
    mode_icon = LEARNING_MODES.get(settings.learning_mode, {}).get("icon", "📘")

    # Hero Context Banner
    pdf_badge = (
        f"<span class='tutor-badge green'>📄 {html.escape(active_doc.filename)}</span>"
        if active_doc is not None
        else ""
    )
    exam_badge = (
        f"<span class='tutor-badge amber'>📝 {html.escape(settings.exam_mark_format)}</span>"
        if settings.learning_mode == "Exam Preparation Mode"
        else ""
    )
    st.markdown(
        f"""
        <div class="tutor-hero">
            <div>
                <h2 class="tutor-hero-title">🎓 {html.escape(conv['title'])}</h2>
                <p class="tutor-hero-subtitle">
                    {html.escape(settings.academic_level)} · Style: {html.escape(settings.explanation_style)}
                </p>
            </div>
            <div class="tutor-badges">
                <span class="tutor-badge">📚 {html.escape(settings.subject)}</span>
                <span class="tutor-badge purple">{mode_icon} {html.escape(settings.learning_mode)}</span>
                <span class="tutor-badge">🎯 {html.escape(settings.difficulty)}</span>
                {exam_badge}
                {pdf_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Display persistent error banner if a prior operation set one
    if "chat_error_banner" in st.session_state:
        st.error(st.session_state.pop("chat_error_banner"))

    # Action Toolbar
    has_assistant_reply = any(m["role"] == "assistant" for m in messages)
    has_any_messages = len(messages) > 0

    tb1, tb2, tb3 = st.columns([1.2, 1.1, 2.2])
    with tb1:
        regen_clicked = st.button(
            "🔄 Regenerate Reply",
            disabled=not has_assistant_reply,
            use_container_width=True,
            key="btn_regenerate_reply",
        )
    with tb2:
        clear_clicked = st.button(
            "🧹 Clear Chat",
            disabled=not has_any_messages,
            use_container_width=True,
            key="btn_clear_chat",
        )
    with tb3:
        st.caption(
            f"Model: `{settings.model}` · Context preserved in SQLite ({len(messages)} messages)"
        )

    if clear_clicked:
        try:
            db.clear_conversation_messages(conv_id)
            st.rerun()
        except DatabaseError as exc:
            st.error(f"Could not clear chat: {exc}")

    # Dedicated Code Debugging Helper when in Code Learning Mode
    queued_prompt: str | None = st.session_state.pop("queued_chat_prompt", None)

    if settings.learning_mode == "Code Learning Mode":
        with st.expander("💻 Paste Code for Debugging & Complexity Analysis", expanded=False):
            with st.form("code_debug_form", clear_on_submit=True):
                code_lang = st.selectbox(
                    "Language",
                    options=["Python", "C++", "C", "SQL", "JavaScript", "Other"],
                    index=0,
                )
                code_snippet = st.text_area(
                    "Source Code",
                    height=160,
                    placeholder="Paste your code here...",
                )
                error_or_goal = st.text_input(
                    "Error message or what you want to understand (optional)",
                    placeholder="e.g., Getting IndexError / TLE / explain time & space complexity",
                )
                submit_code = st.form_submit_button(
                    "🔍 Analyze & Debug Code",
                    type="primary",
                    use_container_width=True,
                )
            if submit_code:
                if not code_snippet.strip():
                    st.warning("Please paste some code before submitting.")
                else:
                    goal_text = (
                        error_or_goal.strip()
                        or "Debug this code, explain any errors or edge cases, show the corrected version, and analyze time & space complexity."
                    )
                    queued_prompt = (
                        f"Language: {code_lang}\n"
                        f"Goal / Issue: {goal_text}\n\n"
                        f"```{code_lang.lower()}\n{code_snippet.strip()}\n```"
                    )

    # Render Chat History
    if not messages and not queued_prompt and not regen_clicked:
        st.markdown(
            """
            <div class="tutor-card">
                <h4 style="margin-top:0;">👋 Ready to learn together!</h4>
                <p style="margin-bottom:0.4rem;">
                    Ask any question below, paste code to debug, upload a PDF in the sidebar,
                    or click a suggested starter prompt to begin.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for idx, msg in enumerate(messages):
            avatar = "🧑‍🎓" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                meta = msg.get("metadata") or {}
                meta_parts = [
                    msg.get("subject") or settings.subject,
                    msg.get("learning_mode") or settings.learning_mode,
                    str(msg.get("created_at", ""))[:19].replace("T", " "),
                ]
                if meta.get("pdf_pages"):
                    pages_str = ", ".join(str(p) for p in meta["pdf_pages"][:6])
                    meta_parts.append(f"PDF pp. {pages_str}")
                st.markdown(
                    f"<div class='msg-meta'>{' · '.join(html.escape(p) for p in meta_parts if p)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    _render_copy_button(msg["content"], key_suffix=f"{conv_id[:8]}_{msg['id']}_{idx}")

    # Handle Regenerate right inside chat stream
    if regen_clicked:
        _execute_regenerate(tutor, conv_id, settings, active_doc)
        return

    # Suggested Questions (clickable pills)
    suggestions = get_suggested_questions(
        settings.subject,
        settings.learning_mode,
        has_pdf=active_doc is not None,
    )
    st.markdown("**💡 Suggested Prompts**")
    sug_cols = st.columns(len(suggestions))
    for i, suggestion in enumerate(suggestions):
        with sug_cols[i]:
            if st.button(
                suggestion,
                key=f"suggested_q_{i}_{conv_id[:8]}",
                use_container_width=True,
            ):
                queued_prompt = suggestion

    # Bottom Chat Input
    user_input = st.chat_input(
        placeholder=f"Ask your {settings.subject} question ({settings.learning_mode})...",
        key="main_chat_input",
    )

    if user_input is not None:
        if not user_input.strip():
            st.warning("Please type a non-empty message before sending.")
        else:
            queued_prompt = user_input.strip()

    if queued_prompt:
        _execute_tutor_turn(tutor, conv_id, queued_prompt, settings, active_doc)
