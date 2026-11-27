"""Interactive MCQ Quiz Lab UI with generation, grading, explanations, and score history."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database import DatabaseError, DatabaseManager
from gemini_client import GeminiServiceError
from quiz import QuizManager
from tutor import TutorSettings


def render_quiz_interface(
    db: DatabaseManager,
    quiz_manager: QuizManager,
    settings: TutorSettings,
) -> None:
    """Render the interactive Quiz Mode UI."""
    st.markdown("### 🎯 Interactive Quiz Lab")
    st.caption(
        "Generate 4-option multiple choice quizzes from any topic or your uploaded PDF, "
        "get instant grading with detailed explanations, and track your score history."
    )

    active_doc = st.session_state.get("active_pdf_doc")
    active_conv_id = st.session_state.get("active_conversation_id")

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.4, 1.4, 0.8])
        with c1:
            source_options = ["Topic-Based"]
            if active_doc is not None:
                source_options.append(f"Uploaded PDF ({active_doc.filename})")
            if st.session_state.pop("prefer_pdf_quiz", False) and len(source_options) > 1:
                st.session_state["quiz_source_select"] = source_options[1]
            elif st.session_state.get("quiz_source_select") not in source_options:
                st.session_state["quiz_source_select"] = source_options[0]
            selected_source = st.selectbox(
                "Quiz Source",
                options=source_options,
                key="quiz_source_select",
            )
            use_pdf = selected_source.startswith("Uploaded PDF") and active_doc is not None

        with c2:
            topic_input = st.text_input(
                "Topic or Focus Area",
                value="" if use_pdf else st.session_state.get("quiz_topic_input", ""),
                placeholder=(
                    f"Optional focus inside {active_doc.filename}"
                    if use_pdf
                    else f"e.g., Derivatives, Recursion, TCP/IP in {settings.subject}"
                ),
                key="quiz_topic_field",
            )

        with c3:
            num_questions = st.number_input(
                "Questions",
                min_value=3,
                max_value=10,
                value=5,
                step=1,
                key="quiz_num_questions",
            )

        btn_col1, btn_col2 = st.columns([1, 2])
        with btn_col1:
            generate_clicked = st.button(
                "✨ Generate Quiz",
                type="primary",
                use_container_width=True,
                key="btn_generate_quiz",
            )
        with btn_col2:
            st.caption(
                f"Subject: **{settings.subject}** · Level: **{settings.difficulty}** · "
                f"Model: `{settings.model}`"
            )

    if generate_clicked:
        st.session_state["prefer_pdf_quiz"] = False
        effective_topic = (
            topic_input.strip()
            or (active_doc.filename if use_pdf and active_doc else f"{settings.subject} Core Concepts")
        )
        try:
            with st.spinner("Generating customized MCQs with Gemini..."):
                questions = quiz_manager.generate_quiz(
                    subject=settings.subject,
                    topic=effective_topic,
                    difficulty=settings.difficulty,
                    num_questions=int(num_questions),
                    model=settings.model,
                    active_doc=active_doc if use_pdf else None,
                )
            st.session_state["active_quiz"] = {
                "questions": questions,
                "subject": settings.subject,
                "topic": effective_topic,
                "difficulty": settings.difficulty,
                "source_type": "pdf" if use_pdf else "topic",
            }
            st.session_state.pop("active_quiz_result", None)
            st.rerun()
        except GeminiServiceError as exc:
            st.error(exc.user_message)
        except Exception as exc:
            st.error(f"Failed to generate quiz: {exc}")

    # Render active quiz questions
    active_quiz = st.session_state.get("active_quiz")
    quiz_result = st.session_state.get("active_quiz_result")

    if active_quiz and not quiz_result:
        questions = active_quiz["questions"]
        st.markdown(
            f"#### 📝 {active_quiz['subject']} — {active_quiz['topic']} ({active_quiz['difficulty']})"
        )

        with st.form("quiz_submission_form"):
            user_answers: dict[int, int | None] = {}
            for idx, q in enumerate(questions):
                st.markdown(f"**Q{idx + 1}.** {q.question}")
                choice = st.radio(
                    f"Select an option for Question {idx + 1}",
                    options=list(range(4)),
                    format_func=lambda opt_i, opts=q.options: f"{chr(65 + opt_i)}. {opts[opt_i]}",
                    index=None,
                    key=f"quiz_q_{idx}_{len(questions)}_{active_quiz['topic']}",
                    label_visibility="collapsed",
                )
                user_answers[idx] = choice
                st.markdown("---")

            submitted = st.form_submit_button(
                "✅ Submit Answers & Grade Quiz",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            unanswered = [i + 1 for i, ans in user_answers.items() if ans is None]
            if unanswered:
                st.warning(
                    f"Please answer all questions before submitting (missing: {', '.join(map(str, unanswered))})."
                )
            else:
                try:
                    result = quiz_manager.grade_and_save(
                        questions=questions,
                        user_answers=user_answers,
                        conversation_id=active_conv_id,
                        subject=active_quiz["subject"],
                        topic=active_quiz["topic"],
                        difficulty=active_quiz["difficulty"],
                        source_type=active_quiz["source_type"],
                    )
                    st.session_state["active_quiz_result"] = result
                    st.rerun()
                except DatabaseError as exc:
                    st.error(f"Quiz graded, but could not save to database: {exc}")

    # Render graded quiz review
    if quiz_result is not None:
        badge_color = (
            "green"
            if quiz_result.percentage >= 80
            else "amber"
            if quiz_result.percentage >= 50
            else "purple"
        )
        st.markdown(
            f"""
            <div class="tutor-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.6rem;">
                    <div>
                        <h4 style="margin:0;">Quiz Results: {quiz_result.topic}</h4>
                        <p style="margin:0.2rem 0 0 0; color:#94a3b8;">
                            {quiz_result.subject} · {quiz_result.difficulty}
                        </p>
                    </div>
                    <span class="tutor-badge {badge_color}" style="font-size:1rem; padding:0.45rem 0.9rem;">
                        Score: {quiz_result.score} / {quiz_result.total_questions} ({quiz_result.percentage}%)
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for item in quiz_result.items:
            status_icon = "✅" if item.is_correct else "❌"
            with st.container(border=True):
                st.markdown(f"**{status_icon} Q{item.index + 1}. {item.question}**")
                selected_label = (
                    f"{chr(65 + item.selected_index)}. {item.options[item.selected_index]}"
                    if item.selected_index is not None
                    else "Not answered"
                )
                correct_label = f"{chr(65 + item.correct_index)}. {item.options[item.correct_index]}"
                if item.is_correct:
                    st.success(f"Your answer: **{selected_label}**")
                else:
                    st.error(f"Your answer: **{selected_label}**")
                    st.info(f"Correct answer: **{correct_label}**")
                st.markdown(f"**Explanation:** {item.explanation}")

        rc1, rc2 = st.columns(2)
        with rc1:
            if st.button("🔁 Retake Same Quiz", use_container_width=True):
                st.session_state.pop("active_quiz_result", None)
                st.rerun()
        with rc2:
            if st.button("🧹 Clear Current Quiz", use_container_width=True):
                st.session_state.pop("active_quiz", None)
                st.session_state.pop("active_quiz_result", None)
                st.rerun()

    # Recent quiz history
    st.divider()
    st.markdown("#### 📜 Quiz Score History")
    try:
        history = db.get_quiz_history(limit=15)
    except DatabaseError as exc:
        st.error(f"Could not read quiz history: {exc}")
        return

    if history:
        df = pd.DataFrame(history)[
            ["created_at", "subject", "topic", "difficulty", "source_type", "score", "total_questions", "percentage"]
        ].rename(
            columns={
                "created_at": "Date (UTC)",
                "subject": "Subject",
                "topic": "Topic",
                "difficulty": "Difficulty",
                "source_type": "Source",
                "score": "Score",
                "total_questions": "Out Of",
                "percentage": "%",
            }
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.caption("Complete a quiz above to record your scores here.")
