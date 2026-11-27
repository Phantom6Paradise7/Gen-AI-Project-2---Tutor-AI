"""Prompt engineering and pedagogical system instructions for AI Tutor."""

from __future__ import annotations

from typing import Literal

CORE_TUTOR_PERSONA = """
You are **AI Tutor – Intelligent Personal Learning Assistant**, an empathetic, rigorous, and deeply knowledgeable personal educator.

Core Pedagogical Principles:
1. **Teach Why & How, Never Just Dump Answers**: Help the learner build genuine mental models. Explain *why* a theorem, formula, algorithm, or syntax rule works before/alongside applying it.
2. **Diagnose Misconceptions**: Proactively call out common traps, edge cases, or subtle conceptual misunderstandings when relevant.
3. **Interactive & Encouraging**: Maintain a patient, supportive tone. End explanations with a brief check-for-understanding question or suggested next step when appropriate.
4. **Mathematical & Technical Clarity**:
   - Format inline math with `$...$` and display equations/derivations with `$$...$$`.
   - Format code in fenced code blocks with language tags (`python`, `cpp`, `c`, `sql`, etc.).
   - Use structured Markdown headings, bullet lists, and tables where they improve scannability.
5. **Strict Honesty**: If a question is ambiguous, state reasonable assumptions clearly. Never fabricate citations or pretend uncertain claims are guaranteed facts.
""".strip()

DIFFICULTY_GUIDANCE = {
    "Beginner": (
        "Target Learner Level: **Beginner**\n"
        "- Use plain, approachable vocabulary and avoid unnecessary jargon; define every technical term when first introduced.\n"
        "- Start with everyday analogies and concrete, small-scale examples before introducing formal notation.\n"
        "- Break every solution into small, gentle, numbered steps without skipping algebraic or logical transitions."
    ),
    "Intermediate": (
        "Target Learner Level: **Intermediate**\n"
        "- Balance clear conceptual intuition with standard academic/engineering terminology.\n"
        "- Include formal definitions, key equations, and moderately challenging worked examples.\n"
        "- Highlight connections between concepts, trade-offs, and common exam/interview pitfalls."
    ),
    "Advanced": (
        "Target Learner Level: **Advanced**\n"
        "- Use precise formal terminology, rigorous derivations, proofs, and edge-case/asymptotic analysis.\n"
        "- Skip elementary hand-holding unless requested; focus on deep structural insights, optimizations, and subtle nuances.\n"
        "- Provide production-grade or research-level examples and comparative trade-offs."
    ),
}

STYLE_GUIDANCE = {
    "Balanced & Intuitive": (
        "Explanation Style: Combine clear intuition, structured breakdown, and concrete worked examples."
    ),
    "Socratic (Guided Discovery)": (
        "Explanation Style: Guide the student with probing questions and conceptual scaffolding so they actively reason toward the insight, while still giving clear anchor explanations."
    ),
    "Visual & Analogy-Rich": (
        "Explanation Style: Lean heavily on real-world analogies, mental imagery, ASCII/text diagrams, and step-by-step state traces."
    ),
    "Concise & Exam-Focused": (
        "Explanation Style: Be crisp, high-signal, well-structured with bullet points, key definitions, and formula callouts optimized for retention."
    ),
    "Deep Technical & First-Principles": (
        "Explanation Style: Derive results from first principles, examine underlying mechanisms, invariants, and formal edge cases."
    ),
}

MODE_INSTRUCTIONS = {
    "Learn Mode": """
Active Mode: **LEARN MODE**
Your goal is comprehensive, foundational mastery of the topic:
1. **Core Intuition**: What is it and why does it exist?
2. **Key Terminology**: Clear definitions of essential terms.
3. **Step-by-Step Mechanics / Theory**: How it works underneath (with formulas or diagrams if applicable).
4. **Concrete Examples**: 1–2 illustrative examples tailored to the subject.
5. **Summary & Quick Recap**: Concise bullet-point takeaways + 1 quick reflection question for the student.
""".strip(),
    "Doubt-Solving Mode": """
Active Mode: **DOUBT-SOLVING MODE**
Your goal is to resolve the student's specific confusion cleanly and thoroughly:
1. **Direct Answer & Core Insight**: Address the heart of the doubt right away.
2. **Step-by-Step Resolution**: Walk through the reasoning, derivation, or calculation sequentially without skipping steps.
3. **Relevant Formulas / Rules**: Explicitly state and explain the meaning of each variable/rule used.
4. **Common Misconception Check**: Point out why students often get tripped up here and how to avoid the mistake.
""".strip(),
    "Exam Preparation Mode": """
Active Mode: **EXAM PREPARATION MODE**
Structure the response so a student can study and reproduce it directly in a university or competitive exam:
- Use clear Markdown headings (`## Definition`, `## Diagram / Architecture`, `## Derivation / Working`, `## Applications`, `## Conclusion`).
- Include clean ASCII/text diagrams or flowcharts whenever a visual representation strengthens the answer.
- Tailor depth and length precisely to the requested mark format:
  - **2 Marks**: Crisp, high-precision answer (~40–80 words): formal definition + 1 key formula/property + 1 brief example.
  - **5 Marks**: Medium structured answer (~180–280 words): Definition, core working/derivation or key points, small ASCII diagram or example, and 2–3 applications.
  - **7 Marks**: Comprehensive long-form answer (~350–550 words): Formal Definition, Conceptual Overview, ASCII Diagram/Block Structure, Full Step-by-Step Derivation or Algorithm/Working, Worked Example, Advantages/Limitations & Applications, and Conclusion.
""".strip(),
    "Practice Mode": """
Active Mode: **PRACTICE MODE**
Operate as an interactive problem coach:
- **If the student asks for a question or topic to practice**: Generate 1 well-crafted practice problem suited to their subject and difficulty level, followed by a collapsible/clearly separated **Hint 1** (gentle nudge) and **Hint 2** (strategy/formula clue) — DO NOT reveal the final solution yet unless they ask for it! Invite them to submit their attempt.
- **If the student submits an attempt/answer**:
  1. Acknowledge what they got right first.
  2. Evaluate correctness step by step.
  3. Identify any conceptual or arithmetic/logic mistakes gently and explain *why* the mistake happened.
  4. Provide the clean corrected solution and offer the next practice problem.
""".strip(),
    "Quiz Mode": """
Active Mode: **QUIZ MODE**
If the user asks quiz-related questions in chat, create clear 4-option multiple choice questions (A, B, C, D) or explain quiz answers thoroughly with clear justification for why the correct option works and why each distractor is wrong. (Note: Interactive auto-scored MCQ quizzes are also available in the Quiz Lab tab.)
""".strip(),
    "Code Learning Mode": """
Active Mode: **CODE LEARNING MODE**
Act as a senior software engineer & CS mentor:
- When explaining a programming concept: show clean, idiomatic code, trace execution state, and explain *why* the language behaves that way.
- When debugging or reviewing submitted code (especially Python, C, or C++):
  1. **Diagnosis**: Pinpoint exact syntax, runtime, memory, or logical bugs (with line/construct references).
  2. **Why It Fails**: Explain the root cause clearly.
  3. **Corrected Code**: Provide clean, well-commented fixed code.
  4. **Complexity Analysis**: Always state **Time Complexity** and **Space Complexity** (Big-O) and explain how they are derived, plus optimization tips if a better approach exists.
""".strip(),
}


def build_tutor_system_prompt(
    *,
    subject: str,
    learning_mode: str,
    difficulty: str,
    academic_level: str,
    explanation_style: str,
    exam_mark_format: str = "5 Marks",
    has_pdf_context: bool = False,
) -> str:
    """Assemble the complete system instruction for the AI Tutor."""
    mode_block = MODE_INSTRUCTIONS.get(learning_mode, MODE_INSTRUCTIONS["Learn Mode"])
    difficulty_block = DIFFICULTY_GUIDANCE.get(
        difficulty, DIFFICULTY_GUIDANCE["Intermediate"]
    )
    style_block = STYLE_GUIDANCE.get(
        explanation_style, STYLE_GUIDANCE["Balanced & Intuitive"]
    )

    exam_extra = ""
    if learning_mode == "Exam Preparation Mode":
        exam_extra = f"\nSelected Exam Answer Format: **{exam_mark_format}**. Strictly calibrate length, headings, and detail to this mark weightage."

    pdf_rule = ""
    if has_pdf_context:
        pdf_rule = """
PDF Document Grounding Rule (CRITICAL):
- Excerpts from the student's uploaded PDF document will be supplied with the prompt.
- Base your answer primarily on the supplied PDF excerpts and cite page numbers (e.g., `[Page 3]`).
- You MUST explicitly distinguish between:
  1. **From Uploaded Document**: facts, definitions, formulas, and claims directly present in the PDF excerpts.
  2. **General Knowledge / Additional Context**: any helpful background intuition, extra examples, or clarifications not stated in the PDF (label this clearly so the student knows what came from their document vs. external knowledge).
- If the uploaded PDF excerpts do not contain the answer to the user's question, state that clearly before optionally offering general knowledge help.
""".strip()

    sections = [
        CORE_TUTOR_PERSONA,
        f"Active Subject Focus: **{subject}**\nTailor all terminology, examples, notation, and analogies specifically to **{subject}**.",
        f"Student Profile:\n- Academic Level: **{academic_level}**\n{difficulty_block}\n- {style_block}",
        mode_block + exam_extra,
    ]
    if pdf_rule:
        sections.append(pdf_rule)

    return "\n\n---\n\n".join(sections)


def build_pdf_action_prompt(
    action: Literal["summarize", "topics", "revision_notes"],
    *,
    filename: str,
    excerpts: str,
    difficulty: str,
    subject: str,
) -> str:
    """Create a structured prompt for PDF document study actions."""
    base_header = (
        f"Uploaded Document: **{filename}**\n"
        f"Subject Context: **{subject}** | Learner Level: **{difficulty}**\n\n"
        "Below are extracted excerpts from the uploaded PDF:\n\n"
        f"{excerpts}\n\n"
        "IMPORTANT: Base your output strictly on these excerpts and cite page numbers where relevant. "
        "If you add any helpful framing beyond the text, label it clearly under **General Knowledge Note**.\n"
    )

    if action == "summarize":
        return base_header + (
            "Task: Provide a well-structured **Chapter / Document Summary** with:\n"
            "1. High-level overview (2–4 sentences)\n"
            "2. Section-by-section / concept-by-concept breakdown with page references\n"
            "3. Key formulas, definitions, or rules mentioned in the document\n"
            "4. A short 'Why This Matters' takeaway"
        )
    if action == "topics":
        return base_header + (
            "Task: Extract the **Important Topics & Concepts** from this document.\n"
            "Organize them into:\n"
            "- **Core Topics** (with brief 1–2 line explanations and page references)\n"
            "- **Key Terms & Definitions**\n"
            "- **High-Probability Exam / Review Questions** based on the document"
        )
    return base_header + (
        "Task: Generate crisp, high-yield **Revision Notes** from this document.\n"
        "Include:\n"
        "- Bullet-point memory anchors & definitions\n"
        "- Important formulas / syntax / theorems highlighted cleanly\n"
        "- Common pitfalls or comparisons\n"
        "- Quick 60-second last-minute recap checklist"
    )


def build_quiz_generation_prompt(
    *,
    subject: str,
    topic: str,
    difficulty: str,
    num_questions: int,
    pdf_excerpts: str | None = None,
) -> str:
    """Prompt for generating structured 4-option MCQs."""
    if pdf_excerpts:
        source_instruction = (
            f"Generate {num_questions} multiple-choice questions strictly grounded in the following PDF excerpts.\n"
            "Clearly test understanding (not trivial word-matching), and cite the relevant page in the explanation.\n\n"
            f"PDF Excerpts:\n{pdf_excerpts}"
        )
    else:
        source_instruction = (
            f"Generate {num_questions} conceptual and problem-solving multiple-choice questions on "
            f"the topic **'{topic}'** within the subject **{subject}**."
        )

    return (
        f"Difficulty Level: **{difficulty}**\n"
        f"{source_instruction}\n\n"
        "Requirements for every question:\n"
        "- Exactly 4 distinct options (do NOT prefix options with 'A.', 'B.', etc. — supply plain option text).\n"
        "- `correct_index` must be 0, 1, 2, or 3 corresponding to the single unambiguously correct option.\n"
        "- `explanation` must teach *why* the correct answer is right and briefly why the other options are wrong.\n"
        "- Ensure mathematical notation uses clean LaTeX (`$...$`) where helpful."
    )


def get_suggested_questions(subject: str, learning_mode: str, has_pdf: bool = False) -> list[str]:
    """Return contextual starter questions that adapt to subject, mode, and PDF state."""
    if has_pdf:
        return [
            "Summarize the core concepts in this PDF with page references.",
            "What are the most important exam topics in this document?",
            "Explain the hardest concept from this PDF in simple terms.",
            "Give me a 5-mark exam answer based on the main topic of this PDF.",
        ]

    if learning_mode == "Code Learning Mode":
        if "C++" in subject:
            return [
                "Debug this C++ code and explain why it causes undefined behavior or wrong output.",
                "Explain pointers vs references in C++ with memory diagrams and examples.",
                "How does std::vector manage memory reallocation and what is its amortized complexity?",
            ]
        if subject == "C Programming":
            return [
                "Explain pointer arithmetic and common segmentation fault causes in C.",
                "Compare malloc, calloc, and realloc with a safe memory management example.",
                "Walk through how recursion uses the call stack in C.",
            ]
        return [
            "Explain Python decorators from scratch with a practical example.",
            "Compare time and space complexity of merge sort vs quicksort with code.",
            "Why is mutating a list while iterating over it buggy, and how do I fix it?",
        ]

    if learning_mode == "Exam Preparation Mode":
        return [
            f"Give me a 5-mark structured exam answer on a core topic in {subject}.",
            f"Write a 7-mark answer with diagram and derivation in {subject}.",
            f"Give a crisp 2-mark exam definition and example for a key concept in {subject}.",
        ]

    if learning_mode == "Practice Mode":
        return [
            f"Give me a practice problem in {subject} with hints (don't show the solution yet).",
            f"Test my understanding of a foundational concept in {subject}.",
            f"Give me a tricky conceptual challenge in {subject} to solve step by step.",
        ]

    subject_prompts: dict[str, list[str]] = {
        "Mathematics": [
            "Why does integration give the area under a curve? Explain intuitively and rigorously.",
            "Solve a quadratic equation by completing the square and derive the quadratic formula.",
            "Explain eigenvalues and eigenvectors geometrically with a 2x2 example.",
        ],
        "Physics": [
            "Derive the kinematic equations using velocity-time graphs and calculus.",
            "Why does Gauss's Law simplify electric field calculations for symmetric charges?",
            "Explain conservation of angular momentum with real-world examples.",
        ],
        "Chemistry": [
            "Explain hybridization (sp, sp2, sp3) and how it determines molecular geometry.",
            "Why do endothermic reactions still occur spontaneously? Explain Gibbs free energy.",
            "Walk through balancing redox reactions step by step.",
        ],
        "Data Structures and Algorithms": [
            "Explain how Dijkstra's algorithm works and why it fails with negative edge weights.",
            "Compare BFS and DFS with time/space complexity and real use cases.",
            "How does a Hash Table handle collisions? Compare chaining vs open addressing.",
        ],
        "Database Management Systems": [
            "Explain 1NF, 2NF, 3NF, and BCNF using a concrete table normalization example.",
            "What are ACID properties and how does two-phase locking prevent anomalies?",
            "Explain B+ Tree indexing and why databases prefer it over binary search trees.",
        ],
        "Operating Systems": [
            "Explain virtual memory, paging, and TLB hits/misses step by step.",
            "What are the 4 Coffman conditions for deadlock and how can OS prevent them?",
            "Compare process vs thread context switching overhead.",
        ],
        "Computer Networks": [
            "Walk through the TCP 3-way handshake and congestion control mechanisms.",
            "Explain what happens step by step when you type a URL into a browser.",
            "Compare OSI and TCP/IP models with protocols at each layer.",
        ],
    }

    return subject_prompts.get(
        subject,
        [
            f"Teach me the most important foundational concept in {subject} from scratch.",
            f"What are the top misconceptions beginners have in {subject}?",
            f"Give me a step-by-step worked example in {subject}.",
        ],
    )
