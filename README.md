# 🎓 AI Tutor – Intelligent Personal Learning Assistant

A complete, modular, AI-powered personal tutoring web application built with **Python 3.11+**, **Google Gemini API (`google-genai`)**, **Streamlit**, **PyPDF**, and **SQLite**.

AI Tutor teaches *why* concepts work and *how* to reason through them—adapting dynamically to your subject, learning mode, academic level, explanation style, and uploaded PDF study materials.

---

## ✨ Key Features

- **Intelligent Pedagogical Tutor**: Explains concepts from first principles, walks through step-by-step solutions and derivations, spots common misconceptions, and renders Markdown, syntax-highlighted code, and LaTeX math (`$...$` / `$$...$$`).
- **14+ Built-in Subjects + Custom Subjects**: Mathematics, Physics, Chemistry, Computer Science, Python, C, C++, Data Structures & Algorithms, DBMS, Operating Systems, Computer Networks, Engineering Subjects, General Knowledge, plus any custom topic via **Other**.
- **6 Specialized Learning Modes**:
  - **Learn Mode**: Core intuition, terminology, mechanics, worked examples, and summaries.
  - **Doubt-Solving Mode**: Targeted step-by-step answers, formulas, and misconception checks.
  - **Exam Preparation Mode**: Structured answers with headings, ASCII diagrams, derivations, applications, and **2-mark**, **5-mark**, and **7-mark** depth calibration.
  - **Practice Mode**: Generates practice problems with progressive hints and evaluates your submitted answers.
  - **Quiz Mode (Quiz Lab)**: Generates validated 4-option MCQs from any topic or PDF, grades answers, explains every option, and tracks scores.
  - **Code Learning Mode**: Built-in code submission helper for Python/C/C++ debugging, root-cause diagnosis, corrected code, and Big-O time/space complexity analysis.
- **PDF Document Learning**:
  - Extracts text via `pypdf` and chunks large PDFs with overlap and TF-IDF relevance retrieval.
  - Clearly distinguishes **From Uploaded Document** (with page citations) from **General Knowledge**.
  - One-click **Summarize PDF**, **Extract Important Topics**, **Generate Revision Notes**, and **Quiz from PDF**.
- **Personalization**: Adjust **Beginner / Intermediate / Advanced** depth, Academic Level, and Explanation Style.
- **Persistent SQLite History & Analytics**: Create, load, rename, clear, and delete conversations; regenerate responses; copy responses to clipboard; track quiz scores and subject analytics on the **Progress Dashboard**.

---

## 📁 Project Architecture

```text
AI-Tutor/
├── app.py                     # Main Streamlit application entrypoint
├── config.py                  # Environment loading, constants, and validation
├── gemini_client.py           # Official google-genai SDK wrapper & error mapping
├── tutor.py                   # Pedagogical orchestration, context replay, PDF grounding
├── quiz.py                    # Structured MCQ generation, validation, and grading
├── pdf_processor.py           # PyPDF extraction, chunking, and TF-IDF retrieval
├── database.py                # SQLite persistence for chats, quizzes, and PDFs
├── prompts.py                 # Subject, mode, level, and PDF-grounding prompts
├── requirements.txt           # Python dependencies
├── .env                       # Local secrets (gitignored — never commit!)
├── .env.example               # Template environment configuration
├── .gitignore
├── README.md
├── components/
│   ├── __init__.py
│   ├── sidebar.py             # Navigation, subject/mode controls, PDF upload, history
│   ├── chat_interface.py      # Chat bubbles, streaming, copy, regenerate, suggestions
│   ├── quiz_interface.py      # Interactive Quiz Lab & score history
│   └── dashboard.py           # Learning progress metrics & charts
├── assets/
│   └── style.css              # Deep navy responsive theme
├── data/
│   └── .gitkeep               # Local SQLite DB directory
└── tests/
    └── test_ai_tutor.py       # Unit, integration, and Streamlit UI tests
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
- Python **3.11+** installed
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Create & Activate a Virtual Environment

```bash
cd AI-Tutor
python -m venv venv
```

- **macOS / Linux**:
  ```bash
  source venv/bin/activate
  ```
- **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables (API Configuration)

Copy `.env.example` to `.env` if you don't already have one:

```bash
cp .env.example .env
```

Edit `.env` and set your Gemini API key and preferred supported model:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

> **Supported Models** (via the official `google-genai` Interactions API):
> - `gemini-3.5-flash-lite` — fast, high-throughput, works reliably on Free Tier
> - `gemini-4-hydrogen` — balanced Gemini 4 model (subject to tier/capacity availability)
> - `gemini-4-argon`, `gemini-4-neon`, `gemini-4-carbon` — higher-tier reasoning models
>
> **Security Note**: Never commit `.env` to GitHub or expose your API key in frontend code. `.gitignore` excludes `.env` and local SQLite files automatically.

### 5. Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## 🧪 Testing Instructions

Run the complete automated test suite (offline unit tests, error-handling checks, SQLite persistence, PDF extraction/chunking, Streamlit `AppTest` UI tests, and live Gemini connectivity tests):

```bash
# Run offline unit + UI tests
RUN_LIVE_GEMINI_TESTS=0 python -m unittest discover -s tests -v

# Run full suite including live Gemini API tests (requires valid GEMINI_API_KEY in .env)
RUN_LIVE_GEMINI_TESTS=1 python -m unittest discover -s tests -v
```

You can also verify connectivity anytime inside the app using the **🔌 Test API** button in the sidebar.

---

## 🚀 Deployment Instructions

### Option A: Streamlit Community Cloud
1. Push your repository to GitHub (confirm `.env` and `data/*.db` are **not** committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and select your repository with main file `app.py`.
3. Under **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
   *(Streamlit injects Secrets into `os.environ`, which `config.py` reads automatically.)*
4. Deploy.

### Option B: Docker / Cloud VM (Cloud Run, EC2, Render, Railway)
1. Create a `Dockerfile`:
   ```dockerfile
   FROM python:3.12-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   EXPOSE 8501
   CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```
2. Build and run, passing environment variables securely at runtime:
   ```bash
   docker build -t ai-tutor .
   docker run -p 8501:8501 -e GEMINI_API_KEY="your_key" -e GEMINI_MODEL="gemini-3.5-flash-lite" ai-tutor
   ```
   For persistent SQLite storage in containers, mount `/app/data` to a persistent volume.
