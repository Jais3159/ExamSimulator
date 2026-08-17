# ExamPilot

> Offline-first AI practice examination platform powered by local LLMs via LM Studio.

ExamPilot is a **standalone, self-contained** practice exam environment. It does **not** integrate with, modify, or interface with third-party examination software. All AI processing happens locally through LM Studio — no data leaves your machine.

---

## Architecture

```
exam-pilot/
│
├── backend/                    # Python FastAPI server
│   ├── app/
│   │   ├── main.py             # FastAPI application entry point
│   │   ├── config.py           # Pydantic-based configuration (env vars)
│   │   ├── database.py         # SQLAlchemy engine, session, Base
│   │   ├── models/             # SQLAlchemy ORM models
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   │   └── ai.py           # AI status & test schemas
│   │   ├── routers/            # FastAPI route handlers
│   │   │   ├── health.py       # GET /api/health
│   │   │   └── ai.py           # GET /api/ai/status, POST /api/ai/test
│   │   ├── services/           # Business logic (LLM, exam, code exec)
│   │   │   └── llm_service.py  # LM Studio provider & client
│   │   └── utils/              # Shared utilities
│   ├── tests/                  # Pytest test suite
│   │   ├── test_health.py      # Health endpoint tests
│   │   └── test_ai.py          # AI service & endpoint tests
│   ├── requirements.txt        # Python dependencies
│   ├── pyproject.toml          # Pytest configuration
│   └── .env.example            # Environment variable template
│
├── frontend/                   # React + Vite + Tailwind CSS
│   ├── src/
│   │   ├── App.jsx             # Root component (dashboard)
│   │   ├── main.jsx            # React entry point
│   │   ├── index.css           # Tailwind + design tokens
│   │   ├── components/         # Reusable UI components
│   │   │   ├── StatusIndicator.jsx
│   │   │   └── AIConnection.jsx # LM Studio connection & prompt tester
│   │   ├── pages/              # Page-level components
│   │   └── services/           # API client layer
│   │       └── api.js
│   ├── index.html
│   ├── vite.config.js          # Vite + Tailwind + API proxy
│   └── package.json
│
├── questions/
│   └── sample_questions.json   # Sample exam data
│
├── .gitignore
└── README.md
```

## Tech Stack

| Layer     | Technology                       |
|-----------|----------------------------------|
| Backend   | Python 3.12+, FastAPI, SQLAlchemy, SQLite, HTTPX |
| Frontend  | React, Vite, Tailwind CSS v4     |
| AI        | LM Studio (local), OpenAI-compatible API |
| Testing   | Pytest, FastAPI TestClient, Mock  |

---

## Quick Start

### Prerequisites

- Python 3.11+ (3.12+ recommended)
- Node.js 18+
- [LM Studio](https://lmstudio.ai/)

---

### LM Studio Setup

1. **Install LM Studio**: Download and install LM Studio from [lmstudio.ai](https://lmstudio.ai/).
2. **Download a Model**: Search and download an instruction-tuned or code model (e.g. `Qwen2.5-Coder-7B-Instruct`, `Llama-3.2-3B-Instruct`, or `Mistral-7B-Instruct`).
3. **Start Local Inference Server**:
   - Navigate to the **Developer / Local Server** tab (icon with `<->` or sliders on the left).
   - Select your downloaded model from the top dropdown.
   - Click **Start Server** (default port: `1234`, endpoint: `http://localhost:1234/v1`).
   - Ensure **CORS** is enabled if prompted.
4. **Configure Environment**:
   - Ensure `backend/.env` has `LM_STUDIO_BASE_URL=http://localhost:1234/v1`.
   - Optionally set `LM_STUDIO_MODEL` to lock onto a specific model, or leave blank to auto-detect.
5. **Verify AI Connection**:
   - Visit `http://localhost:8000/api/ai/status` or use the **AI Connection** panel in the ExamPilot dashboard.

---

### Backend

```bash
cd backend

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy env file and configure
copy .env.example .env     # Windows
cp .env.example .env       # macOS/Linux

# Run the server
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend

# Install dependencies
npm install

# Run dev server (proxies /api to localhost:8000)
npm run dev
```

### Verify

1. Backend health: visit http://localhost:8000/api/health
2. AI status: visit http://localhost:8000/api/ai/status
3. Frontend: visit http://localhost:5173
4. The dashboard will show "System Online" and "LM Studio Connected" (when server is running) with an interactive prompt sandbox.

### Run Tests

```bash
cd backend
.venv\Scripts\activate
pytest -v
```

---

## Development Roadmap

| Phase | Scope                                           | Status      |
|-------|------------------------------------------------|-------------|
| 1     | Project structure, FastAPI, SQLite, health, React shell | ✅ Complete |
| 2     | LM Studio Integration (Provider, AI Router, UI, Tests) | ✅ Complete |
| 3     | Database models (Exam, Question, Attempt, Result) | ✅ Complete |
| 4     | Exam CRUD APIs + question seeding               | ⬜ Pending  |
| 5     | Practice exam UI (MCQ, timer, navigation)        | ⬜ Pending  |
| 6     | AI question explanation & topic breakdown       | ⬜ Pending  |
| 7     | Results & analytics dashboard                   | ⬜ Pending  |
| 8     | Coding question mode + sandboxed execution       | ⬜ Pending  |
| 9     | Image import + OCR pipeline                     | ⬜ Pending  |
| 10    | AI settings page + model management             | ⬜ Pending  |
| 11    | Polish, performance testing, final documentation | ⬜ Pending  |

---

## API Endpoints

```
GET    /api/health                    ✅ Phase 1
GET    /api/ai/status                 ✅ Phase 2
GET    /api/ai/models                 ✅ Phase 2
POST   /api/ai/test                   ✅ Phase 2
GET    /api/exams                     ⬜ Phase 4
GET    /api/exams/{id}                ⬜ Phase 4
POST   /api/exams/{id}/attempts       ⬜ Phase 4
POST   /api/attempts/{id}/answers     ⬜ Phase 4
POST   /api/attempts/{id}/submit      ⬜ Phase 4
GET    /api/attempts/{id}/result      ⬜ Phase 4
POST   /api/ai/analyze-question       ⬜ Phase 6
```

## Environment Variables

| Variable              | Default                         | Description                      |
|-----------------------|---------------------------------|----------------------------------|
| `APP_NAME`            | `ExamPilot`                     | Application name                 |
| `DEBUG`               | `True`                          | Enable debug mode                |
| `DATABASE_URL`        | `sqlite:///exampilot.db`        | SQLAlchemy database URL          |
| `LM_STUDIO_BASE_URL`  | `http://localhost:1234/v1`      | LM Studio API endpoint           |
| `LM_STUDIO_MODEL`     | *(empty — auto-detect)*         | Model name loaded in LM Studio   |
| `LM_STUDIO_TIMEOUT`   | `60`                            | API request timeout (seconds)    |
| `CORS_ORIGINS`        | `["http://localhost:5173"]`     | Allowed CORS origins             |

---

## License

Private project — not for distribution.
