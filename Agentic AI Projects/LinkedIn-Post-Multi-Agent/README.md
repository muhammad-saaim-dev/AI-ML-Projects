# LinkedIn Agent Studio — Multi-Agent Reflection Engine

An autonomous **LangGraph** multi-agent pipeline paired with a **FastAPI** backend and a dark-obsidian editorial studio UI. Given any topic, a **Writer Agent** researches real-time context via **Tavily Web Search**, drafts a concise LinkedIn post, and enters a self-correcting critique loop with a **Critic Reviewer** until editorial standards are satisfied.

## Reflection Architecture

```mermaid
flowchart LR
    START(["Start (Topic Input)"]) --> WRITER["Writer Agent"]
    WRITER -->|"Needs current stats/trends"| SEARCH["Tavily Web Search (max_results=3)"]
    SEARCH -->|"ToolMessage context"| WRITER
    WRITER -->|"Draft ready"| EXTRACTOR["Draft Extractor (extract_draft)"]
    EXTRACTOR --> REVIEWER["Critic Reviewer"]
    REVIEWER -->|"Rejected & attempt < max_attempts"| WRITER
    REVIEWER -->|"Approved OR max_attempts reached"| FINISH(["End (Final Clean Post)"])
```

## Key Features

- **Cyclic LangGraph Reflection Loop**: Routes dynamically between `writer`, `tools` (`TavilySearch`), `extract_draft`, and `reviewer` with explicit `tools -> writer` and `reviewer -> writer` feedback edges.
- **Dual-Model Gemini Pipeline**: Runs distinct Gemini models for Writer and Critic (`api.py` configures low-latency `gemini-3.1-flash-lite` / `gemini-3.5-flash-lite` with automatic fallbacks over `iterative_tools.py` nodes).
- **FastAPI + Live SSE Streaming**:
  - `GET /` serves the dark editorial studio frontend (`static/index.html`).
  - `GET /health` reports backend and graph readiness.
  - `POST /generate-post` validates inputs via Pydantic (`topic`, `max_attempts`) and returns `final_post`, `is_approved`, `attempts_used`, `reviewer_feedback`, `latency_seconds`, and `attempt_history`.
  - `POST /generate-post/stream` streams real-time LangGraph node transitions over Server-Sent Events (SSE) for the live pipeline indicator.
- **Dark Editorial Studio UI**:
  - Live horizontal pipeline header (`Writer Agent → Tavily Web Search → Draft Extractor → Critic Reviewer`).
  - Interactive **Reviewer Critic Timeline** showing per-attempt `APPROVED` / `REJECTED` verdicts, latency, Tavily search indicators, and clickable draft inspection.
  - Realistic dark-mode **LinkedIn Post Preview** with dynamic word counter and one-click **Copy Post** (hashtag-free copy).

## Project Structure

```text
linkedin-post-multi-agent/
├── iterative_tools.py   # LangGraph reflection workflow, nodes, prompts, and compiled app
├── api.py               # FastAPI server, CORS, Pydantic models, REST & SSE endpoints
├── static/
│   └── index.html       # Dark-obsidian & amber LinkedIn Agent Studio UI
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes .env, __pycache__/, and .venv/
└── README.md            # Project documentation & architecture diagram
```

## Local Setup & Run

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables** in `.env`:
   ```env
   GEMINI_API_KEY="your-google-gemini-key"
   TAVILY_API_KEY="your-tavily-api-key"
   ```

3. **Start the FastAPI server**:
   ```bash
   uvicorn api:app --reload
   ```

4. **Open in browser**:
   Visit `http://127.0.0.1:8000` (or inspect interactive API docs at `http://127.0.0.1:8000/docs`).

## API Quick Test

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/generate-post \
  -H "Content-Type: application/json" \
  -d '{"topic": "The Future of AI in Software Development", "max_attempts": 3}'
```
