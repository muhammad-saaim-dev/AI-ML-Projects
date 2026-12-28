# VideoMind Studio — Multimodal Video & Meeting Intelligence with RAG

An end-to-end multimodal AI video & meeting intelligence platform built with **FastAPI**, **Google Gemini**, **OpenAI Whisper**, **LangChain LCEL**, **ChromaDB**, and a custom **HTML/CSS/Vanilla JS** Studio UI. Paste any YouTube URL or upload a local audio/video file to transcribe, summarize, extract structured insights, and chat with the video via grounded Semantic RAG.

---

## System Architecture

```mermaid
flowchart LR
    U["Web Studio UI (static/index.html)"] -->|"POST /analyze-video"| API["FastAPI Backend (api.py)"]
    U -->|"POST /ask"| API
    U -->|"GET /download-report"| API

    subgraph Pipeline["4-Step Multimodal Intelligence Pipeline"]
        S1["Step 01: Transcribe (Gemini / Whisper)"] --> S2["Step 02: Summarize (Title & Brief)"]
        S2 --> S3["Step 03: Extract Insights (Actions, Decisions, Qs)"]
        S3 --> S4["Step 04: RAG Index (ChromaDB + MiniLM)"]
    end

    API --> S1
    S4 --> VDB["ChromaDB Vector Store (vector_db/)"]
    API -->|"Similarity Retrieval (top_k)"| VDB
    VDB -->|"Grounded Context + Citations"| LLM["Gemini LCEL RAG Chain"]
    LLM -->|"Answer + Source Chunks"| API
```

---

## Key Features

- **FastAPI REST Backend (`api.py`):** Typed Pydantic endpoints with CORS support, multipart file upload handling, live pipeline step latency tracking, ChromaDB citation retrieval, and Markdown report export.
- **Vibrant Studio UI (`static/index.html`):** Light & Dark mode, 4-step animated pipeline tracker with real-time step latencies, embedded 16:9 YouTube/media player, Quick Demo Samples, and 3 interactive tabs (**Chat with Video**, **Action Items & Decisions**, **Full Transcript**).
- **Multimodal Speech-to-Text (`core/transcriber.py`):** Routes YouTube URLs and local media (`mp4`, `mp3`, `wav`, `m4a`) directly to Google Gemini (`gemini-3.5-flash-lite` with automatic fallback models) for fast multilingual & Roman Urdu transcription, with OpenAI Whisper support preserved.
- **Executive Summarization & Insight Extraction (`core/summarize.py`, `core/extractor.py`):** Generates an AI title, concise executive bullet summary, assigned **Action Items**, **Key Decisions**, and **Open Questions**.
- **Grounded Vector RAG (`core/vector_store.py`, `core/rag_engine.py`):** Chunks transcripts (`500` chars / `50` overlap), embeds with `all-MiniLM-L6-v2` into local ChromaDB, and returns grounded answers with `top_k` source chunk citations.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the VideoMind Studio web UI (`static/index.html`) |
| `GET` | `/health` | Health status, configured models, and ChromaDB index state |
| `GET` | `/pipeline-status` | Real-time status & elapsed latency of the 4-step pipeline |
| `POST` | `/analyze-video` | Accepts `youtube_url` or uploaded `file` + `language_mode` (`auto`, `english`, `urdu_hindi`) |
| `POST` | `/ask` | Accepts `{ "question": "...", "top_k": 4 }` and returns grounded answer + retrieved source chunks |
| `GET` | `/download-report` | Downloads the latest executive intelligence report as `.md` |

---

## Project Structure

```text
AI Video Assistant With RAG/
├── api.py                      # FastAPI server, pipeline orchestration & REST endpoints
├── static/
│   └── index.html              # VideoMind Studio single-file HTML/CSS/JS frontend
├── core/
│   ├── transcriber.py          # Gemini multimodal & Whisper STT engine
│   ├── summarize.py            # AI title & executive bullet summarization
│   ├── extractor.py            # Action items, key decisions & open questions
│   ├── vector_store.py         # ChromaDB + HuggingFace all-MiniLM-L6-v2 embeddings
│   └── rag_engine.py           # LangChain LCEL RAG chain
├── utils/
│   └── audio_processor.py      # yt-dlp audio download, WAV conversion & chunking
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup & Run Locally

1. **Create virtual environment & install dependencies:**
   ```bash
   uv venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # Install dependencies
   uv pip install -r requirements.txt
   ```
   *(Ensure `ffmpeg` is installed on `PATH` for local audio/video utilities.)*

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and set your API key:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   WHISPER_MODEL=tiny
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Run the FastAPI Studio Server:**
   ```bash
   uvicorn api:app --reload
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser (interactive Swagger docs available at `/docs`).
