# AI Video Assistant With RAG — Multimodal Video & Meeting Intelligence Studio

An end-to-end multimodal AI video & meeting assistant built with **OpenAI Whisper**, **Google Gemini**, **LangChain**, **ChromaDB**, and **Streamlit**. Paste any YouTube URL or upload a local audio/video file to transcribe, summarize, extract structured insights, and chat with the video via semantic RAG.

## Features
- **Multimodal Speech-to-Text (`core/transcriber.py`, `utils/audio_processor.py`):**
  - Automatically routes Hindi/Urdu YouTube videos to Google Gemini for fast Roman Urdu transcription.
  - Runs local OpenAI Whisper (`tiny` / `small`) on English or local audio/video files (`mp4`, `mp3`, `wav`, `m4a`).
- **Executive Summarization (`core/summarize.py`):** Generates a concise title and structured bullet-point summary.
- **Structured Insight Extraction (`core/extractor.py`):** Extracts **Action Items**, **Key Decisions**, and **Open Questions**.
- **Semantic Vector RAG Chat (`core/vector_store.py`, `core/rag_engine.py`):** Chunks and embeds the transcript into ChromaDB (`HuggingFaceEmbeddings`) for grounded Q&A with zero hallucinations.
- **Executive Streamlit Studio (`app.py`) & CLI (`main.py`):**
  - Light & Dark Mode toggle, 4-step live pipeline progress tracker, embedded video player, starter question pills, and `.md` / `.txt` export.

## Project Structure
```text
AI Video Assistant With RAG/
├── app.py                  # Streamlit Executive Studio UI
├── main.py                 # CLI pipeline & interactive RAG chat
├── requirements.txt
├── .env.example
├── core/
│   ├── transcriber.py      # Whisper + Gemini multimodal STT
│   ├── summarize.py        # Title & executive summary generation
│   ├── extractor.py        # Action items, decisions & questions
│   ├── vector_store.py     # ChromaDB + HuggingFace embeddings
│   └── rag_engine.py       # LangChain LCEL RAG chain
└── utils/
    └── audio_processor.py  # yt-dlp download, WAV conversion & chunking
```

## Setup & Run

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
   *(Ensure `ffmpeg` is installed and available on `PATH` for audio processing.)*

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and set your keys:
   ```env
   GOOGLE_API_KEY=your_google_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   WHISPER_MODEL=tiny
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Run the Streamlit Web App:**
   ```bash
   streamlit run app.py
   ```

4. **Or run via CLI:**
   ```bash
   python main.py
   ```
