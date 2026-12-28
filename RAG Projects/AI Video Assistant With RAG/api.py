import os
import re
import threading
import time
import uuid
from typing import Any
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

load_dotenv()  # Must be loaded before core/ imports

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "vector_db")
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_UPLOAD_EXTENSIONS = {".mp4", ".mp3", ".wav", ".m4a", ".webm", ".mov", ".mkv"}
LANGUAGE_MODE_MAP = {
    "auto": "auto",
    "english": "english",
    "urdu_hindi": "urdu",
    "urdu": "urdu",
    "hindi": "hindi",
    "hinglish": "hinglish",
}

app = FastAPI(
    title="VideoMind Studio API",
    description="Multimodal Video & Meeting Intelligence Studio powered by Whisper, Gemini, LangChain, and ChromaDB.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_state_lock = threading.Lock()
_pipeline_lock = threading.Lock()

_app_state: dict[str, Any] = {
    "vector_store": None,
    "chunks_indexed": 0,
    "latest_report_md": None,
    "latest_title": None,
}


def _default_steps() -> list[dict[str, Any]]:
    return [
        {"step": 1, "name": "Transcribe", "status": "idle", "elapsed_s": None},
        {"step": 2, "name": "Summarize", "status": "idle", "elapsed_s": None},
        {"step": 3, "name": "Extract Insights", "status": "idle", "elapsed_s": None},
        {"step": 4, "name": "RAG Index", "status": "idle", "elapsed_s": None},
    ]


_pipeline_status: dict[str, Any] = {
    "status": "ready",
    "active_step": 0,
    "step_started_at": None,
    "steps": _default_steps(),
    "error": None,
}


class StepLatencies(BaseModel):
    transcribe_s: float
    summarize_s: float
    insights_s: float
    index_s: float


class TranscriptSegment(BaseModel):
    label: str
    timestamp: str | None = None
    text: str


class AnalyzeVideoResponse(BaseModel):
    video_id: str | None = None
    title: str
    executive_summary: str
    action_items: str
    key_decisions: str
    open_questions: str
    transcript: str
    transcript_segments: list[TranscriptSegment]
    word_count: int
    char_count: int
    step_latencies: StepLatencies
    chunks_indexed: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about the indexed video.")
    top_k: int = Field(default=4, ge=1, le=10)


class SourceChunk(BaseModel):
    chunk_index: int
    content: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    top_k: int


def _extract_youtube_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from standard watch, short, embed, or live URLs."""
    if not url:
        return None
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None

    if host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
            return vid if vid and re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None
        for prefix in ("/embed/", "/shorts/", "/live/", "/v/"):
            if parsed.path.startswith(prefix):
                candidate = parsed.path[len(prefix) :].split("/")[0]
                return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else None

    return None


def _parse_transcript_segments(transcript: str) -> list[TranscriptSegment]:
    """Parse [MM:SS] timestamped segments when available, or group clean readable sections."""
    cleaned = transcript.strip()
    if not cleaned:
        return []

    ts_pattern = re.compile(r"\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*[-–:]?\s*")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

    timestamped_segments: list[TranscriptSegment] = []
    for line in lines:
        match = ts_pattern.match(line)
        if match:
            ts = match.group(1)
            body = line[match.end() :].strip()
            if body:
                timestamped_segments.append(
                    TranscriptSegment(label=f"[{ts}]", timestamp=ts, text=body)
                )

    if len(timestamped_segments) >= 2:
        return timestamped_segments

    # Split plain transcripts into readable multi-sentence sections for the UI viewer.
    if len(lines) >= 3:
        return [
            TranscriptSegment(label=f"Part {idx:02d}", timestamp=None, text=line)
            for idx, line in enumerate(lines, start=1)
        ]

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    segments: list[TranscriptSegment] = []
    buffer: list[str] = []
    buffer_len = 0

    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        buffer.append(s)
        buffer_len += len(s)
        if buffer_len >= 260 or len(buffer) >= 3:
            idx = len(segments) + 1
            segments.append(
                TranscriptSegment(
                    label=f"Part {idx:02d}",
                    timestamp=None,
                    text=" ".join(buffer),
                )
            )
            buffer = []
            buffer_len = 0

    if buffer:
        idx = len(segments) + 1
        segments.append(
            TranscriptSegment(
                label=f"Part {idx:02d}",
                timestamp=None,
                text=" ".join(buffer),
            )
        )

    return segments


def _reset_existing_vector_store() -> None:
    """Clear previous transcript chunks from the Chroma collection without breaking file handles."""
    if not os.path.isdir(CHROMA_DIR):
        return
    try:
        from core.vector_store import load_vector_store

        existing_vs = load_vector_store()
        data = existing_vs.get()
        ids = data.get("ids") or []
        if ids:
            existing_vs.delete(ids=ids)
    except Exception:
        pass


def _get_active_vector_store():
    """Return the active in-memory Chroma vector store or load it from disk if indexed."""
    with _state_lock:
        vs = _app_state["vector_store"]
    if vs is not None:
        return vs

    if os.path.isdir(CHROMA_DIR):
        from core.vector_store import load_vector_store

        vs = load_vector_store()
        data = vs.get()
        ids = data.get("ids") or []
        if ids:
            with _state_lock:
                _app_state["vector_store"] = vs
                _app_state["chunks_indexed"] = len(ids)
            return vs
    return None


def _build_report_markdown(
    title: str,
    summary: str,
    action_items: str,
    key_decisions: str,
    open_questions: str,
) -> str:
    return (
        f"# {title}\n\n"
        f"## Executive Summary\n\n{summary}\n\n"
        f"## Action Items\n\n{action_items}\n\n"
        f"## Key Decisions\n\n{key_decisions}\n\n"
        f"## Open Questions\n\n{open_questions}\n"
    )


def _set_pipeline_step(step_num: int | None, status: str, error: str | None = None) -> None:
    with _pipeline_lock:
        if step_num is None and status == "processing":
            _pipeline_status["status"] = "processing"
            _pipeline_status["active_step"] = 1
            _pipeline_status["step_started_at"] = time.time()
            _pipeline_status["steps"] = _default_steps()
            _pipeline_status["error"] = None
            return

        if step_num is not None:
            idx = step_num - 1
            if status == "active":
                _pipeline_status["status"] = "processing"
                _pipeline_status["active_step"] = step_num
                _pipeline_status["step_started_at"] = time.time()
                _pipeline_status["steps"][idx]["status"] = "active"
                _pipeline_status["steps"][idx]["elapsed_s"] = None
            elif status == "done":
                _pipeline_status["steps"][idx]["status"] = "done"

        if status == "indexed":
            _pipeline_status["status"] = "indexed"
            _pipeline_status["active_step"] = 4
            _pipeline_status["step_started_at"] = None
        elif status == "error":
            _pipeline_status["status"] = "error"
            _pipeline_status["step_started_at"] = None
            _pipeline_status["error"] = error


def _mark_step_done(step_num: int, elapsed_s: float) -> None:
    with _pipeline_lock:
        _pipeline_status["steps"][step_num - 1]["status"] = "done"
        _pipeline_status["steps"][step_num - 1]["elapsed_s"] = round(elapsed_s, 2)


def _save_upload_temp(upload: UploadFile) -> str:
    safe_name = os.path.basename(upload.filename or "uploaded_media.mp4")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}",
        )
    dest_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{safe_name}")
    with open(dest_path, "wb") as out_file:
        while chunk := upload.file.read(1024 * 1024):
            out_file.write(chunk)
    return dest_path


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict[str, Any]:
    with _state_lock:
        vs = _app_state["vector_store"]
        chunks_indexed = _app_state["chunks_indexed"]
    return {
        "status": "ok",
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "whisper_model": os.getenv("WHISPER_MODEL", "small"),
        "indexed": vs is not None and chunks_indexed > 0,
        "chunks_indexed": chunks_indexed,
    }


@app.get("/pipeline-status")
def get_pipeline_status() -> dict[str, Any]:
    with _pipeline_lock:
        now = time.time()
        started_at = _pipeline_status["step_started_at"]
        live_elapsed = round(now - started_at, 1) if started_at else 0.0
        return {
            "status": _pipeline_status["status"],
            "active_step": _pipeline_status["active_step"],
            "live_elapsed_s": live_elapsed,
            "steps": [dict(step) for step in _pipeline_status["steps"]],
            "error": _pipeline_status["error"],
        }


@app.post("/analyze-video", response_model=AnalyzeVideoResponse)
def analyze_video(
    youtube_url: str | None = Form(None),
    language_mode: str = Form("auto"),
    file: UploadFile | None = File(None),
) -> AnalyzeVideoResponse:
    clean_url = (youtube_url or "").strip()
    has_file = file is not None and bool(file.filename)

    if not clean_url and not has_file:
        raise HTTPException(
            status_code=400,
            detail="Provide either a YouTube URL or upload a local audio/video file.",
        )

    if clean_url and not clean_url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400,
            detail="youtube_url must start with http:// or https://",
        )

    mapped_lang = LANGUAGE_MODE_MAP.get(language_mode.strip().lower(), "auto")
    temp_upload_path: str | None = None
    _set_pipeline_step(None, "processing")

    try:
        if has_file and file is not None:
            temp_upload_path = _save_upload_temp(file)
            source = temp_upload_path
            video_id = None
        else:
            source = clean_url
            video_id = _extract_youtube_id(clean_url)

        from core.extractor import (
            extract_action_items,
            extract_key_decisions,
            extract_questions,
        )
        from core.summarize import generate_title, summarize
        from core.transcriber import transcribe_video
        from core.vector_store import build_vector_store

        # Step 1: Transcribe
        _set_pipeline_step(1, "active")
        t0 = time.perf_counter()
        transcript = transcribe_video(source, language=mapped_lang)
        transcribe_s = round(time.perf_counter() - t0, 2)
        if not transcript or not transcript.strip():
            raise RuntimeError("Transcription returned empty output.")
        _mark_step_done(1, transcribe_s)

        # Step 2: Summarize
        _set_pipeline_step(2, "active")
        t1 = time.perf_counter()
        title = generate_title(transcript)
        executive_summary = summarize(transcript)
        summarize_s = round(time.perf_counter() - t1, 2)
        _mark_step_done(2, summarize_s)

        # Step 3: Extract Insights
        _set_pipeline_step(3, "active")
        t2 = time.perf_counter()
        action_items = extract_action_items(transcript)
        key_decisions = extract_key_decisions(transcript)
        open_questions = extract_questions(transcript)
        insights_s = round(time.perf_counter() - t2, 2)
        _mark_step_done(3, insights_s)

        # Step 4: RAG Index
        _set_pipeline_step(4, "active")
        t3 = time.perf_counter()
        _reset_existing_vector_store()
        vector_store = build_vector_store(transcript)
        chunks_indexed = len(vector_store.get().get("ids") or [])
        index_s = round(time.perf_counter() - t3, 2)
        _mark_step_done(4, index_s)
        _set_pipeline_step(4, "indexed")

        report_md = _build_report_markdown(
            title=title,
            summary=executive_summary,
            action_items=action_items,
            key_decisions=key_decisions,
            open_questions=open_questions,
        )

        with _state_lock:
            _app_state["vector_store"] = vector_store
            _app_state["chunks_indexed"] = chunks_indexed
            _app_state["latest_report_md"] = report_md
            _app_state["latest_title"] = title

        segments = _parse_transcript_segments(transcript)
        return AnalyzeVideoResponse(
            video_id=video_id,
            title=title,
            executive_summary=executive_summary,
            action_items=action_items,
            key_decisions=key_decisions,
            open_questions=open_questions,
            transcript=transcript,
            transcript_segments=segments,
            word_count=len(transcript.split()),
            char_count=len(transcript),
            step_latencies=StepLatencies(
                transcribe_s=transcribe_s,
                summarize_s=summarize_s,
                insights_s=insights_s,
                index_s=index_s,
            ),
            chunks_indexed=chunks_indexed,
        )
    except HTTPException as exc:
        _set_pipeline_step(None, "error", error=str(exc.detail))
        raise
    except Exception as exc:
        _set_pipeline_step(None, "error", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}") from exc
    finally:
        if temp_upload_path and os.path.isfile(temp_upload_path):
            try:
                os.remove(temp_upload_path)
            except OSError:
                pass


@app.post("/ask", response_model=AskResponse)
def ask_video(body: AskRequest) -> AskResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    vector_store = _get_active_vector_store()
    if vector_store is None:
        raise HTTPException(
            status_code=400,
            detail="No indexed video found. Please analyze and index a video first.",
        )

    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from core.rag_engine import format_docs, get_llm
        from core.vector_store import get_retriever

        retriever = get_retriever(vector_store, k=body.top_k)
        docs = retriever.invoke(question)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
                ),
                ("human", "{question}"),
            ]
        )
        chain = prompt | get_llm() | StrOutputParser()
        answer = chain.invoke({"context": format_docs(docs), "question": question})

        sources = [
            SourceChunk(
                chunk_index=int(doc.metadata.get("chunk_index", idx)),
                content=doc.page_content,
            )
            for idx, doc in enumerate(docs)
        ]
        return AskResponse(answer=answer, sources=sources, top_k=len(sources))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {exc}") from exc


@app.get("/download-report")
def download_report() -> Response:
    with _state_lock:
        report_md = _app_state["latest_report_md"]
    if not report_md:
        raise HTTPException(
            status_code=404,
            detail="No report available yet. Analyze a video first.",
        )
    return Response(
        content=report_md,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="videomind_report.md"'
        },
    )
