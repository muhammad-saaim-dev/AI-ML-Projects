import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Generator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, field_validator

import iterative_tools


def _configure_fast_gemini_models() -> None:
    """Configure low-latency Gemini models with tight timeouts and cross-model fallbacks."""
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or getattr(iterative_tools, "gemini_api_key", None)
    )
    if not api_key:
        return

    writer_primary = ChatGoogleGenerativeAI(
        model=os.getenv("API_WRITER_MODEL", "gemini-3.1-flash-lite"),
        temperature=0.7,
        api_key=api_key,
        timeout=15,
        max_retries=1,
    )
    writer_backup = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        api_key=api_key,
        timeout=15,
        max_retries=1,
    )
    iterative_tools.writer_llm_with_tools = writer_primary.bind_tools(
        iterative_tools.tools
    ).with_fallbacks([writer_backup.bind_tools(iterative_tools.tools)])

    reviewer_primary = ChatGoogleGenerativeAI(
        model=os.getenv("API_REVIEWER_MODEL", "gemini-3.5-flash-lite"),
        api_key=api_key,
        timeout=12,
        max_retries=1,
    )
    reviewer_backup = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.2,
        api_key=api_key,
        timeout=12,
        max_retries=1,
    )
    iterative_tools.reviewer_llm = reviewer_primary.with_fallbacks([reviewer_backup])


_configure_fast_gemini_models()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="LinkedIn Agent Studio API",
    description="Autonomous LangGraph Writer-Search-Critic reflection pipeline for LinkedIn posts.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class GeneratePostRequest(BaseModel):
    topic: str = Field(..., min_length=2, max_length=500, description="Topic for the LinkedIn post")
    max_attempts: int = Field(default=3, ge=1, le=5, description="Maximum reflection iterations")

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Topic must contain at least 2 non-whitespace characters.")
        return cleaned


class AttemptItem(BaseModel):
    attempt: int
    draft: str
    is_approved: bool
    review_feedback: str
    latency_seconds: float
    used_web_search: bool = False
    search_queries: list[str] = Field(default_factory=list)


class GeneratePostResponse(BaseModel):
    final_post: str
    is_approved: bool
    attempts_used: int
    reviewer_feedback: str
    latency_seconds: float
    max_attempts: int = 3
    attempt_history: list[AttemptItem] = Field(default_factory=list)


def _clean_post_draft(raw_text: str) -> str:
    """Strip markdown fences or trailing hashtag blocks while keeping post copy clean."""
    text = (raw_text or "").strip()
    fence_match = re.match(r"^```(?:markdown|text|md)?\s*\n(.*?)\n```$", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    lines = [line.rstrip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    for line in lines:
        if re.match(r"^\s*(?:#[A-Za-z][A-Za-z0-9_]*\s*)+$", line):
            continue
        stripped = re.sub(r"(?:\s+#[A-Za-z][A-Za-z0-9_]*)+$", "", line).rstrip()
        cleaned_lines.append(stripped)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


def _extract_search_queries(message: Any) -> list[str]:
    """Extract Tavily query strings from an AIMessage tool_calls payload."""
    tool_calls = getattr(message, "tool_calls", None) or []
    queries: list[str] = []
    for tc in tool_calls:
        args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
        if isinstance(args, dict):
            query = str(args.get("query") or "").strip()
            if query:
                queries.append(query)
    return queries


def _build_workflow_for_attempts(max_attempts: int):
    """Use iterative_tools.app directly for default 3 attempts, or wrap nodes for custom bounds."""
    if max_attempts == 3:
        return iterative_tools.app

    def _stop_router(state: iterative_tools.State) -> Literal["__end__", "writer"]:
        if state.get("is_approved"):
            return END
        if state.get("attempt", 0) >= max_attempts:
            return END
        return "writer"

    workflow = StateGraph(iterative_tools.State)
    workflow.add_node("writer", iterative_tools.writer_node)
    workflow.add_node("tools", iterative_tools.tool_node)
    workflow.add_node("extract_draft", iterative_tools.extract_draft_node)
    workflow.add_node("reviewer", iterative_tools.reviewer_node)

    workflow.add_edge(START, "writer")
    workflow.add_conditional_edges(
        "writer",
        iterative_tools.should_use_tool,
        {"tools": "tools", "extract_draft": "extract_draft"},
    )
    workflow.add_edge("tools", "writer")
    workflow.add_edge("extract_draft", "reviewer")
    workflow.add_conditional_edges(
        "reviewer",
        _stop_router,
        {END: END, "writer": "writer"},
    )
    return workflow.compile()


def stream_reflection_loop(topic: str, max_attempts: int = 3) -> Generator[dict[str, Any], None, None]:
    """Stream step-by-step LangGraph node progress and final result for SSE consumers."""
    capped_max = max(1, min(int(max_attempts), 5))
    compiled_graph = _build_workflow_for_attempts(capped_max)

    initial_state: iterative_tools.State = {
        "topic": topic.strip(),
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "attempt": 0,
    }

    overall_start = time.perf_counter()
    attempt_start = overall_start
    current_attempt = 1
    current_draft = ""
    final_approved = False
    final_feedback = ""
    current_used_search = False
    current_search_queries: list[str] = []
    attempt_history: list[dict[str, Any]] = []

    yield {
        "type": "node_active",
        "node": "writer",
        "attempt": current_attempt,
        "max_attempts": capped_max,
    }

    config = {"recursion_limit": max(25, capped_max * 10)}

    for chunk in compiled_graph.stream(initial_state, config=config, stream_mode="updates"):
        if "writer" in chunk:
            writer_payload = chunk["writer"] or {}
            if writer_payload.get("attempt"):
                current_attempt = int(writer_payload["attempt"])

            msgs = writer_payload.get("messages", [])
            last_msg = msgs[-1] if msgs else None
            tool_calls = getattr(last_msg, "tool_calls", None) if last_msg else None
            called_tools = bool(tool_calls)

            if called_tools:
                current_used_search = True
                current_search_queries.extend(_extract_search_queries(last_msg))

            yield {
                "type": "node_complete",
                "node": "writer",
                "attempt": current_attempt,
                "called_tools": called_tools,
            }
            yield {
                "type": "node_active",
                "node": "tools" if called_tools else "draft_extractor",
                "attempt": current_attempt,
                "max_attempts": capped_max,
            }

        elif "tools" in chunk:
            yield {
                "type": "node_complete",
                "node": "tools",
                "attempt": current_attempt,
            }
            yield {
                "type": "node_active",
                "node": "writer",
                "attempt": current_attempt,
                "max_attempts": capped_max,
            }

        elif "extract_draft" in chunk:
            extractor_payload = chunk["extract_draft"] or {}
            current_draft = _clean_post_draft(str(extractor_payload.get("draft", "")))
            yield {
                "type": "node_complete",
                "node": "draft_extractor",
                "attempt": current_attempt,
                "draft": current_draft,
            }
            yield {
                "type": "node_active",
                "node": "reviewer",
                "attempt": current_attempt,
                "max_attempts": capped_max,
            }

        elif "reviewer" in chunk:
            reviewer_payload = chunk["reviewer"] or {}
            final_approved = bool(reviewer_payload.get("is_approved", False))
            final_feedback = str(reviewer_payload.get("review_feedback", "")).strip()
            attempt_latency = round(max(0.05, time.perf_counter() - attempt_start), 2)

            record = {
                "attempt": current_attempt,
                "draft": current_draft,
                "is_approved": final_approved,
                "review_feedback": final_feedback,
                "latency_seconds": attempt_latency,
                "used_web_search": current_used_search,
                "search_queries": list(dict.fromkeys(current_search_queries)),
            }
            attempt_history.append(record)

            yield {
                "type": "attempt_complete",
                "attempt_record": record,
                "attempt": current_attempt,
                "max_attempts": capped_max,
            }
            yield {
                "type": "node_complete",
                "node": "reviewer",
                "attempt": current_attempt,
                "max_attempts": capped_max,
                "is_approved": final_approved,
            }

            if not final_approved and current_attempt < capped_max:
                current_attempt += 1
                attempt_start = time.perf_counter()
                current_used_search = False
                current_search_queries = []
                yield {
                    "type": "node_active",
                    "node": "writer",
                    "attempt": current_attempt,
                    "max_attempts": capped_max,
                }

    total_latency = round(max(0.05, time.perf_counter() - overall_start), 2)
    yield {
        "type": "complete",
        "result": {
            "final_post": current_draft,
            "is_approved": final_approved,
            "attempts_used": len(attempt_history) or current_attempt,
            "max_attempts": capped_max,
            "reviewer_feedback": final_feedback,
            "latency_seconds": total_latency,
            "attempt_history": attempt_history,
        },
    }


def run_reflection_loop(topic: str, max_attempts: int = 3) -> dict[str, Any]:
    """Execute the full LangGraph reflection pipeline synchronously and return structured metrics."""
    final_result: dict[str, Any] | None = None
    for event in stream_reflection_loop(topic, max_attempts=max_attempts):
        if event.get("type") == "complete":
            final_result = event["result"]

    if final_result is None:
        raise RuntimeError("LangGraph pipeline completed without producing a final result.")
    return final_result


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "LinkedIn Agent Studio",
        "graph_ready": iterative_tools.app is not None,
    }


@app.post("/generate-post", response_model=GeneratePostResponse)
async def generate_post(payload: GeneratePostRequest) -> GeneratePostResponse:
    try:
        result = await run_in_threadpool(
            run_reflection_loop,
            payload.topic,
            payload.max_attempts,
        )
        return GeneratePostResponse(**result)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate post via LangGraph pipeline: {exc}",
        ) from exc


@app.post("/generate-post/stream")
async def generate_post_stream(payload: GeneratePostRequest) -> StreamingResponse:
    """Stream live LangGraph node updates and final generated post as Server-Sent Events."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def _worker() -> None:
        try:
            for event in stream_reflection_loop(payload.topic, payload.max_attempts):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "error", "detail": str(exc)},
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    loop.run_in_executor(None, _worker)

    async def event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
