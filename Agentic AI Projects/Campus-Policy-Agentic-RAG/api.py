import builtins
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


def _extract_text(content) -> str:
    """Normalize LLM message content whether returned as a string or content-block list."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
            else:
                parts.append(str(block))
        return "".join(parts).strip()
    return str(content).strip()


def _import_conditional_rag():
    """Import conditional_RAG cleanly without blocking on its interactive CLI loop."""
    orig_input = builtins.input
    orig_print = builtins.print
    answers = iter(["1", "exit"])
    builtins.input = lambda *args, **kwargs: next(answers, "exit")
    builtins.print = lambda *args, **kwargs: None
    try:
        import conditional_RAG
    finally:
        builtins.input = orig_input
        builtins.print = orig_print

    # Normalize LLM responses so conditional_RAG.response_node's .content.strip() never fails on list blocks
    orig_llm = conditional_RAG.llm

    class _LLMProxy:
        def invoke(self, *args, **kwargs):
            resp = orig_llm.invoke(*args, **kwargs)
            text = _extract_text(getattr(resp, "content", getattr(resp, "text", "")))
            return SimpleNamespace(content=text, text=text)

        def __getattr__(self, name):
            return getattr(orig_llm, name)

    conditional_RAG.llm = _LLMProxy()
    return conditional_RAG


_rag_module = _import_conditional_rag()
State = _rag_module.State
rag_workflow = _rag_module.app

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="University Policy & Fee AI Assistant",
    description="Agentic Conditional RAG API powered by LangGraph, FAISS, and Gemini.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Student question to route and answer.")
    programme: Literal["BCA", "BBA", "B.Com (H)"] = Field(
        default="BCA",
        description="Student programme used to personalize policy and fee answers.",
    )


class AskResponse(BaseModel):
    answer: str
    programme: str
    query_type: str
    used_retrieval: bool
    routing_source: str
    document_count: int
    retrieved_context: Optional[str] = None


@app.get("/", include_in_schema=False)
async def serve_index():
    """Serve the modern dark-mode chat UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring and deployment readiness."""
    return {
        "status": "ok",
        "service": "University Policy & Fee AI Assistant",
        "graph_loaded": rag_workflow is not None,
    }


@app.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest):
    """Invoke the LangGraph Conditional RAG workflow and return answer + routing metadata."""
    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(status_code=422, detail="Query must not be empty.")

    try:
        initial_state: State = {
            "programme": payload.programme,
            "messages": [("human", query_text)],
            "query_type": "",
            "retrieved_context": "",
        }
        result = rag_workflow.invoke(initial_state)

        messages = result.get("messages", [])
        if not messages:
            raise RuntimeError("LangGraph workflow returned no messages.")

        answer = _extract_text(messages[-1].content)
        query_type = result.get("query_type", "general")
        retrieved_context = result.get("retrieved_context", "")

        used_retrieval = bool(retrieved_context and retrieved_context != "NO_RETRIEVAL_NEEDED")
        document_count = (
            len([chunk for chunk in retrieved_context.split("\n\n") if chunk.strip()])
            if used_retrieval
            else 0
        )
        routing_source = "Document Retrieval" if used_retrieval else "Direct LLM"

        return AskResponse(
            answer=answer,
            programme=payload.programme,
            query_type=query_type,
            used_retrieval=used_retrieval,
            routing_source=routing_source,
            document_count=document_count,
            retrieved_context=retrieved_context if used_retrieval else None,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {exc}") from exc
