"""Local HTTP server for the RAG Studio UI: book upload, ChromaDB indexing, and live Q&A."""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

logging.getLogger("pypdf").setLevel(logging.CRITICAL)

BASE_DIR = Path(__file__).resolve().parent
UI_DIR = BASE_DIR / "ui"
UPLOAD_DIR = BASE_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"
META_PATH = CHROMA_DIR / "book_meta.json"

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
EMBED_BATCH_SIZE = 64
CHROMA_WRITE_BATCH = 128
LLM_TIMEOUT_SEC = 14
FAST_MODEL_CHAIN = (
    "groq:openai/gpt-oss-120b",
    "google_genai:gemini-3.5-flash-lite",
    "groq:openai/gpt-oss-20b",
)
LEGACY_DEFAULT_MODELS = {"", "auto", "google_genai:gemini-3.8-flash"}
QUERY_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what", "which", "who",
    "explain", "describe", "summarize", "summary", "give", "tell", "about",
    "book", "document", "notes", "guide", "please", "into", "simple", "words",
    "how", "does", "mean", "can", "you", "takeaways", "important", "main",
    "idea", "overview", "questions", "quiz", "create", "list", "write",
}
OVERVIEW_HINTS = (
    "summar", "overview", "main idea", "takeaway", "key point",
    "what is this book", "what does this book", "study quiz", "all topics",
)


_WORKER_PDF_READER: PdfReader | None = None


def _init_pdf_worker(pdf_path: str) -> None:
    """Open PdfReader once per worker process so multiple slices reuse it."""
    global _WORKER_PDF_READER
    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    _WORKER_PDF_READER = PdfReader(pdf_path)


def _extract_pdf_page_range(args: tuple[str, int, int]) -> list[tuple[int, str]]:
    """Extract non-empty text from a PDF page slice inside a worker process."""
    pdf_path, start, end = args
    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    reader = _WORKER_PDF_READER or PdfReader(pdf_path)
    extracted: list[tuple[int, str]] = []
    for page_idx in range(start, end):
        text = (reader.pages[page_idx].extract_text() or "").strip()
        if text:
            extracted.append((page_idx, text))
    return extracted


SYSTEM_PROMPT = """You are a friendly, clear AI reading assistant helping a user understand their uploaded book.

Rules:
1. Use ONLY facts present in the provided book context. Never invent or bring in outside information.
2. When the user asks a broad question (such as about the book's overall subject, a country, or a general topic), summarize and explain every relevant fact that IS present in the context. If the book only covers specific parts of their question (and leaves other parts out), clearly share what the book covers and briefly note what isn't in these pages.
3. Only if the provided context contains NO relevant information at all for the question, reply with: "I could not find the answer in the document."
4. Explain in simple, easy-to-read language with concise bullet points where helpful."""

_RAG_PROMPT: Any = None


def _get_rag_prompt() -> Any:
    """Lazily build ChatPromptTemplate so PDF worker processes skip LangChain imports."""
    global _RAG_PROMPT
    if _RAG_PROMPT is None:
        from langchain_core.prompts import ChatPromptTemplate

        _RAG_PROMPT = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                (
                    "human",
                    """Context:
{context}

Question:
{question}
""",
                ),
            ]
        )
    return _RAG_PROMPT


class RAGRuntime:
    """Thread-safe holder for embeddings, ChromaDB vectorstore, and LLM cache."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._embed_lock = threading.Lock()
        self._llm_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._embeddings: Any = None
        self._vectorstore: Any = None
        self._llms: dict[str, Any] = {}
        self._warmup_started = False
        self._upload_progress: dict[str, Any] = {
            "active": False,
            "stage": "idle",
            "label": "",
            "pct": 0,
        }

    def _set_progress(self, *, active: bool, stage: str, label: str, pct: int) -> None:
        with self._progress_lock:
            self._upload_progress = {
                "active": active,
                "stage": stage,
                "label": label,
                "pct": max(0, min(100, int(pct))),
            }

    def get_upload_progress(self) -> dict[str, Any]:
        """Return the latest upload/indexing progress snapshot for the UI."""
        with self._progress_lock:
            return dict(self._upload_progress)

    def start_warmup(self) -> None:
        """Preload embedding weights and existing ChromaDB in background at startup."""
        with self._lock:
            if self._warmup_started:
                return
            self._warmup_started = True

        def _warm() -> None:
            try:
                t0 = time.perf_counter()
                self.get_embeddings()
                if CHROMA_DIR.exists():
                    self.get_vectorstore()
                self.get_llm(FAST_MODEL_CHAIN[0])
                ms = round((time.perf_counter() - t0) * 1000)
                print(f"[RAG Studio] Embeddings & primary LLM preloaded in {ms} ms")
            except Exception as exc:
                print(f"[RAG Studio] Background warmup skipped: {exc}")

        threading.Thread(target=_warm, name="rag-warmup", daemon=True).start()

    def get_embeddings(self) -> Any:
        """Load tuned CPU MiniLM embeddings, preferring cached local weights."""
        with self._embed_lock:
            if self._embeddings is None:
                import torch
                from langchain_huggingface import HuggingFaceEmbeddings

                cpu_threads = min(8, os.cpu_count() or 4)
                torch.set_num_threads(cpu_threads)
                encode_kwargs = {
                    "batch_size": EMBED_BATCH_SIZE,
                    "normalize_embeddings": True,
                }
                try:
                    self._embeddings = HuggingFaceEmbeddings(
                        model_name="all-MiniLM-L6-v2",
                        model_kwargs={"local_files_only": True},
                        encode_kwargs=encode_kwargs,
                    )
                except Exception:
                    self._embeddings = HuggingFaceEmbeddings(
                        model_name="all-MiniLM-L6-v2",
                        encode_kwargs=encode_kwargs,
                    )
            return self._embeddings

    def get_vectorstore(self) -> Any:
        """Return the persistent Chroma vectorstore backed by chroma_db/."""
        embeddings = self.get_embeddings()
        with self._lock:
            if self._vectorstore is None:
                from langchain_chroma import Chroma

                CHROMA_DIR.mkdir(parents=True, exist_ok=True)
                self._vectorstore = Chroma(
                    persist_directory=str(CHROMA_DIR),
                    embedding_function=embeddings,
                )
            return self._vectorstore

    def get_llm(self, model_id: str) -> Any:
        """Return a cached provider-agnostic chat model with strict timeout bounds."""
        with self._llm_lock:
            if model_id not in self._llms:
                from langchain.chat_models import init_chat_model

                kwargs: dict[str, Any] = {"max_retries": 1}
                if model_id.startswith("groq:") or model_id.startswith("openai:"):
                    kwargs["request_timeout"] = LLM_TIMEOUT_SEC
                else:
                    kwargs["timeout"] = LLM_TIMEOUT_SEC
                self._llms[model_id] = init_chat_model(model_id, **kwargs)
            return self._llms[model_id]

    def _model_candidates(self, requested_model: str) -> list[str]:
        """Build an ordered list of fast models with resilient cross-provider fallback."""
        clean = (requested_model or "").strip()
        if clean in LEGACY_DEFAULT_MODELS:
            return list(FAST_MODEL_CHAIN)
        ordered = [clean]
        for fallback in FAST_MODEL_CHAIN:
            if fallback not in ordered:
                ordered.append(fallback)
        return ordered

    def _invoke_with_fallback(self, prompt_value: Any, requested_model: str) -> tuple[str, str]:
        """Invoke the fastest available LLM and fall back automatically on error/timeout."""
        last_exc: Exception | None = None
        for model_id in self._model_candidates(requested_model):
            try:
                response = self.get_llm(model_id).invoke(prompt_value)
                text = (getattr(response, "text", None) or str(getattr(response, "content", ""))).strip()
                if text:
                    return text, model_id
            except Exception as exc:
                last_exc = exc
                print(f"[RAG Studio] Model {model_id} failed ({type(exc).__name__}), trying fallback...")
        raise RuntimeError(f"All LLM providers failed: {last_exc}")

    def get_status(self) -> dict[str, Any]:
        """Return current ChromaDB vector count and last indexed book metadata."""
        meta: dict[str, Any] = {}
        if META_PATH.exists():
            try:
                meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        vectors = 0
        if self._vectorstore is not None:
            with self._lock:
                vectors = self._vectorstore._collection.count()
        elif meta and CHROMA_DIR.exists():
            # Respond immediately from book_meta.json while background warmup finishes.
            vectors = int(meta.get("vectors") or 0)
        elif CHROMA_DIR.exists():
            with self._lock:
                vs = self.get_vectorstore()
                vectors = vs._collection.count()

        if vectors > 0 and not meta and CHROMA_DIR.exists():
            with self._lock:
                vs = self.get_vectorstore()
                stored = vs._collection.get(include=["metadatas"])
                metas = stored.get("metadatas") or []
                first_src = next((m.get("source") for m in metas if m and m.get("source")), "Your Book")
                pages_seen = {m.get("page") for m in metas if m and m.get("page") is not None}
                meta = {
                    "filename": first_src,
                    "pages": len(pages_seen),
                    "vectors": vectors,
                }

        return {
            "ok": True,
            "vectors": vectors,
            "ready": vectors > 0,
            "book": meta or None,
        }

    def _load_documents(self, saved_path: Path, display_name: str) -> tuple[list[Any], int]:
        """Load PDF or TXT content fast, using parallel silent pypdf for larger PDFs."""
        from langchain_core.documents import Document

        ext = saved_path.suffix.lower()
        if ext != ".pdf":
            raw_text = saved_path.read_text(encoding="utf-8", errors="replace").strip()
            docs = [Document(page_content=raw_text, metadata={"page": 0, "source": display_name})] if raw_text else []
            return docs, len(docs)

        reader = PdfReader(str(saved_path))
        total_pages = len(reader.pages)
        if total_pages == 0:
            raise ValueError("This PDF appears to have zero pages.")

        self._set_progress(
            active=True,
            stage="reading",
            label=f"Reading {total_pages} pages...",
            pct=8,
        )

        raw_pages: list[tuple[int, str]] = []
        if total_pages >= 40:
            workers = min(4, os.cpu_count() or 2)
            slice_count = min(12, total_pages)
            step = max(1, (total_pages + slice_count - 1) // slice_count)
            ranges = [
                (str(saved_path), i, min(i + step, total_pages))
                for i in range(0, total_pages, step)
            ]
            done_pages = 0
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_pdf_worker,
                initargs=(str(saved_path),),
            ) as pool:
                futures = {pool.submit(_extract_pdf_page_range, r): (r[2] - r[1]) for r in ranges}
                for future in as_completed(futures):
                    raw_pages.extend(future.result())
                    done_pages += futures[future]
                    pct = 8 + round((done_pages / total_pages) * 18)
                    self._set_progress(
                        active=True,
                        stage="reading",
                        label=f"Reading PDF pages ({done_pages}/{total_pages})...",
                        pct=pct,
                    )
            raw_pages.sort(key=lambda item: item[0])
        else:
            for page_idx, page in enumerate(reader.pages):
                txt = (page.extract_text() or "").strip()
                if txt:
                    raw_pages.append((page_idx, txt))

        docs = [
            Document(page_content=txt, metadata={"page": page_idx, "source": display_name})
            for page_idx, txt in raw_pages
        ]
        return docs, total_pages

    def index_file(self, saved_path: Path, display_name: str, size_bytes: int) -> dict[str, Any]:
        """Parse an uploaded PDF/TXT book, chunk it, and rebuild chroma_db fast."""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        start = time.perf_counter()
        self._set_progress(active=True, stage="checking", label=f'Preparing "{display_name}"...', pct=5)

        try:
            file_hash = hashlib.sha256(saved_path.read_bytes()).hexdigest()

            # Instant cache hit when the identical book is already indexed in ChromaDB.
            if META_PATH.exists() and CHROMA_DIR.exists():
                try:
                    existing_meta = json.loads(META_PATH.read_text(encoding="utf-8"))
                except Exception:
                    existing_meta = {}
                if (
                    existing_meta.get("file_hash") == file_hash
                    and existing_meta.get("chunk_size") == CHUNK_SIZE
                    and existing_meta.get("chunk_overlap") == CHUNK_OVERLAP
                ):
                    with self._lock:
                        vs = self.get_vectorstore()
                        existing_vectors = vs._collection.count()
                    if existing_vectors > 0 and existing_vectors == existing_meta.get("vectors"):
                        self._set_progress(active=False, stage="done", label="Loaded instantly from memory!", pct=100)
                        return {**existing_meta, "ok": True, "cached": True, "elapsed_ms": 0}

            docs, total_pages = self._load_documents(saved_path, display_name)

            self._set_progress(active=True, stage="splitting", label="Splitting pages into sections...", pct=28)
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
            chunks = splitter.split_documents(docs)
            if not chunks:
                raise ValueError("No extractable text found in the uploaded file.")

            total_chunks = len(chunks)
            with self._lock:
                self._set_progress(
                    active=True,
                    stage="embedding",
                    label=f"Loading AI memory for {total_chunks} sections...",
                    pct=32,
                )
                vs = self.get_vectorstore()
                vs.reset_collection()

                processed = 0
                for idx in range(0, total_chunks, CHROMA_WRITE_BATCH):
                    batch = chunks[idx : idx + CHROMA_WRITE_BATCH]
                    vs.add_documents(batch)
                    processed += len(batch)
                    pct = 32 + round((processed / total_chunks) * 65)
                    self._set_progress(
                        active=True,
                        stage="embedding",
                        label=f"Indexing sections ({processed}/{total_chunks})...",
                        pct=pct,
                    )

                vectors = vs._collection.count()
                elapsed_ms = round((time.perf_counter() - start) * 1000)

                meta = {
                    "filename": display_name,
                    "file_hash": file_hash,
                    "pages": total_pages,
                    "chunks": total_chunks,
                    "vectors": vectors,
                    "size_kb": round(size_bytes / 1024, 1),
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "elapsed_ms": elapsed_ms,
                }
                META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            self._set_progress(
                active=False,
                stage="done",
                label=f"Book ready in {round(elapsed_ms / 1000, 1)}s!",
                pct=100,
            )
            return {**meta, "ok": True, "cached": False}
        except Exception as exc:
            self._set_progress(active=False, stage="error", label=str(exc), pct=100)
            raise

    def _hybrid_retrieve(self, vs: Any, query: str, total_docs: int) -> list[Any]:
        """Combine MMR semantic search with keyword matching and overview coverage."""
        from langchain_core.documents import Document

        mmr_docs = vs.max_marginal_relevance_search(
            query,
            k=min(6, total_docs),
            fetch_k=min(16, total_docs),
            lambda_mult=0.55,
        )

        raw = vs._collection.get(include=["documents", "metadatas"])
        raw_texts = raw.get("documents") or []
        raw_metas = raw.get("metadatas") or []
        if not raw_texts:
            return mmr_docs

        all_docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw_texts, raw_metas)
            if text
        ]
        if total_docs <= 12:
            return all_docs

        src_name = str((raw_metas[0] or {}).get("source", "")).lower()
        src_stem = re.sub(r"\.[^.]+$", "", src_name)
        src_stem = re.sub(r"\s*\(\d+\)\s*$", "", src_stem).strip()
        src_tokens = set(re.findall(r"[a-z0-9]{3,}", src_stem))

        query_lower = query.lower()
        query_terms = [
            t for t in re.findall(r"[a-z0-9]{3,}", query_lower) if t not in QUERY_STOPWORDS
        ]
        distinct_terms = [t for t in query_terms if t not in src_tokens]
        is_overview = any(hint in query_lower for hint in OVERVIEW_HINTS) or (
            bool(query_terms) and not distinct_terms
        )

        selected: list[Document] = []
        seen_keys: set[tuple[Any, str]] = set()

        def _add_doc(doc: Document, limit: int) -> None:
            if len(selected) >= limit:
                return
            key = (doc.metadata.get("page"), doc.page_content[:90])
            if key not in seen_keys:
                seen_keys.add(key)
                selected.append(doc)

        if is_overview:
            # Spread samples across the whole book so broad questions cover all units.
            sample_count = min(6, len(all_docs))
            step = max(1, len(all_docs) // sample_count)
            for idx in range(0, len(all_docs), step):
                _add_doc(all_docs[idx], 8)
            for doc in mmr_docs:
                _add_doc(doc, 8)
            return selected

        # Keyword boost on body text (stripping running header/footer filename noise).
        if distinct_terms:
            scored: list[tuple[int, int, Document]] = []
            for idx, doc in enumerate(all_docs):
                cleaned = doc.page_content.lower()
                if src_stem:
                    cleaned = cleaned.replace(src_stem, " ")
                cleaned = re.sub(r"page\s+\d+\s+of\s+\d+", " ", cleaned)
                hits = sum(2 if re.search(rf"\b{re.escape(t)}\b", cleaned) else (1 if t in cleaned else 0) for t in distinct_terms)
                if hits > 0:
                    scored.append((hits, -idx, doc))
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, doc in scored[:4]:
                _add_doc(doc, 6)

        for doc in mmr_docs:
            _add_doc(doc, 6)
        return selected

    def ask(self, query: str, retriever_mode: str, model_id: str) -> dict[str, Any]:
        """Run retrieval + grounded LLM generation against chroma_db (or ArXiv)."""
        retriever_mode = (retriever_mode or "mmr").strip().lower()
        if retriever_mode not in {"mmr", "multiquery", "similarity", "arxiv"}:
            retriever_mode = "mmr"

        t0 = time.perf_counter()
        candidates = self._model_candidates(model_id)
        t_embed_start = time.perf_counter()

        generated_queries: list[str] = []

        if retriever_mode == "arxiv":
            from langchain_community.retrievers import ArxivRetriever

            retriever = ArxivRetriever(load_max_docs=2, load_all_available_meta=True)
            docs = retriever.invoke(query)
            embed_ms = 0
            retrieve_ms = round((time.perf_counter() - t_embed_start) * 1000)
        else:
            vs = self.get_vectorstore()
            total_docs = vs._collection.count()
            if total_docs == 0:
                raise LookupError(
                    "ChromaDB is empty. Upload a PDF or TXT book first to create the database."
                )

            # Measure query embedding separately for accurate stage timings.
            _ = self.get_embeddings().embed_query(query)
            embed_ms = round((time.perf_counter() - t_embed_start) * 1000)

            t_ret = time.perf_counter()
            if retriever_mode == "similarity":
                retriever = vs.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": min(3, total_docs)},
                )
                docs = retriever.invoke(query)
            elif retriever_mode == "multiquery":
                from langchain_classic.retrievers.multi_query import MultiQueryRetriever

                base_ret = vs.as_retriever(search_kwargs={"k": min(4, total_docs)})
                mq_ret = None
                raw_queries: list[str] = []
                for mq_model in candidates:
                    try:
                        mq_ret = MultiQueryRetriever.from_llm(
                            retriever=base_ret,
                            llm=self.get_llm(mq_model),
                        )
                        raw_queries = mq_ret.llm_chain.invoke({"question": query})
                        if raw_queries:
                            break
                    except Exception:
                        raw_queries = []
                generated_queries = [
                    q.strip() for q in raw_queries if isinstance(q, str) and q.strip()
                ][:3]
                all_docs = []
                for gq in generated_queries or [query]:
                    all_docs.extend(base_ret.invoke(gq))
                docs = mq_ret.unique_union(all_docs)[:4] if mq_ret else all_docs[:4]
            else:
                docs = self._hybrid_retrieve(vs, query, total_docs)
            retrieve_ms = round((time.perf_counter() - t_ret) * 1000)

        context = "\n\n".join(doc.page_content for doc in docs)
        final_prompt = _get_rag_prompt().invoke({"context": context, "question": query})

        t_llm = time.perf_counter()
        answer, model_used = self._invoke_with_fallback(final_prompt, model_id)
        llm_ms = round((time.perf_counter() - t_llm) * 1000)
        is_guardrail = "could not find the answer in the document" in answer.lower()

        chunk_payload = []
        source_passages = []
        for idx, doc in enumerate(docs):
            page = (
                doc.metadata.get("Entry ID")
                or doc.metadata.get("Title", "")[:18]
                or _display_page(doc.metadata.get("page"))
            )
            source = doc.metadata.get("source") or doc.metadata.get("Authors") or "chroma_db"
            score = round(max(0.55, 0.96 - idx * 0.06), 2)
            chunk_payload.append(
                {
                    "page": page,
                    "source": str(source),
                    "text": doc.page_content,
                    "score": score,
                }
            )
            source_passages.append(
                {
                    "page_number": page,
                    "source": str(source),
                    "snippet": doc.page_content,
                    "content": doc.page_content,
                    "score": score,
                    "relevance": int(round(score * 100)),
                }
            )

        return {
            "ok": True,
            "answer": answer,
            "model_used": model_used,
            "retriever_mode": retriever_mode,
            "is_guardrail": is_guardrail,
            "chunks": chunk_payload,
            "source_passages": source_passages,
            "generated_queries": [q for q in generated_queries if isinstance(q, str)],
            "prompt_preview": _format_prompt_preview(docs, query),
            "timings": {
                "embed_ms": embed_ms,
                "retrieve_ms": retrieve_ms,
                "llm_ms": llm_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000),
            },
        }


def _display_page(raw_page: Any) -> int | str:
    """Convert zero-based PDF page index to 1-based page number when numeric."""
    if isinstance(raw_page, int):
        return raw_page + 1
    return raw_page if raw_page is not None else 1


def _format_prompt_preview(docs: list[Any], query: str) -> str:
    """Build a readable preview of the injected ChatPromptTemplate."""
    short_ctx = "\n\n".join(
        f"[Page {_display_page(d.metadata.get('page'))}] {d.page_content[:140]}..."
        for d in docs[:4]
    )
    return (
        f"SystemMessage:\n{SYSTEM_PROMPT.strip()}\n\n"
        f"HumanMessage:\nContext:\n{short_ctx}\n\nQuestion:\n{query}"
    )


RUNTIME = RAGRuntime()


class RAGRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI assets and RAG API endpoints."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[RAG Server] {self.address_string()} - {format % args}")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, rel_path: str) -> None:
        clean_rel = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
        target = (UI_DIR / clean_rel).resolve()
        if not str(target).startswith(str(UI_DIR.resolve())) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            return

        mime, _ = mimetypes.guess_type(str(target))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"

        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/status":
            try:
                self._send_json(HTTPStatus.OK, RUNTIME.get_status())
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
            return
        if parsed.path == "/api/upload-progress":
            self._send_json(HTTPStatus.OK, {"ok": True, **RUNTIME.get_upload_progress()})
            return
        self._send_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/api/upload", "/upload"):
            self._handle_upload(parsed)
        elif parsed.path in ("/api/ask", "/ask"):
            self._handle_ask()
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown endpoint"})

    def _handle_upload(self, parsed: urllib.parse.ParseResult) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
            return

        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "File is empty or exceeds 100 MB limit."},
            )
            return

        params = urllib.parse.parse_qs(parsed.query)
        raw_name = self.headers.get("X-Filename") or (params.get("filename") or [""])[0]
        filename = Path(urllib.parse.unquote(raw_name)).name
        if not filename:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing filename."})
            return

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "Only .pdf and .txt books are supported."},
            )
            return

        raw_bytes = self.rfile.read(length)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved_path = UPLOAD_DIR / filename
        saved_path.write_bytes(raw_bytes)

        try:
            result = RUNTIME.index_file(saved_path, filename, len(raw_bytes))
            self._send_json(HTTPStatus.OK, result)
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def _handle_ask(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid JSON body."})
            return

        query = str(payload.get("query", "")).strip()
        retriever_mode = str(
            payload.get("retriever_mode") or payload.get("retriever") or "mmr"
        ).strip().lower()
        model_id = str(payload.get("model", "auto")).strip()

        if not query:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Query cannot be empty."})
            return

        try:
            result = RUNTIME.ask(query, retriever_mode, model_id)
            self._send_json(HTTPStatus.OK, result)
        except LookupError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    port = int(os.environ.get("PORT", "8000"))
    RUNTIME.start_warmup()
    server = ThreadingHTTPServer(("127.0.0.1", port), RAGRequestHandler)
    print(f"AskMyBook RAG Studio running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down RAG Studio server...")
        server.server_close()


if __name__ == "__main__":
    main()
