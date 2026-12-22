import json
import mimetypes
import os
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pipeline import run_research_pipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

STEP_PATTERNS = (
    (re.compile(r"^step 1\s*-\s*search agent", re.IGNORECASE), "search"),
    (re.compile(r"^step 2\s*-\s*reader agent", re.IGNORECASE), "reader"),
    (re.compile(r"^step 3\s*-\s*writer is drafting", re.IGNORECASE), "writer"),
    (re.compile(r"^step 4\s*-\s*critic is reviewing", re.IGNORECASE), "critic"),
)


class _ThreadLocalStdout:
    """Route print() lines per worker thread while mirroring to real stdout."""

    def __init__(self, wrapped) -> None:
        self._wrapped = wrapped
        self._local = threading.local()

    def set_callback(self, callback) -> None:
        self._local.callback = callback
        self._local.buffer = ""

    def clear_callback(self) -> None:
        self._local.callback = None
        self._local.buffer = ""

    def write(self, data: str) -> int:
        written = self._wrapped.write(data)
        callback = getattr(self._local, "callback", None)
        if callback is not None and data:
            buf = getattr(self._local, "buffer", "") + data
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                callback(line)
            self._local.buffer = buf
        return written

    def flush(self) -> None:
        self._wrapped.flush()

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


if not isinstance(sys.stdout, _ThreadLocalStdout):
    sys.stdout = _ThreadLocalStdout(sys.stdout)


def _extract_text(value: object) -> str:
    """Normalize plain strings or Gemini content-block lists into clean text."""
    if isinstance(value, str):
        return str(value)
    if isinstance(value, list):
        parts = [
            block.get("text", "")
            for block in value
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if parts:
            return "\n".join(part for part in parts if part)
    return "" if value is None else str(value)


def _normalize_state(state: dict) -> dict:
    """Convert all pipeline output fields into plain strings for the UI."""
    return {key: _extract_text(val) for key, val in state.items()}


class ResearchUIHandler(BaseHTTPRequestHandler):
    """Serve static UI assets and expose the research pipeline API."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        """Print concise request logs."""
        print(f"[Server] {self.address_string()} - {format % args}")

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send(status, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

    def _send_static(self, filename: str) -> None:
        target = (STATIC_DIR / filename).resolve()
        if not target.is_file() or STATIC_DIR not in target.parents:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return
        mime_type, _ = mimetypes.guess_type(target.name)
        self._send(HTTPStatus.OK, f"{mime_type or 'application/octet-stream'}; charset=utf-8", target.read_bytes())

    def _send_sse(self, event_name: str, payload: dict) -> None:
        chunk = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_stream(self, topic: str) -> None:
        clean_topic = topic.strip()
        if not clean_topic:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Topic is required."})
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        pipeline_started = time.perf_counter()
        tracker = {"node": None, "started": 0.0, "next_idx": 0}

        def on_stdout_line(line: str) -> None:
            idx = tracker["next_idx"]
            if idx >= len(STEP_PATTERNS):
                return
            pattern, node_name = STEP_PATTERNS[idx]
            if not pattern.match(line.strip()):
                return
            now = time.perf_counter()
            if tracker["node"] is not None:
                self._send_sse("node", {
                    "node": tracker["node"],
                    "status": "completed",
                    "duration": round(now - tracker["started"], 2),
                })
            tracker["node"] = node_name
            tracker["started"] = now
            tracker["next_idx"] = idx + 1
            self._send_sse("node", {"node": node_name, "status": "running"})

        try:
            sys.stdout.set_callback(on_stdout_line)
            state = _normalize_state(run_research_pipeline(clean_topic))
            now = time.perf_counter()
            if tracker["node"] is not None:
                self._send_sse("node", {
                    "node": tracker["node"],
                    "status": "completed",
                    "duration": round(now - tracker["started"], 2),
                })
            self._send_sse("complete", {
                "topic": clean_topic,
                "elapsed": round(now - pipeline_started, 2),
                "state": state,
            })
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            err_node = tracker["node"] or "search"
            duration = round(time.perf_counter() - tracker["started"], 2) if tracker["node"] else None
            try:
                self._send_sse("node", {"node": err_node, "status": "error", "duration": duration})
                self._send_sse("pipeline_error", {"node": err_node, "error": str(exc)})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
        finally:
            sys.stdout.clear_callback()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_static("index.html")
            return
        if parsed.path == "/style.css":
            self._send_static("style.css")
            return
        if parsed.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        if parsed.path == "/api/stream":
            topic = parse_qs(parsed.query).get("topic", [""])[0]
            self._handle_stream(topic)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
            return

        topic = str(body.get("topic", "")).strip()
        if not topic:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Topic is required."})
            return

        try:
            started_at = time.perf_counter()
            state = _normalize_state(run_research_pipeline(topic))
            elapsed = round(time.perf_counter() - started_at, 2)
            self._send_json(HTTPStatus.OK, {"topic": topic, "elapsed": elapsed, "state": state})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main() -> None:
    """Start the local web server for the research pipeline UI."""
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), ResearchUIHandler)
    print(f"Research UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
