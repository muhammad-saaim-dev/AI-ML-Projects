"""Stdlib ThreadingHTTPServer web app for ConvNeXt-Base Oxford-IIIT Pet Breed Studio."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import time
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image, UnidentifiedImageError

from pet_classifier import MODEL_METADATA, OXFORD_PETS_CLASSES, PetBreedClassifier

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "convnext_base_oxford_pets.pth"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = BASE_DIR / "samples"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_BATCH_REQUEST_BYTES = 80 * 1024 * 1024
MAX_BATCH_FILES = 16
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

print("Loading ConvNeXt-Base model from:", CHECKPOINT_PATH, flush=True)
CLASSIFIER = PetBreedClassifier(CHECKPOINT_PATH)
print(
    f"Model ready on {CLASSIFIER.device} in {CLASSIFIER.load_seconds}s "
    f"({CLASSIFIER.total_params:,} params)",
    flush=True,
)


def _list_samples() -> list[dict[str, str]]:
    """Discover sample images in the local samples/ folder."""
    if not SAMPLES_DIR.is_dir():
        return []
    samples = []
    for entry in sorted(SAMPLES_DIR.iterdir()):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            label = entry.stem.replace("_", " ").replace("-", " ").title()
            samples.append({
                "filename": entry.name,
                "label": label,
                "url": f"/samples/{entry.name}",
            })
    return samples


def _parse_bool(value: Any, default: bool = True) -> bool:
    """Parse boolean form flags safely."""
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_int(value: Any) -> int | None:
    """Parse an optional integer parameter from form fields."""
    if value is None or str(value).strip() == "":
        return None
    return int(value)


def _decode_upload_image(raw_bytes: bytes, filename: str) -> Image.Image:
    """Validate byte size and open uploaded bytes as a PIL image."""
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File '{filename}' exceeds the 15 MB limit.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"'{filename}' is not a valid image file.") from exc


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, list[tuple[str, bytes]]]]:
    """Parse multipart/form-data body using Python stdlib email parser."""
    if "multipart/form-data" not in content_type.lower():
        raise ValueError("Expected multipart/form-data Content-Type.")

    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    message = BytesParser(policy=email_default_policy).parsebytes(header_block + body)
    if not message.is_multipart():
        raise ValueError("Invalid multipart form payload.")

    fields: dict[str, str] = {}
    files: dict[str, list[tuple[str, bytes]]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files.setdefault(name, []).append((filename, payload))
        else:
            fields[name] = payload.decode("utf-8", errors="replace")

    return fields, files


class VisionRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the SPA UI and inference API."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[HTTP] {self.address_string()} - {format % args}", flush=True)

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.is_file():
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix.lower() == ".js":
            mime_type = "application/javascript; charset=utf-8"
        elif file_path.suffix.lower() == ".css":
            mime_type = "text/css; charset=utf-8"
        elif file_path.suffix.lower() == ".html":
            mime_type = "text/html; charset=utf-8"
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self, max_bytes: int) -> bytes:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("Missing Content-Length header.")
        length = int(length_header)
        if length < 0 or length > max_bytes:
            raise ValueError(f"Request body exceeds {max_bytes // (1024 * 1024)} MB limit.")
        return self.rfile.read(length)

    def _safe_child(self, root: Path, rel_url_path: str) -> Path | None:
        rel_clean = unquote(rel_url_path).lstrip("/")
        candidate = (root / rel_clean).resolve()
        root_resolved = root.resolve()
        if root_resolved not in candidate.parents:
            return None
        return candidate

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path

        if path == "/":
            self._send_file(STATIC_DIR / "index.html")
            return
        if path == "/api/health":
            self._send_json(CLASSIFIER.status_dict())
            return
        if path == "/api/info":
            self._send_json({
                "runtime": CLASSIFIER.status_dict(),
                "model": MODEL_METADATA,
                "classes": OXFORD_PETS_CLASSES,
                "samples": _list_samples(),
            })
            return
        if path.startswith("/static/"):
            target = self._safe_child(STATIC_DIR, path[len("/static/"):])
            if target is None:
                self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                return
            self._send_file(target)
            return
        if path.startswith("/samples/"):
            target = self._safe_child(SAMPLES_DIR, path[len("/samples/"):])
            if target is None:
                self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                return
            self._send_file(target)
            return

        self._send_json({"error": "Route not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path

        if path == "/api/predict":
            self._handle_predict()
            return
        if path == "/api/predict-sample":
            self._handle_predict_sample()
            return
        if path == "/api/predict-batch":
            self._handle_predict_batch()
            return

        self._send_json({"error": "Route not found"}, status=HTTPStatus.NOT_FOUND)

    def _handle_predict(self) -> None:
        try:
            body = self._read_body(MAX_UPLOAD_BYTES + 1024 * 1024)
            fields, files = _parse_multipart(self.headers.get("Content-Type", ""), body)
            uploads = files.get("file") or []
            if not uploads:
                self._send_json({"error": "Missing 'file' image upload."}, status=HTTPStatus.BAD_REQUEST)
                return
            filename, raw_bytes = uploads[0]
            image = _decode_upload_image(raw_bytes, filename or "uploaded_image.png")
            top_k = _parse_optional_int(fields.get("top_k")) or 5
            compute_gradcam = _parse_bool(fields.get("gradcam"), default=True)
            target_class_idx = _parse_optional_int(fields.get("target_class_idx"))
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        result = CLASSIFIER.predict(
            image=image,
            top_k=top_k,
            compute_gradcam=compute_gradcam,
            target_class_idx=target_class_idx,
        )
        result["filename"] = filename or "uploaded_image.png"
        self._send_json(result)

    def _handle_predict_sample(self) -> None:
        try:
            body = self._read_body(1024 * 1024)
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON body."}, status=HTTPStatus.BAD_REQUEST)
            return

        filename = str(payload.get("filename", "")).strip()
        if not filename or Path(filename).name != filename:
            self._send_json({"error": "Invalid sample filename."}, status=HTTPStatus.BAD_REQUEST)
            return

        sample_path = (SAMPLES_DIR / filename).resolve()
        if not sample_path.is_file() or sample_path.parent != SAMPLES_DIR.resolve():
            self._send_json({"error": f"Sample '{filename}' not found."}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            top_k = int(payload.get("top_k", 5))
            compute_gradcam = bool(payload.get("gradcam", True))
            target_class_idx = payload.get("target_class_idx")
            if target_class_idx is not None:
                target_class_idx = int(target_class_idx)
            with Image.open(sample_path) as img:
                img.load()
                image = img.copy()
        except (ValueError, UnidentifiedImageError, OSError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        result = CLASSIFIER.predict(
            image=image,
            top_k=top_k,
            compute_gradcam=compute_gradcam,
            target_class_idx=target_class_idx,
        )
        result["filename"] = filename
        self._send_json(result)

    def _handle_predict_batch(self) -> None:
        try:
            body = self._read_body(MAX_BATCH_REQUEST_BYTES)
            _fields, files = _parse_multipart(self.headers.get("Content-Type", ""), body)
            uploads = files.get("files") or []
            if not uploads:
                self._send_json({"error": "No files provided in 'files'."}, status=HTTPStatus.BAD_REQUEST)
                return
            if len(uploads) > MAX_BATCH_FILES:
                self._send_json(
                    {"error": f"Maximum {MAX_BATCH_FILES} images allowed per batch."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        batch_start = time.perf_counter()
        items: list[dict[str, Any]] = []

        for filename, raw_bytes in uploads:
            fname = filename or "image"
            try:
                image = _decode_upload_image(raw_bytes, fname)
                res = CLASSIFIER.predict(image=image, top_k=3, compute_gradcam=False)
                items.append({
                    "filename": fname,
                    "ok": True,
                    "top_prediction": res["top_prediction"],
                    "runner_up": res["predictions"][1] if len(res["predictions"]) > 1 else None,
                    "species_breakdown": res["species_breakdown"],
                    "confidence_tier": res["diagnostics"]["confidence_tier"],
                    "latency_ms": res["diagnostics"]["latency_ms"],
                    "thumbnail_url": res["visuals"]["model_input_url"],
                })
            except ValueError as exc:
                items.append({
                    "filename": fname,
                    "ok": False,
                    "error": str(exc),
                })

        total_ms = round((time.perf_counter() - batch_start) * 1000.0, 1)
        succeeded = [item for item in items if item.get("ok")]
        avg_conf = (
            round(sum(x["top_prediction"]["percent"] for x in succeeded) / len(succeeded), 2)
            if succeeded
            else 0.0
        )
        cat_count = sum(1 for x in succeeded if x["top_prediction"]["species"] == "Cat")
        dog_count = sum(1 for x in succeeded if x["top_prediction"]["species"] == "Dog")

        self._send_json({
            "summary": {
                "total": len(items),
                "succeeded": len(succeeded),
                "failed": len(items) - len(succeeded),
                "total_latency_ms": total_ms,
                "avg_confidence_percent": avg_conf,
                "cats_detected": cat_count,
                "dogs_detected": dog_count,
            },
            "items": items,
        })


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("127.0.0.1", port), VisionRequestHandler)
    print(f"Oxford Pets Vision Studio running at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down server...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
