"""FastAPI backend and static UI server for PetLens AI (ConvNeXt-Base Oxford-IIIT Pet)."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.exceptions import HTTPException as StarletteHTTPException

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
    if isinstance(value, bool):
        return value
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


def _error_response(message: str, status_code: int = 400) -> JSONResponse:
    """Return a consistent JSON error payload compatible with the frontend."""
    return JSONResponse({"error": message}, status_code=status_code)


app = FastAPI(
    title="PetLens AI · Oxford Pets ConvNeXt-Base API",
    description="37-breed cat & dog classifier with Grad-CAM spatial attention and batch inference.",
    version="2.0.0",
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Normalize HTTP errors to {'error': ...}."""
    return _error_response(str(exc.detail or "Request failed"), status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Normalize validation errors to {'error': ...}."""
    first_err = exc.errors()[0] if exc.errors() else {}
    msg = first_err.get("msg", "Invalid request payload.")
    return _error_response(msg, status_code=400)


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page PetLens AI web application."""
    return FileResponse(
        STATIC_DIR / "index.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/health")
@app.get("/health")
async def get_health() -> dict[str, Any]:
    """Return runtime health and loaded model details."""
    return CLASSIFIER.status_dict()


@app.get("/api/info")
async def get_info() -> dict[str, Any]:
    """Return runtime status, model metadata, 37 breed classes, and sample list."""
    return {
        "runtime": CLASSIFIER.status_dict(),
        "model": MODEL_METADATA,
        "classes": OXFORD_PETS_CLASSES,
        "samples": _list_samples(),
    }


@app.post("/api/predict")
async def predict_image(
    file: UploadFile | None = File(default=None),
    top_k: str | None = Form(default=None),
    gradcam: str | None = Form(default=None),
    target_class_idx: str | None = Form(default=None),
) -> Any:
    """Run breed classification and optional Grad-CAM on an uploaded image."""
    if file is None:
        return _error_response("Missing 'file' image upload.", status_code=400)

    filename = file.filename or "uploaded_image.png"
    try:
        raw_bytes = await file.read()
        image = _decode_upload_image(raw_bytes, filename)
        parsed_top_k = _parse_optional_int(top_k) or 5
        compute_gradcam = _parse_bool(gradcam, default=True)
        parsed_target_idx = _parse_optional_int(target_class_idx)
    except ValueError as exc:
        return _error_response(str(exc), status_code=400)

    result = await run_in_threadpool(
        CLASSIFIER.predict,
        image=image,
        top_k=parsed_top_k,
        compute_gradcam=compute_gradcam,
        target_class_idx=parsed_target_idx,
    )
    result["filename"] = filename
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.post("/api/predict-sample")
async def predict_sample(request: Request) -> Any:
    """Run breed classification and optional Grad-CAM on a curated sample image."""
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError("Invalid JSON body.")
    except Exception:
        return _error_response("Invalid JSON body.", status_code=400)

    filename = str(payload.get("filename", "")).strip()
    if not filename or Path(filename).name != filename:
        return _error_response("Invalid sample filename.", status_code=400)

    sample_path = (SAMPLES_DIR / filename).resolve()
    if not sample_path.is_file() or sample_path.parent != SAMPLES_DIR.resolve():
        return _error_response(f"Sample '{filename}' not found.", status_code=404)

    try:
        top_k = int(payload.get("top_k", 5))
        compute_gradcam = _parse_bool(payload.get("gradcam", True), default=True)
        target_class_idx = payload.get("target_class_idx")
        if target_class_idx is not None:
            target_class_idx = int(target_class_idx)
        with Image.open(sample_path) as img:
            img.load()
            image = img.copy()
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        return _error_response(str(exc), status_code=400)

    result = await run_in_threadpool(
        CLASSIFIER.predict,
        image=image,
        top_k=top_k,
        compute_gradcam=compute_gradcam,
        target_class_idx=target_class_idx,
    )
    result["filename"] = filename
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.post("/api/predict-batch")
async def predict_batch(files: list[UploadFile] | None = File(default=None)) -> Any:
    """Run fast no-grad classification across up to 16 uploaded images."""
    if not files:
        return _error_response("No files provided in 'files'.", status_code=400)
    if len(files) > MAX_BATCH_FILES:
        return _error_response(
            f"Maximum {MAX_BATCH_FILES} images allowed per batch.",
            status_code=400,
        )

    uploads: list[tuple[str, bytes]] = []
    total_bytes = 0
    for upload in files:
        raw_bytes = await upload.read()
        total_bytes += len(raw_bytes)
        if total_bytes > MAX_BATCH_REQUEST_BYTES:
            return _error_response(
                f"Request body exceeds {MAX_BATCH_REQUEST_BYTES // (1024 * 1024)} MB limit.",
                status_code=400,
            )
        uploads.append((upload.filename or "image", raw_bytes))

    batch_start = time.perf_counter()
    items: list[dict[str, Any]] = []

    for fname, raw_bytes in uploads:
        try:
            image = _decode_upload_image(raw_bytes, fname)
            res = await run_in_threadpool(
                CLASSIFIER.predict,
                image=image,
                top_k=3,
                compute_gradcam=False,
            )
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

    return JSONResponse(
        {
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
        },
        headers={"Cache-Control": "no-store"},
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


def main() -> None:
    """Start Uvicorn server for local usage."""
    port = int(os.environ.get("PORT", "8000"))
    print(f"PetLens AI (FastAPI) running at http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
