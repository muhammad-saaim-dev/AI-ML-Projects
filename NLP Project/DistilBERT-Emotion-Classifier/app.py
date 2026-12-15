"""Lightweight Starlette web server for the DistilBERT Emotion Classifier UI."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from inference import EmotionClassifier

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: Starlette):
    app.state.classifier = EmotionClassifier(BASE_DIR)
    yield


async def index(request: Request) -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


async def health(request: Request) -> JSONResponse:
    clf: EmotionClassifier = request.app.state.classifier
    return JSONResponse({"status": "ok", "labels": list(clf.id2label.values())})


async def predict(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "JSON body must be an object."}, status_code=400)

    text = str(payload.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Please enter a sentence to analyze."}, status_code=400)

    clf: EmotionClassifier = request.app.state.classifier
    result = await anyio.to_thread.run_sync(clf.predict, text)
    return JSONResponse(
        {
            "top_label": result.top_label,
            "confidence": result.confidence,
            "scores": result.scores,
            "token_count": result.token_count,
            "latency_ms": result.latency_ms,
        }
    )


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/predict", predict, methods=["POST"]),
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Emotion Classifier UI server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
