import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "mnist_ann.pth"
INDEX_PATH = BASE_DIR / "index.html"

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class PredictRequest(BaseModel):
    image: str


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    probabilities: list[float]


class MNIST_ANN(nn.Module):
    """Feed-forward MLP trained on MNIST (matching MNIST_ANN__98_Accuracy.ipynb)."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def load_model() -> MNIST_ANN:
    """Load the trained MNIST_ANN weights in evaluation mode."""
    model = MNIST_ANN()
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.model = load_model()
    yield


app = FastAPI(
    title="MNIST Digit Recognizer API",
    description="FastAPI backend serving the trained PyTorch MNIST ANN model.",
    lifespan=lifespan,
)


def get_model() -> MNIST_ANN:
    model = getattr(app.state, "model", None)
    if model is None:
        model = load_model()
        app.state.model = model
    return model


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, __: RequestValidationError) -> JSONResponse:
    return JSONResponse({"error": "Invalid request payload."}, status_code=422)


def preprocess_canvas_image(image_bytes: bytes) -> torch.Tensor | None:
    """Convert a hand-drawn canvas PNG into a centered, MNIST-normalized (1, 1, 28, 28) tensor."""
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    arr = np.asarray(img, dtype=np.float32)

    # Reject empty canvases early
    mask = arr > 15.0
    if not np.any(mask):
        return None

    # Crop tightly around the drawn digit and scale to fit inside 20x20 (MNIST convention)
    ys, xs = np.where(mask)
    cropped = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    resized = Image.fromarray(cropped).resize((new_w, new_h), Image.Resampling.LANCZOS)
    digit = np.clip(np.asarray(resized, dtype=np.float32), 0.0, 255.0)

    # Center inside 28x28 by center of mass without clipping edges
    total_mass = float(digit.sum())
    if total_mass <= 0.0:
        return None

    grid_y, grid_x = np.indices((new_h, new_w), dtype=np.float32)
    cy = float((grid_y * digit).sum() / total_mass)
    cx = float((grid_x * digit).sum() / total_mass)

    top = int(np.clip(round(13.5 - cy), 0, 28 - new_h))
    left = int(np.clip(round(13.5 - cx), 0, 28 - new_w))

    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[top : top + new_h, left : left + new_w] = digit

    normalized = (canvas / 255.0 - MNIST_MEAN) / MNIST_STD
    return torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
    return HTMLResponse(INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    if "," not in payload.image:
        raise HTTPException(status_code=400, detail="Missing image data.")

    try:
        encoded = payload.image.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded, validate=True)
        tensor = preprocess_canvas_image(image_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image encoding.")

    if tensor is None:
        raise HTTPException(status_code=400, detail="Please draw a digit first.")

    model = get_model()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    prediction = int(max(range(10), key=lambda idx: probs[idx]))
    confidence = float(probs[prediction])

    return PredictResponse(
        prediction=prediction,
        confidence=confidence,
        probabilities=probs,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
