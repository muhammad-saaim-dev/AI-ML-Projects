import base64
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import uvicorn
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "mnist_ann.pth"
INDEX_PATH = BASE_DIR / "index.html"

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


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


MODEL = load_model()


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


async def home(_: Request) -> HTMLResponse:
    return HTMLResponse(INDEX_PATH.read_text(encoding="utf-8"))


async def predict(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    data_url = payload.get("image", "")
    if not isinstance(data_url, str) or "," not in data_url:
        return JSONResponse({"error": "Missing image data."}, status_code=400)

    try:
        encoded = data_url.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded)
    except Exception:
        return JSONResponse({"error": "Invalid image encoding."}, status_code=400)

    tensor = preprocess_canvas_image(image_bytes)
    if tensor is None:
        return JSONResponse({"error": "Please draw a digit first."}, status_code=400)

    with torch.no_grad():
        logits = MODEL(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()

    prediction = int(max(range(10), key=lambda idx: probs[idx]))
    confidence = float(probs[prediction])

    return JSONResponse(
        {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": probs,
        }
    )


app = Starlette(
    routes=[
        Route("/", home, methods=["GET"]),
        Route("/predict", predict, methods=["POST"]),
    ]
)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
