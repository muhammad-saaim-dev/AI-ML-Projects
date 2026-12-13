"""ConvNeXt-Base inference and Grad-CAM service for Oxford-IIIT Pet breed classification."""

from __future__ import annotations

import base64
import io
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms

# Exact 0..36 class mapping used by torchvision.datasets.OxfordIIITPet(target_types="category")
OXFORD_PETS_CLASSES: list[dict[str, Any]] = [
    {"id": 0, "name": "Abyssinian", "species": "Cat"},
    {"id": 1, "name": "American Bulldog", "species": "Dog"},
    {"id": 2, "name": "American Pit Bull Terrier", "species": "Dog"},
    {"id": 3, "name": "Basset Hound", "species": "Dog"},
    {"id": 4, "name": "Beagle", "species": "Dog"},
    {"id": 5, "name": "Bengal", "species": "Cat"},
    {"id": 6, "name": "Birman", "species": "Cat"},
    {"id": 7, "name": "Bombay", "species": "Cat"},
    {"id": 8, "name": "Boxer", "species": "Dog"},
    {"id": 9, "name": "British Shorthair", "species": "Cat"},
    {"id": 10, "name": "Chihuahua", "species": "Dog"},
    {"id": 11, "name": "Egyptian Mau", "species": "Cat"},
    {"id": 12, "name": "English Cocker Spaniel", "species": "Dog"},
    {"id": 13, "name": "English Setter", "species": "Dog"},
    {"id": 14, "name": "German Shorthaired", "species": "Dog"},
    {"id": 15, "name": "Great Pyrenees", "species": "Dog"},
    {"id": 16, "name": "Havanese", "species": "Dog"},
    {"id": 17, "name": "Japanese Chin", "species": "Dog"},
    {"id": 18, "name": "Keeshond", "species": "Dog"},
    {"id": 19, "name": "Leonberger", "species": "Dog"},
    {"id": 20, "name": "Maine Coon", "species": "Cat"},
    {"id": 21, "name": "Miniature Pinscher", "species": "Dog"},
    {"id": 22, "name": "Newfoundland", "species": "Dog"},
    {"id": 23, "name": "Persian", "species": "Cat"},
    {"id": 24, "name": "Pomeranian", "species": "Dog"},
    {"id": 25, "name": "Pug", "species": "Dog"},
    {"id": 26, "name": "Ragdoll", "species": "Cat"},
    {"id": 27, "name": "Russian Blue", "species": "Cat"},
    {"id": 28, "name": "Saint Bernard", "species": "Dog"},
    {"id": 29, "name": "Samoyed", "species": "Dog"},
    {"id": 30, "name": "Scottish Terrier", "species": "Dog"},
    {"id": 31, "name": "Shiba Inu", "species": "Dog"},
    {"id": 32, "name": "Siamese", "species": "Cat"},
    {"id": 33, "name": "Sphynx", "species": "Cat"},
    {"id": 34, "name": "Staffordshire Bull Terrier", "species": "Dog"},
    {"id": 35, "name": "Wheaten Terrier", "species": "Dog"},
    {"id": 36, "name": "Yorkshire Terrier", "species": "Dog"},
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = (224, 224)

MODEL_METADATA: dict[str, Any] = {
    "model_name": "ConvNeXt-Base (Oxford-IIIT Pet)",
    "architecture": "torchvision.models.convnext_base",
    "checkpoint_file": "convnext_base_oxford_pets.pth",
    "num_classes": 37,
    "num_cats": 12,
    "num_dogs": 25,
    "input_size": "224 x 224 RGB",
    "normalization": {
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    },
    "training_summary": {
        "dataset": "Oxford-IIIT Pet (trainval: 3,680 | test: 3,669)",
        "optimizer": "AdamW (lr=1e-4, weight_decay=1e-2)",
        "loss": "CrossEntropyLoss (label_smoothing=0.1)",
        "epochs": 5,
        "best_test_accuracy": 94.88,
        "best_epoch": 4,
        "saved_test_accuracy": 94.33,
        "saved_epoch": 5,
        "baselines": [
            {"name": "ResNet-18 (Frozen Backbone)", "test_accuracy": 86.67, "epochs": 3},
            {"name": "ResNet-18 (Partial Fine-Tune layer4)", "test_accuracy": 88.83, "epochs": 5},
            {"name": "ConvNeXt-Base (Full Fine-Tune, Epoch 4 Peak)", "test_accuracy": 94.88, "epochs": 4},
            {"name": "ConvNeXt-Base (Saved Checkpoint, Epoch 5)", "test_accuracy": 94.33, "epochs": 5},
        ],
    },
}


def _pil_to_data_url(img: Image.Image) -> str:
    """Encode a PIL image to a PNG base64 data URL."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _colormap_heatmap_rgba(cam_2d: np.ndarray) -> Image.Image:
    """Map a normalized [0, 1] 2D activation map to a smooth RGBA heatmap."""
    # Anchor colors: transparent dark navy -> indigo -> magenta/orange -> warm amber -> bright yellow
    anchors = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    reds = np.array([15, 92, 214, 249, 254], dtype=np.float32)
    greens = np.array([23, 35, 58, 132, 232], dtype=np.float32)
    blues = np.array([62, 165, 96, 26, 98], dtype=np.float32)
    alphas = np.array([0, 95, 175, 225, 245], dtype=np.float32)

    flat = np.clip(cam_2d.astype(np.float32), 0.0, 1.0)
    r = np.interp(flat, anchors, reds)
    g = np.interp(flat, anchors, greens)
    b = np.interp(flat, anchors, blues)
    a = np.interp(flat, anchors, alphas)

    rgba = np.stack([r, g, b, a], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _calibration_label(top_prob: float) -> str:
    """Return a human-readable confidence tier for a top-1 probability."""
    if top_prob >= 0.80:
        return "High Confidence"
    if top_prob >= 0.50:
        return "Moderate Confidence"
    return "Uncertain"


class PetBreedClassifier:
    """Thread-safe ConvNeXt-Base wrapper for breed prediction and Grad-CAM attribution."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()

        t0 = time.perf_counter()
        model = models.convnext_base(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(OXFORD_PETS_CLASSES))
        state_dict = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()

        self.model = model
        self.load_seconds = round(time.perf_counter() - t0, 3)
        self.total_params = sum(p.numel() for p in self.model.parameters())
        self.checkpoint_size_mb = round(self.checkpoint_path.stat().st_size / (1024 * 1024), 2)

        self.resize_transform = transforms.Resize(INPUT_SIZE)
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def status_dict(self) -> dict[str, Any]:
        """Return runtime status and model specifications."""
        return {
            "status": "ready",
            "device": str(self.device).upper(),
            "total_params": self.total_params,
            "checkpoint_size_mb": self.checkpoint_size_mb,
            "load_seconds": self.load_seconds,
            "num_classes": len(OXFORD_PETS_CLASSES),
        }

    def predict(
        self,
        image: Image.Image,
        top_k: int = 5,
        compute_gradcam: bool = True,
        target_class_idx: int | None = None,
    ) -> dict[str, Any]:
        """Run inference (and optional Grad-CAM) on a PIL image."""
        t_start = time.perf_counter()

        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        orig_width, orig_height = rgb_image.size
        resized_image = self.resize_transform(rgb_image)
        input_tensor = self.tensor_transform(resized_image).unsqueeze(0).to(self.device)

        top_k = max(1, min(int(top_k), len(OXFORD_PETS_CLASSES)))

        with self._lock:
            if compute_gradcam:
                logits, cam_2d, cam_target_idx = self._forward_with_gradcam(
                    input_tensor, target_class_idx
                )
            else:
                with torch.no_grad():
                    logits = self.model(input_tensor)
                cam_2d = None
                cam_target_idx = None

        probs_tensor = F.softmax(logits[0], dim=0).detach().cpu()
        probs = probs_tensor.numpy()

        top_indices = np.argsort(-probs)[:top_k]
        predictions = []
        for rank, idx in enumerate(top_indices, start=1):
            meta = OXFORD_PETS_CLASSES[int(idx)]
            predictions.append({
                "rank": rank,
                "class_id": meta["id"],
                "name": meta["name"],
                "species": meta["species"],
                "probability": float(probs[idx]),
                "percent": round(float(probs[idx]) * 100.0, 2),
            })

        cat_prob = float(sum(probs[c["id"]] for c in OXFORD_PETS_CLASSES if c["species"] == "Cat"))
        dog_prob = float(sum(probs[c["id"]] for c in OXFORD_PETS_CLASSES if c["species"] == "Dog"))

        top1 = predictions[0]
        top2_prob = predictions[1]["probability"] if len(predictions) > 1 else 0.0
        margin_percent = round((top1["probability"] - top2_prob) * 100.0, 2)

        # Normalized Shannon entropy in [0, 1] (0 = peaked certainty, 1 = uniform uncertainty)
        eps = 1e-12
        entropy = -float(np.sum(probs * np.log(probs + eps)))
        normalized_entropy = round(entropy / math.log(len(OXFORD_PETS_CLASSES)), 4)

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

        result: dict[str, Any] = {
            "top_prediction": top1,
            "predictions": predictions,
            "species_breakdown": {
                "cat_percent": round(cat_prob * 100.0, 2),
                "dog_percent": round(dog_prob * 100.0, 2),
            },
            "diagnostics": {
                "confidence_tier": _calibration_label(top1["probability"]),
                "top2_margin_percent": margin_percent,
                "normalized_entropy": normalized_entropy,
                "latency_ms": latency_ms,
                "device": str(self.device).upper(),
                "original_size": f"{orig_width} x {orig_height}",
                "model_input_size": f"{INPUT_SIZE[0]} x {INPUT_SIZE[1]}",
            },
            "visuals": {
                "model_input_url": _pil_to_data_url(resized_image),
                "gradcam_overlay_url": None,
                "gradcam_target": None,
            },
        }

        if cam_2d is not None and cam_target_idx is not None:
            heatmap_rgba = _colormap_heatmap_rgba(cam_2d)
            target_meta = OXFORD_PETS_CLASSES[cam_target_idx]
            result["visuals"]["gradcam_overlay_url"] = _pil_to_data_url(heatmap_rgba)
            result["visuals"]["gradcam_target"] = {
                "class_id": target_meta["id"],
                "name": target_meta["name"],
                "species": target_meta["species"],
            }

        return result

    def _forward_with_gradcam(
        self, input_tensor: torch.Tensor, target_class_idx: int | None
    ) -> tuple[torch.Tensor, np.ndarray, int]:
        """Compute logits and normalized 224x224 Grad-CAM map from final ConvNeXt features."""
        activations: dict[str, torch.Tensor] = {}

        def _capture_features(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            output.retain_grad()
            activations["feat"] = output

        handle = self.model.features.register_forward_hook(_capture_features)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(input_tensor)
                if target_class_idx is None or not (0 <= target_class_idx < len(OXFORD_PETS_CLASSES)):
                    chosen_idx = int(logits[0].argmax().item())
                else:
                    chosen_idx = int(target_class_idx)
                score = logits[0, chosen_idx]
                score.backward()

            feat = activations["feat"]
            grad = feat.grad
            if grad is None:
                cam_2d = np.zeros(INPUT_SIZE, dtype=np.float32)
            else:
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * feat).sum(dim=1, keepdim=True))
                cam_up = F.interpolate(
                    cam, size=INPUT_SIZE, mode="bilinear", align_corners=False
                )[0, 0]
                cam_np = cam_up.detach().cpu().numpy()
                cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
                if cam_max - cam_min > 1e-8:
                    cam_2d = (cam_np - cam_min) / (cam_max - cam_min)
                else:
                    cam_2d = np.zeros(INPUT_SIZE, dtype=np.float32)
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)

        return logits.detach(), cam_2d, chosen_idx

