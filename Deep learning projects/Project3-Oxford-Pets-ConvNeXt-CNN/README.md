# PetLens AI — Oxford Pets ConvNeXt-Base Breed Inspector

A 37-breed Cat & Dog classifier fine-tuned on the **Oxford-IIIT Pet** dataset using **ConvNeXt-Base**, paired with the **PetLens AI** light-mode web interface featuring live scanner focus animations, **Grad-CAM** spatial attention, circular confidence gauge diagnostics, and batch evaluation.

---

## Model Highlights & Training Progression

Trained on `torchvision.datasets.OxfordIIITPet` (**3,680** `trainval` images / **3,669** `test` images across **37 breeds**: 12 cat breeds and 25 dog breeds) in [`project3_oxford_pets_transfer_learning.ipynb`](project3_oxford_pets_transfer_learning.ipynb).

| Experiment | Strategy | Epochs | Test Accuracy |
| :--- | :--- | :---: | :---: |
| ResNet-18 | Frozen backbone (`fc` only, `Adam lr=1e-3`) | 3 | 86.67% |
| ResNet-18 | Partial fine-tune (`layer4` + `fc`) | 5 | 88.83% |
| **ConvNeXt-Base** | **Full fine-tune (`AdamW lr=1e-4`, `label_smoothing=0.1`)** | **4 (Peak)** | **94.88%** |
| **ConvNeXt-Base** | **Saved checkpoint (`convnext_base_oxford_pets.pth`)** | **5 (Final)** | **94.33%** |

### Checkpoint Details
- **File:** `convnext_base_oxford_pets.pth` (~334.3 MiB — excluded from Git due to GitHub's 100 MB file limit; distribute via **GitHub Releases**)
- **Architecture:** `torchvision.models.convnext_base` with custom head `classifier[2] = nn.Linear(1024, 37)`
- **Parameters:** `87,604,389` (`torch.float32`)
- **Input Spec:** `224 × 224` RGB normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`

---

## PetLens AI Web UI Features

- **Pet Image Scanner (Single Inspect):**
  - Clean light-mode card layout (`#FAFAFA` canvas, `#FFFFFF` cards, `#10B981` emerald accents)
  - Emerald corner focus brackets and smooth vertical laser scan animation on upload or sample click
  - Drag-and-drop upload, file picker, clipboard paste (`Ctrl+V`), and 1-click circular **Quick Test Pets** avatars (`samples/`)
  - Smooth fade transitions between **Original**, **Grad-CAM Heatmap** (with opacity slider), and **224×224 Input**
- **Classification Result & Diagnostics:**
  - Animated SVG circular confidence gauge and breed match pill
  - **Species Split** bar (`Cat %` vs `Dog %`) and staggered animated **Top-K Matches** list (click any row for class-specific Grad-CAM)
  - Top-2 margin, normalized Shannon entropy, inference latency, and session history
- **Batch Test & Model Explorer:**
  - Evaluate up to 16 images in one fast no-grad pass (or test all curated samples in one click) and export JSON
  - Click the **ConvNeXt-Base • 37 Breeds** header pill to inspect model specs, baselines, and the searchable 37-breed directory

---

## Quickstart

### 1. Place Model Weights (`convnext_base_oxford_pets.pth`)
Download `convnext_base_oxford_pets.pth` from the repository's **GitHub Releases** (or run [`project3_oxford_pets_transfer_learning.ipynb`](project3_oxford_pets_transfer_learning.ipynb) on Google Colab T4 GPU to generate it) and place it inside this folder.

### 2. Install Dependencies & Run the FastAPI Server
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Or run directly with:
```bash
python app.py
```

Open **http://127.0.0.1:8000** in your browser (interactive Swagger API docs at **http://127.0.0.1:8000/docs**). *(You can override the port via `--port` or the `PORT` environment variable.)*

### FastAPI Endpoints (`app.py`)
- `GET /` — Serves `static/index.html`
- `GET /health` & `GET /api/health` — Model readiness, device, parameter count, and checkpoint size
- `GET /api/info` — Runtime status, model metadata, 37 breed classes, and `samples/` list
- `POST /api/predict` — Multipart image inference + optional Grad-CAM
- `POST /api/predict-sample` — JSON inference on a sample image from `samples/`
- `POST /api/predict-batch` — Fast batch inference for up to 16 images
- `GET /docs` — FastAPI interactive OpenAPI documentation

---

## Project Structure

```text
├── app.py                                       # FastAPI + Uvicorn API & static UI server
├── pet_classifier.py                            # ConvNeXt-Base inference, class mapping & Grad-CAM
├── project3_oxford_pets_transfer_learning.ipynb # Training notebook (ResNet-18 baselines -> ConvNeXt-Base)
├── static/
│   ├── index.html                               # PetLens AI light-mode UI layout
│   ├── styles.css                               # Apple/Vercel-inspired styling & laser/gauge animations
│   └── app.js                                   # Scanner, Grad-CAM fade, gauge & batch test client
├── samples/                                     # Ready-to-test sample pet images
├── requirements.txt
└── .gitignore
```
