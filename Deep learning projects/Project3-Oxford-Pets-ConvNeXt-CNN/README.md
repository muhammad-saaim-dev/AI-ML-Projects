# Oxford Pets Vision Studio (`ConvNeXt-Base`)

A 37-breed Cat & Dog classifier fine-tuned on the **Oxford-IIIT Pet** dataset using **ConvNeXt-Base**, paired with an interactive **Vision Studio** web UI featuring live **Grad-CAM spatial attention**, confidence diagnostics, and batch evaluation.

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
- **File:** `convnext_base_oxford_pets.pth` (~334.3 MiB — excluded from Git due to GitHub's 100 MB file limit; attach via **GitHub Releases**)
- **Architecture:** `torchvision.models.convnext_base` with custom head `classifier[2] = nn.Linear(1024, 37)`
- **Parameters:** `87,604,389` (`torch.float32`)
- **Input Spec:** `224 × 224` RGB normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`

---

## Vision Studio Web UI Features

- **Single Inspect:**
  - Drag-and-drop upload, file picker, clipboard paste (`Ctrl+V`), or 1-click sample pet testing (`samples/`)
  - Interactive visual modes: **Grad-CAM** attention overlay (with real-time opacity slider), **224×224 Input**, and **Original**
  - Click any Top-K breed probability row to compute class-specific Grad-CAM attention for that breed
  - Species probability aggregate (`Cat` vs `Dog`), Top-2 margin, normalized Shannon entropy, confidence tier, and session test history
- **Batch Test:**
  - Evaluate up to 16 images in one fast no-grad pass (or run all sample images in one click) and export results as JSON
- **37 Breeds & Model Card:**
  - Experiment accuracy comparison and a searchable/filterable directory of all 37 `OxfordIIITPet` breeds (`#0`–`#36`)

---

## Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/muhammad-saaim-dev/AI-ML-Projects.git
cd "AI-ML-Projects/Deep learning projects/Project3-Oxford-Pets-ConvNeXt-CNN"
```

### 2. Get Model Weights (`convnext_base_oxford_pets.pth`)
Download `convnext_base_oxford_pets.pth` from the repository's **GitHub Releases** (or run [`project3_oxford_pets_transfer_learning.ipynb`](project3_oxford_pets_transfer_learning.ipynb) on Google Colab T4 GPU to generate it) and place it inside this folder.

### 3. Install Dependencies & Run the Web UI
```bash
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:8000** in your browser. *(You can override the port via the `PORT` environment variable.)*

---

## Project Structure

```text
├── app.py                                       # Python stdlib ThreadingHTTPServer API & UI server
├── pet_classifier.py                            # ConvNeXt-Base inference, class mapping & Grad-CAM
├── project3_oxford_pets_transfer_learning.ipynb # Training notebook (ResNet-18 baselines -> ConvNeXt-Base)
├── static/
│   ├── index.html                               # Single-page Vision Studio layout
│   ├── styles.css                               # Dark studio theme & responsive grid
│   └── app.js                                   # Interactive upload, Grad-CAM & batch test client
├── samples/                                     # Ready-to-test sample pet images
├── requirements.txt
└── .gitignore
```
