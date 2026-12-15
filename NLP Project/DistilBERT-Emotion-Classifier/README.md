# Real-Time Emotion Classifier using DistilBERT

An end-to-end NLP text classification project powered by a fine-tuned **DistilBERT** model (`DistilBertForSequenceClassification`), a dependency-free **pure-PyTorch** inference + `WordPiece` tokenizer engine, and a clean web UI for real-time emotion analysis.

---

## Project Overview

This model takes any English sentence (up to `512` tokens) and classifies it into one of **6 emotion categories**:

| ID | Emotion |
| :---: | :--- |
| `0` | `sadness` |
| `1` | `joy` |
| `2` | `love` |
| `3` | `anger` |
| `4` | `fear` |
| `5` | `surprise` |

---

## Model & Architecture Details

- **Architecture:** `DistilBertForSequenceClassification` (`6` Transformer layers, `12` attention heads, `768` hidden dimension, `3072` FFN dimension, `gelu` activation)
- **Classification Head:** `pre_classifier` (`768 -> 768` + `ReLU`) followed by `classifier` (`768 -> 6`)
- **Parameters:** `66,958,086` across `104` tensors (`float32`, stored in `model.safetensors` — ~255.4 MiB / 267.8 MB, excluded from Git due to GitHub's 100 MB file limit; distributed via **GitHub Releases**)
- **Tokenizer:** `BertTokenizer` (`WordPiece` with `##` subword prefix, `30,522` vocabulary size, lowercase normalization, `[CLS] ... [SEP]` sequence format, max length `512`)
- **Pure-PyTorch Inference:** [`inference.py`](inference.py) implements a custom `.safetensors` binary reader, `WordPieceTokenizer`, and `DistilBertForSequenceClassification` directly in PyTorch — so it runs cleanly without requiring `transformers` or `safetensors` packages.

---

## Web UI Features

- Clean, minimal single-page interface ([`index.html`](index.html)) served by **Starlette + Uvicorn** ([`app.py`](app.py))
- Quick-test sample pills for all 6 emotions (**Joy**, **Sadness**, **Love**, **Anger**, **Fear**, **Surprise**)
- Live character counter and `Ctrl + Enter` keyboard shortcut
- Top predicted emotion card with animated confidence ring, token count, inference latency (ms), and softmax probability bars for all 6 classes

---

## Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/muhammad-saaim-dev/AI-ML-Projects.git
cd "AI-ML-Projects/NLP Project/DistilBERT-Emotion-Classifier"
```

### 2. Get Model Weights (`model.safetensors`)
Download `model.safetensors` (~267.8 MB) from this repository's **GitHub Releases** and place it inside `NLP Project/DistilBERT-Emotion-Classifier/`.

### 3. Install Dependencies & Run the Web UI
```bash
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:8000** in your browser. *(Optional flags: `--host` and `--port`, e.g. `python app.py --port 8080`.)*

---

## Project Structure

```text
DistilBERT-Emotion-Classifier/
├── app.py                  # Starlette + Uvicorn API and web UI server
├── inference.py            # Pure-PyTorch DistilBERT model, WordPiece tokenizer & safetensors loader
├── index.html              # Single-page Emotion Classifier UI
├── config.json             # DistilBERT architecture & id2label config
├── tokenizer.json          # WordPiece vocabulary & normalizer definition
├── tokenizer_config.json   # Tokenizer settings
├── requirements.txt        # Minimal runtime dependencies
├── .gitignore              # Excludes model.safetensors (>100 MB) and Python caches
└── README.md               # Project description & setup guide
```
