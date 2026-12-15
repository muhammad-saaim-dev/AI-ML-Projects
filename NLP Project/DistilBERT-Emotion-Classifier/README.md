# Real-Time Emotion Classifier using DistilBERT

An end-to-end NLP text classification project comparing classical ML baselines against a fine-tuned **DistilBERT** Transformer (`DistilBertForSequenceClassification`) on the **`dair-ai/emotion`** dataset (`92.35%` test accuracy), paired with a dependency-free **pure-PyTorch** inference + `WordPiece` tokenizer engine and a clean web UI.

---

## Model Progression & Benchmark Results

Trained and evaluated in [`NLP_Code.ipynb`](NLP_Code.ipynb) across **6 emotion classes** (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`):

| Model / Pipeline | Vectorizer / Setup | Test Accuracy |
| :--- | :--- | :---: |
| Multinomial Naive Bayes | TF-IDF (`train_test_split`, `test_size=0.33`) | 66.10% |
| Multinomial Naive Bayes | Bag-of-Words (`CountVectorizer`) | 76.50% |
| Logistic Regression | TF-IDF (`max_iter=1000`) | 84.73% |
| LinearSVC (`C=1.0`) | TF-IDF | 88.79% |
| Tuned LinearSVC (`GridSearchCV`) | TF-IDF (`ngram_range=(1,2)`, `sublinear_tf=True`) | 90.30% |
| **Fine-Tuned DistilBERT** | **`distilbert-base-uncased` (`2` epochs, `lr=2e-5`)** | **92.35%** |

---

## Model & Architecture Details

| ID | Emotion |
| :---: | :--- |
| `0` | `sadness` |
| `1` | `joy` |
| `2` | `love` |
| `3` | `anger` |
| `4` | `fear` |
| `5` | `surprise` |

- **Architecture:** `DistilBertForSequenceClassification` (`6` Transformer layers, `12` attention heads, `768` hidden dimension, `3072` FFN dimension, `gelu` activation)
- **Classification Head:** `pre_classifier` (`768 -> 768` + `ReLU`) followed by `classifier` (`768 -> 6`)
- **Parameters:** `66,958,086` across `104` tensors (`float32`, saved as `model.safetensors` — ~255.4 MiB / 267.8 MB, excluded from Git due to GitHub's 100 MB file limit; distribute via **GitHub Releases** or regenerate via [`NLP_Code.ipynb`](NLP_Code.ipynb))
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
Download `model.safetensors` (~267.8 MB) from this repository's **GitHub Releases** (or run [`NLP_Code.ipynb`](NLP_Code.ipynb) on Google Colab GPU to generate and export it) and place it inside `NLP Project/DistilBERT-Emotion-Classifier/`.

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
├── NLP_Code.ipynb          # Experiment notebook (BoW/TF-IDF baselines -> DistilBERT 92.35%)
├── app.py                  # Starlette + Uvicorn API and web UI server
├── inference.py            # Pure-PyTorch DistilBERT model, WordPiece tokenizer & safetensors loader
├── index.html              # Single-page Emotion Classifier UI
├── config.json             # DistilBERT architecture & id2label config
├── tokenizer.json          # WordPiece vocabulary & normalizer definition
├── tokenizer_config.json   # Tokenizer settings
├── requirements.txt        # Minimal runtime dependencies
├── .gitignore              # Keeps *.ipynb tracked; excludes model.safetensors (>100 MB)
└── README.md               # Project description & setup guide
```
