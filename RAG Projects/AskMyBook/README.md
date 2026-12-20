# AskMyBook — Book-Grounded RAG Assistant

An end-to-end **Retrieval-Augmented Generation (RAG)** web application built with **Python**, **LangChain**, **ChromaDB**, and **Hugging Face (`all-MiniLM-L6-v2`)**. Upload any `.pdf` or `.txt` book through a clean web interface and ask questions in plain English—with verifiable page citations, exact quote previews, and strict book-grounded guardrails.

---

## Key Features

- **Layman-Friendly Web Studio (`ui/`):**
  - Clean 2-column layout with a 3D book card, page/section counters, Light & Dark theme toggle, starter prompt cards, formatted Markdown answers, and collapsible book quote citations.
  - Drag-and-drop `.pdf` and `.txt` upload with real-time backend progress (`GET /api/upload-progress`).
- **Fast Local Indexing Pipeline (`server.py`):**
  - **Background Startup Preloading:** Warms up `HuggingFaceEmbeddings("all-MiniLM-L6-v2")` and the primary LLM client in the background at server startup.
  - **Parallel PDF Parsing:** Uses `ProcessPoolExecutor` with `pypdf.PdfReader` for multi-page PDFs (40+ pages) and skips blank pages.
  - **SHA-256 Book Cache:** Re-uploading an already indexed file returns immediately without re-embedding.
- **Hybrid Retrieval + Strictly Book-Grounded Answers:**
  - Combines dense **MMR** (`Maximal Marginal Relevance`) search with exact body-text keyword matching (stripping running header/footer filename noise) and full-book sampling for overview queries.
  - Grounded prompt answers strictly from the uploaded context and explicitly states `"I could not find the answer in the document."` when the answer is not in the book.
- **Resilient Multi-Provider LLM Chain (`init_chat_model`):**
  - Configured with strict `14s` timeouts and automatic cross-provider fallback (`groq:openai/gpt-oss-120b` -> `google_genai:gemini-3.5-flash-lite` -> `groq:openai/gpt-oss-20b`).

---

## Project Structure

```text
AskMyBook/
├── server.py               # Built-in ThreadingHTTPServer backend + hybrid RAG pipeline
├── ui/
│   ├── index.html          # AskMyBook layout & starter prompt cards
│   ├── styles.css          # Light & Dark themes, glass header, 3D book card
│   └── app.js              # Upload progress polling, Markdown rendering & citations
├── documentloaders/        # Standalone document loader & splitter examples
├── retrievers/             # Standalone ArXiv, MMR, and MultiQuery retriever scripts
├── vector store/           # Standalone ChromaDB vector store example
├── create_database.py      # CLI script to build ChromaDB from PDF
├── pdfloader_main.py       # CLI RAG chat loop over ChromaDB
├── textloader_main.py      # TextLoader + LangChain summarization example
├── requirements.txt        # Project dependencies
├── .env.example            # API key template
└── .gitignore
```

---

## Quick Start

1. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your API key(s):
   ```bash
   cp .env.example .env
   ```

3. **Run AskMyBook:**
   ```bash
   python server.py
   ```
   Open **`http://127.0.0.1:8000`** in your browser, upload a PDF or TXT file, and start asking questions.
