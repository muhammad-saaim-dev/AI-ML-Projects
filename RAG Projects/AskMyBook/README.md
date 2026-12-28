# AskMyBook — AI Literary Reader (Book-Grounded RAG Studio)

An end-to-end **Retrieval-Augmented Generation (RAG)** web application built with **Python**, **LangChain**, **ChromaDB**, and **Hugging Face (`all-MiniLM-L6-v2`)**. Upload any `.pdf` or `.txt` book in a Warm Paper 3-column Literary Studio interface, switch retrieval strategies on the fly, and get grounded answers with clickable page citations and verified source passage excerpts.

---

## Architecture

```mermaid
flowchart LR
    U["User (3-Column Literary UI)"] -->|"Upload PDF / TXT"| UP["POST /api/upload"]
    UP -->|"pypdf Parallel Extract + Split (1500/150)"| EMB["HuggingFace all-MiniLM-L6-v2"]
    EMB -->|"Persist + SHA-256 Cache"| DB[("ChromaDB (chroma_db/)")]

    U -->|"Question + retriever_mode"| ASK["POST /api/ask"]
    ASK -->|"mmr / multiquery / similarity"| RET["Hybrid / Multi-Query / Similarity Retriever"]
    DB <-->|"Top-k Vectors & Metadata"| RET
    RET -->|"Context Passages"| LLM["init_chat_model Fallback Chain (Groq -> Gemini -> Groq)"]
    LLM -->|"Grounded Answer + source_passages"| U
```

---

## Key Features

- **3-Column Literary Studio (`ui/`):**
  - **Warm Paper Palette:** Warm Paper (`#FAF7F2`), Espresso Ink (`#1C1917`), and Terracotta (`#C2410C`) aesthetic with Light & Dark mode toggle (`localStorage`-persisted).
  - **Left Sidebar:** Brand header, Light/Dark switcher, Active Book card (3D cover graphic, page & vector section counts, drag-and-drop `Upload New Book` trigger), RAG Retrieval Strategy selector (`MMR (Diverse)`, `Multi-Query`, `Similarity`), and `100% Book-Grounded` badge.
  - **Center Reading & Q&A Pane:** Active book header, `+ New Chat`, structured editorial serif response cards with clickable `Page X` citation badges, Multi-Query angle chips, and floating `Ask AI` composer.
  - **Right Panel (`Verified Source Passages`):** Live retrieved excerpts with page numbers and relevance scores; clicking any citation badge highlights and scrolls to the matching passage.
- **Fast Local Indexing Pipeline (`server.py`):**
  - **Background Startup Preloading:** Warms up `HuggingFaceEmbeddings("all-MiniLM-L6-v2")`, ChromaDB, and the primary LLM client in a background thread at startup.
  - **Parallel PDF Extraction:** Uses `ProcessPoolExecutor` with `pypdf.PdfReader` for PDFs with 40+ pages and skips empty pages.
  - **SHA-256 Book Cache:** Re-uploading the exact same file reuses `chroma_db/` immediately without re-embedding.
- **Multi-Strategy Retrieval & Grounded Guardrails:**
  - **`mmr` (Default):** Combines dense MMR (`Maximal Marginal Relevance`) search with body-text keyword matching and distributed book sampling for overview questions.
  - **`multiquery`:** Expands the user's question into multiple search queries using `MultiQueryRetriever`.
  - **`similarity`:** Direct semantic similarity retrieval over ChromaDB.
  - **Strict Guardrail:** Answers strictly from uploaded book context and replies `"I could not find the answer in the document."` when unsupported.
- **Resilient Multi-Provider LLM Chain (`init_chat_model`):**
  - `14s` request timeout with automatic cross-provider fallback: `groq:openai/gpt-oss-120b` → `google_genai:gemini-3.5-flash-lite` → `groq:openai/gpt-oss-20b`.

---

## Project Structure

```text
AskMyBook/
├── server.py               # Built-in ThreadingHTTPServer backend + hybrid RAG pipeline
├── ui/
│   ├── index.html          # 3-column Literary Studio layout
│   ├── styles.css          # Warm Paper Light & Espresso Dark themes
│   └── app.js              # Strategy switching, progress polling & interactive citations
├── documentloaders/        # Standalone document loader & splitter examples (incl. GRU.pdf)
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
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your API key(s) (`GROQ_API_KEY`, `GOOGLE_API_KEY`, etc.):
   ```powershell
   Copy-Item .env.example .env
   ```

3. **Run AskMyBook:**
   ```powershell
   .\.venv\Scripts\python.exe server.py
   ```
   Open **`http://127.0.0.1:8000`** in your browser, upload a `.pdf` or `.txt` book, choose a retrieval strategy, and start asking questions.
