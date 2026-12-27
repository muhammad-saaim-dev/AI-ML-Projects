# Campus Policy AI — Conditional Agentic RAG Assistant

A production-ready **Conditional Agentic RAG Assistant** built with **LangGraph**, **FastAPI**, **FAISS**, **HuggingFace Embeddings**, and **Google Gemini**. It dynamically classifies student queries by intent, routes policy and fee questions to dedicated PDF vector stores (or handles casual queries directly via LLM), personalizes responses by degree programme (**BCA**, **BBA**, **B.Com (H)**), and serves an interactive SaaS dashboard UI.

---

## Architecture

The workflow is orchestrated as a **LangGraph `StateGraph`** that inspects each incoming query before deciding whether retrieval is needed:

```mermaid
flowchart TD
    START([START]) --> Classifier["classifier_node<br/>(Intent Classification via Gemini)"]
    Classifier -->|academic| AcademicRAG["academic_rag_node<br/>(FAISS: academics_handbook.pdf, k=4)"]
    Classifier -->|fee| FeeRAG["fee_rag_node<br/>(FAISS: fee_structure.pdf, k=4)"]
    Classifier -->|general| General["general_node<br/>(NO_RETRIEVAL_NEEDED)"]

    AcademicRAG --> Response["response_node<br/>(Programme-Personalized Answer)"]
    FeeRAG --> Response
    General --> Response

    Response --> END([END])
```

### Routing Behavior
- **`academic`**: Retrieves top-4 chunks (`chunk_size=800`, `chunk_overlap=100`) from `academics_handbook.pdf` (attendance rules, evaluation scheme, CPI grading, grace marks, promotion, summer training, degree credits).
- **`fee`**: Retrieves top-4 chunks from `fee_structure.pdf` (tuition & 3-year programme costs, payment mode, late payment penalties, refund rules, scholarships, education loan assistance).
- **`general`**: Bypasses FAISS retrieval (`NO_RETRIEVAL_NEEDED`) and answers directly with Gemini.

---

## Key Features

- **Conditional Agentic Routing (LangGraph):** Avoids unnecessary vector lookups on greetings/general queries while isolating academic and financial knowledge bases.
- **Programme-Aware Personalization:** Tailors policy and fee breakdowns to the selected student programme (`BCA`, `BBA`, or `B.Com (H)`).
- **Production FastAPI Backend (`api.py`):**
  - Schema-validated `POST /ask` endpoint returning the answer plus routing metadata (`query_type`, `used_retrieval`, `routing_source`, `document_count`, and `retrieved_context`).
  - `GET /health` readiness check and `GET /` serving the static frontend with `CORSMiddleware` configured.
- **Interactive SaaS Dashboard UI (`static/index.html`):**
  - Responsive light-mode 3-column workspace with programme pills, Knowledge Base explorer, and Popular Queries cards.
  - **Live LangGraph Pipeline Visualizer** highlighting the active node path (`classifier` → `academic_rag` / `fee_rag` / `general` → `response`) on every request.
  - Real-time session metrics (**Queries Sent**, **Last Route Used**, **Response Latency**), **Recent Activity** feed, **Document Retrieval vs. Direct LLM** badges, and collapsible **Retrieved PDF Context** inspector.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Agent Orchestration** | LangGraph (`StateGraph`, conditional edges) |
| **LLM** | Google Gemini (`langchain-google-genai`) |
| **Embeddings & Vector Store** | `sentence-transformers/all-MiniLM-L6-v2` + `FAISS` |
| **PDF Ingestion** | `PyPDFLoader` + `RecursiveCharacterTextSplitter` |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2 |
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript |

---

## Project Structure

```text
Campus-Policy-Agentic-RAG/
├── api.py                   # FastAPI server (/ask, /health, static UI hosting)
├── conditional_RAG.py       # LangGraph StateGraph workflow & FAISS PDF retrievers
├── static/
│   └── index.html           # Responsive SaaS dashboard chat interface
├── academics_handbook.pdf   # Official academic policies & curriculum handbook
├── fee_structure.pdf        # Official programme-wise fee & scholarship document
├── requirements.txt         # Python dependencies
├── .gitignore               # Protects .env, venv, __pycache__, and FAISS caches
└── README.md                # Project documentation
```

---

## Setup & Running Locally

### 1. Clone & Navigate
```bash
git clone https://github.com/muhammad-saaim-dev/AI-ML-Projects.git
cd "AI-ML-Projects/Agentic AI Projects/Campus-Policy-Agentic-RAG"
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the project root (never commit `.env` to version control):
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
*(Alternatively, `GOOGLE_API_KEY` is also supported.)*

### 4. Run the FastAPI Server
```bash
uvicorn api:app --reload
```
Open **http://127.0.0.1:8000** in your browser.

*(Optional)* You can also run the standalone CLI mode directly:
```bash
python conditional_RAG.py
```

---

## API Reference

### `GET /health`
Returns server and compiled graph readiness:
```json
{
  "status": "ok",
  "service": "University Policy & Fee AI Assistant",
  "graph_loaded": true
}
```

### `POST /ask`
Request body:
```json
{
  "query": "What is the annual tuition and total 3-year fee for my programme?",
  "programme": "BCA"
}
```
Response body:
```json
{
  "answer": "...",
  "programme": "BCA",
  "query_type": "fee",
  "used_retrieval": true,
  "routing_source": "Document Retrieval",
  "document_count": 4,
  "retrieved_context": "..."
}
```
