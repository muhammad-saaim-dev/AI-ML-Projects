# MultiAgentResearchStudio — 4-Stage Multi-Agent Research Pipeline & Web Studio

An end-to-end **Multi-Agent Research System** built with **Python**, **LangChain**, **Tavily Search**, **BeautifulSoup**, and **Google Gemini (`gemini-3.5-flash-lite`)**. Enter any topic via the web UI or CLI to run a 4-stage pipeline that searches the web, scrapes deep article text, synthesizes a structured research report, and evaluates it with an AI critic.

---

## Architecture & Pipeline

1. **01 — Search Agent (`web_search`):** Uses `TavilyClient` to gather recent titles, URLs, and snippets for the topic.
2. **02 — Reader Agent (`scrape_url`):** Picks the most relevant candidate URL and scrapes clean page text with `requests` + `BeautifulSoup`.
3. **03 — Writer Chain (`writer_chain`):** Synthesizes the search findings and scraped content into a structured report (`Introduction`, `Key Findings`, `Conclusion`, and `Sources`).
4. **04 — Critic Chain (`critic_chain`):** Reviews the draft strictly and returns a `Score: X/10`, `Strengths`, `Areas to Improve`, and a one-line verdict.

---

## Key Features

- **Real-Time Web Studio (`app.py`, `static/`):**
  - Built-in Python `ThreadingHTTPServer` with zero extra web-framework dependencies.
  - **Live SSE Step Tracking (`GET /api/stream`):** Tracks each stage (`idle` -> `running` -> `completed` / `error`) with pulsing accent borders, spinners, green completion checkmarks, and per-stage execution durations (`2.4s`).
  - **Interactive Report Workspace:** Tabbed views (`Report & Critic`, `Search Results`, `Scraped Content`), Markdown formatting with clickable source links, Critic score gauge bar, Copy button, and `.md` report download.
- **CLI Mode (`pipeline.py`):** Run the full 4-stage pipeline interactively from the terminal.

---

## Project Structure

```text
MultiAgentResearchStudio/
├── app.py              # ThreadingHTTPServer backend, SSE step streaming, REST API
├── pipeline.py         # 4-stage multi-agent orchestration (Search -> Reader -> Writer -> Critic)
├── agents.py           # Gemini LLM config, Search/Reader agents, Writer/Critic chains
├── tools.py            # LangChain @tool definitions (web_search, scrape_url)
├── static/
│   ├── index.html      # Studio layout, live EventSource step tracker & Markdown renderer
│   └── style.css       # Pastel Aurora SaaS theme & stage state animations
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
└── .gitignore
```

---

## Setup & Usage

1. **Create and activate a virtual environment:**
   ```bash
   uv venv
   # Windows PowerShell
   .\.venv\Scripts\activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   uv pip install -r requirements.txt
   ```

3. **Configure API keys:**
   Copy `.env.example` to `.env` and fill in your keys:
   ```env
   GOOGLE_API_KEY="your_google_api_key_here"
   TAVILY_API_KEY="your_tavily_api_key_here"
   ```

4. **Launch the Web UI:**
   ```bash
   python app.py
   ```
   Then open `http://127.0.0.1:8000` in your browser.

   Or run in CLI mode:
   ```bash
   python pipeline.py
   ```
