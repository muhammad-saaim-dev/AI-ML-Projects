(() => {
  const lightModeBtn = document.getElementById("lightModeBtn");
  const darkModeBtn = document.getElementById("darkModeBtn");

  const statusPill = document.getElementById("statusPill");
  const statusText = document.getElementById("statusText");
  const headerBookBtn = document.getElementById("headerBookBtn");
  const headerBookName = document.getElementById("headerBookName");

  const bookExtBadge = document.getElementById("bookExtBadge");
  const bookCoverTitle = document.getElementById("bookCoverTitle");
  const bookCoverSub = document.getElementById("bookCoverSub");
  const bookNameEl = document.getElementById("bookName");
  const statPagesEl = document.getElementById("statPages");
  const statPassagesEl = document.getElementById("statPassages");

  const strategyGroup = document.getElementById("strategyGroup");
  const strategyHint = document.getElementById("strategyHint");

  const uploadHero = document.getElementById("uploadHero");
  const chatWorkspace = document.getElementById("chatWorkspace");
  const welcomeStage = document.getElementById("welcomeStage");
  const welcomeBookPill = document.getElementById("welcomeBookPill");
  const welcomeHeading = document.getElementById("welcomeHeading");
  const messagesScroll = document.getElementById("messagesScroll");
  const chatMessages = document.getElementById("chatMessages");

  const bookFileInput = document.getElementById("bookFileInput");
  const mainDropzone = document.getElementById("mainDropzone");
  const shelfDropzone = document.getElementById("shelfDropzone");
  const uploadProgress = document.getElementById("uploadProgress");
  const progressLabel = document.getElementById("progressLabel");
  const progressPct = document.getElementById("progressPct");
  const progressFill = document.getElementById("progressFill");
  const backToChatBtn = document.getElementById("backToChatBtn");

  const chatForm = document.getElementById("chatForm");
  const queryInput = document.getElementById("queryInput");

  const passagesPanel = document.getElementById("passagesPanel");
  const passagesCheckBadge = document.getElementById("passagesCheckBadge");
  const passagesList = document.getElementById("passagesList");
  const passagesFooterText = document.getElementById("passagesFooterText");
  const togglePassagesBtn = document.getElementById("togglePassagesBtn");

  const STRATEGY_INFO = {
    mmr: {
      label: "MMR (Diverse)",
      hint: "Maximal Marginal Relevance balances precision with diverse sections across your book."
    },
    multiquery: {
      label: "Multi-Query",
      hint: "Rewrites your question into multiple search angles to catch dispersed book passages."
    },
    similarity: {
      label: "Similarity",
      hint: "Retrieves the closest direct semantic vector matches from ChromaDB."
    }
  };

  const state = {
    ready: false,
    book: null,
    vectors: 0,
    isBusy: false,
    retrieverMode: "mmr",
    activeResponseCard: null,
    currentPassages: []
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(str) {
    let html = escapeHtml(str);
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    return html;
  }

  function extractTitleAndBody(rawAnswer, fallbackTitle) {
    const normalized = String(rawAnswer || "").replace(/\r\n/g, "\n").trim();
    const lines = normalized.split("\n");
    const first = lines[0]?.trim() || "";
    const headingMatch = first.match(/^#{1,3}\s+(.+)$/);
    if (headingMatch) {
      return {
        title: headingMatch[1].replace(/\*\*/g, "").trim(),
        body: lines.slice(1).join("\n").trim()
      };
    }
    const boldTitleMatch = first.match(/^\*\*(.+?)\*\*:?$/);
    if (boldTitleMatch && boldTitleMatch[1].length <= 68) {
      return {
        title: boldTitleMatch[1].trim(),
        body: lines.slice(1).join("\n").trim()
      };
    }
    return {
      title: fallbackTitle,
      body: normalized
    };
  }

  function buildTopicTitle(question) {
    const cleaned = String(question || "")
      .replace(/[?!.]+$/g, "")
      .trim();
    if (!cleaned) return "Literary Answer";
    return cleaned.length > 54 ? `${cleaned.slice(0, 51)}...` : cleaned;
  }

  function formatAnswer(text) {
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    const blocks = [];
    let listType = null;
    let listItems = [];
    let inShortMode = false;

    const flushList = () => {
      if (listItems.length && listType) {
        blocks.push(
          `<${listType}>${listItems.map((item) => `<li>${formatInline(item)}</li>`).join("")}</${listType}>`
        );
      }
      listType = null;
      listItems = [];
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushList();
        continue;
      }

      const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
      const boldLineHeading = !headingMatch && line.match(/^\*\*([^*]{2,56}:?)\*\*$/);
      if (headingMatch || boldLineHeading) {
        flushList();
        const headingText = (headingMatch ? headingMatch[1] : boldLineHeading[1]).trim();
        inShortMode = /^(in short|summary|tl;dr)/i.test(headingText);
        blocks.push(`<h3>${formatInline(headingText)}</h3>`);
        continue;
      }

      const bulletMatch = line.match(/^(?:[-*]|\u2022)\s+(.+)$/);
      if (bulletMatch) {
        inShortMode = false;
        if (listType !== "ul") {
          flushList();
          listType = "ul";
        }
        listItems.push(bulletMatch[1]);
        continue;
      }

      const numMatch = line.match(/^\d+[.)]\s+(.+)$/);
      if (numMatch) {
        inShortMode = false;
        if (listType !== "ol") {
          flushList();
          listType = "ol";
        }
        listItems.push(numMatch[1]);
        continue;
      }

      const quoteMatch = line.match(/^>\s+(.+)$/);
      if (quoteMatch) {
        flushList();
        blocks.push(`<div class="ai-callout">${formatInline(quoteMatch[1])}</div>`);
        continue;
      }

      flushList();
      if (inShortMode) {
        blocks.push(`<div class="ai-callout">${formatInline(line)}</div>`);
        inShortMode = false;
      } else {
        blocks.push(`<p>${formatInline(line)}</p>`);
      }
    }

    flushList();
    return blocks.length ? blocks.join("") : "<p></p>";
  }

  function applyTheme(mode) {
    const isDark = mode === "dark";
    document.body.classList.toggle("theme-dark", isDark);
    lightModeBtn.classList.toggle("active", !isDark);
    darkModeBtn.classList.toggle("active", isDark);
    try {
      localStorage.setItem("askmybook_theme", isDark ? "dark" : "light");
    } catch {
      // Ignore storage errors in restricted contexts.
    }
  }

  function setStrategy(mode) {
    if (!STRATEGY_INFO[mode]) return;
    state.retrieverMode = mode;
    const buttons = strategyGroup.querySelectorAll(".strategy-pill");
    buttons.forEach((btn) => {
      const selected = btn.dataset.mode === mode;
      btn.classList.toggle("active", selected);
      btn.setAttribute("aria-checked", selected ? "true" : "false");
    });
    strategyHint.textContent = STRATEGY_INFO[mode].hint;
  }

  function showUploadScreen(canGoBack) {
    uploadHero.classList.remove("hidden");
    chatWorkspace.classList.add("hidden");
    uploadProgress.classList.remove("visible", "error");
    backToChatBtn.classList.toggle("hidden", !canGoBack);
  }

  function showChatScreen() {
    uploadHero.classList.add("hidden");
    chatWorkspace.classList.remove("hidden");
  }

  function updateBookUI() {
    if (state.ready) {
      const name = state.book?.filename || "Your Book";
      const pages = state.book?.pages ?? 0;
      const vectors = state.book?.vectors ?? state.vectors ?? 0;
      const ext = name.includes(".") ? name.split(".").pop().toUpperCase() : "BOOK";
      const cleanStem = name.replace(/\.[^.]+$/, "");

      statusPill.classList.remove("waiting");
      statusText.textContent = "Ready";
      headerBookName.textContent = name;

      bookExtBadge.textContent = ext.slice(0, 4);
      bookCoverTitle.textContent = cleanStem;
      bookCoverSub.textContent = pages ? `${pages} Pages` : "Indexed";
      bookNameEl.textContent = name;
      statPagesEl.textContent = pages ? pages.toLocaleString() : "—";
      statPassagesEl.textContent = Number(vectors).toLocaleString();

      welcomeBookPill.textContent = name;
      welcomeHeading.textContent = `Ready to explore ${name}`;
      passagesFooterText.textContent = `All answers are backed by verified text from ${name}`;
    } else {
      statusPill.classList.add("waiting");
      statusText.textContent = "No Book";
      headerBookName.textContent = "No book selected";

      bookExtBadge.textContent = "BOOK";
      bookCoverTitle.textContent = "AskMyBook";
      bookCoverSub.textContent = "Local RAG";
      bookNameEl.textContent = "No book yet";
      statPagesEl.textContent = "0";
      statPassagesEl.textContent = "0";

      passagesFooterText.textContent = "Upload a PDF or TXT book to inspect verified source passages.";
    }
  }

  function normalizePassages(data) {
    const raw = Array.isArray(data?.source_passages) && data.source_passages.length
      ? data.source_passages
      : Array.isArray(data?.chunks)
        ? data.chunks
        : [];
    return raw.map((p) => {
      const score = typeof p.score === "number" ? p.score : 0.85;
      const relevance = typeof p.relevance === "number" ? p.relevance : Math.round(score * 100);
      return {
        pageNumber: p.page_number ?? p.page ?? 1,
        snippet: String(p.snippet ?? p.content ?? p.text ?? "").trim(),
        source: String(p.source || state.book?.filename || "book"),
        relevance
      };
    });
  }

  function renderSourcePassages(passages, options = {}) {
    state.currentPassages = passages;
    const isGuardrail = Boolean(options.isGuardrail);
    const highlightPage = options.highlightPage != null ? String(options.highlightPage) : null;

    passagesCheckBadge.classList.toggle("amber", isGuardrail);
    passagesList.innerHTML = "";

    if (!passages.length || isGuardrail) {
      const empty = document.createElement("div");
      empty.className = "passages-empty";
      empty.innerHTML = isGuardrail
        ? `
          <div class="passages-empty-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="8" x2="12" y2="12" />
              <line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
          </div>
          <p>No matching passages were found in this book for that question.</p>
          <span>Try phrasing your question differently or switching to <strong>Multi-Query</strong>.</span>
        `
        : `
          <div class="passages-empty-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
              <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
              <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
            </svg>
          </div>
          <p>Ask a question to view the exact retrieved passages and page numbers from your book.</p>
          <span>Clicking any <strong>Page</strong> badge highlights its matching quote here.</span>
        `;
      passagesList.appendChild(empty);
      return;
    }

    let firstHighlighted = null;

    passages.forEach((passage) => {
      const item = document.createElement("article");
      const matchesPage = highlightPage !== null && String(passage.pageNumber) === highlightPage;
      item.className = `passage-item${matchesPage ? " is-highlighted" : ""}`;
      item.dataset.page = String(passage.pageNumber);

      const isLong = passage.snippet.length > 260;
      const previewText = isLong ? `${passage.snippet.slice(0, 260)}...` : passage.snippet;
      let expanded = false;

      item.innerHTML = `
        <div class="passage-meta-row">
          <span class="passage-badge">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" />
              <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />
            </svg>
            Page ${escapeHtml(passage.pageNumber)} &bull; Relevance: ${escapeHtml(passage.relevance)}%
          </span>
          <button class="passage-expand-btn" type="button" title="${isLong ? "Expand full passage" : "Highlight passage"}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
              <polyline points="15 3 21 3 21 9" />
              <line x1="10" y1="14" x2="21" y2="3" />
            </svg>
          </button>
        </div>
        <blockquote class="passage-quote">&ldquo;${escapeHtml(previewText)}&rdquo;</blockquote>
      `;

      const quoteEl = item.querySelector(".passage-quote");
      const expandBtn = item.querySelector(".passage-expand-btn");

      expandBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (isLong) {
          expanded = !expanded;
          quoteEl.innerHTML = `&ldquo;${escapeHtml(expanded ? passage.snippet : previewText)}&rdquo;`;
        }
        passagesList.querySelectorAll(".passage-item").forEach((el) => el.classList.remove("is-highlighted"));
        item.classList.add("is-highlighted");
      });

      item.addEventListener("click", () => {
        passagesList.querySelectorAll(".passage-item").forEach((el) => el.classList.remove("is-highlighted"));
        item.classList.add("is-highlighted");
      });

      passagesList.appendChild(item);
      if (matchesPage && !firstHighlighted) {
        firstHighlighted = item;
      }
    });

    if (firstHighlighted) {
      firstHighlighted.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function formatTimeNow() {
    return new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }

  function resetConversation() {
    chatMessages.innerHTML = "";
    welcomeStage.classList.remove("hidden");
    messagesScroll.scrollTop = 0;
    state.activeResponseCard = null;
    renderSourcePassages([]);
  }

  function addUserMessage(text) {
    welcomeStage.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-user-row";
    row.innerHTML = `
      <div class="user-pill">
        <span class="user-pill-icon" aria-hidden="true">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
            <path d="M12 12c2.7 0 4.8-2.1 4.8-4.8S14.7 2.4 12 2.4 7.2 4.5 7.2 7.2 9.3 12 12 12zm0 2.4c-3.2 0-9.6 1.6-9.6 4.8v2.4h19.2v-2.4c0-3.2-6.4-4.8-9.6-4.8z" />
          </svg>
        </span>
        <span class="user-pill-text">${escapeHtml(text)}</span>
        <span class="user-pill-time">${escapeHtml(formatTimeNow())}</span>
      </div>
    `;
    chatMessages.appendChild(row);
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
  }

  function addPendingAssistantCard() {
    welcomeStage.classList.add("hidden");
    const card = document.createElement("article");
    card.className = "ai-card";
    card.innerHTML = `
      <div class="ai-card-header">
        <div class="ai-card-title-wrap">
          <span class="sparkle-icon" aria-hidden="true">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 2l2.3 7.7L22 12l-7.7 2.3L12 22l-2.3-7.7L2 12l7.7-2.3L12 2z" />
            </svg>
          </span>
          <h3 class="ai-card-title">Searching your book...</h3>
        </div>
      </div>
      <div class="typing-dots"><span></span><span></span><span></span></div>
    `;
    chatMessages.appendChild(card);
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
    return card;
  }

  function addAssistantCard(question, data) {
    welcomeStage.classList.add("hidden");
    const passages = normalizePassages(data);
    const isGuardrail = Boolean(data?.is_guardrail);
    const { title, body } = extractTitleAndBody(data?.answer || "", buildTopicTitle(question));

    const uniquePages = [...new Set(passages.map((p) => String(p.pageNumber)))];
    const card = document.createElement("article");
    card.className = "ai-card active-card";

    if (state.activeResponseCard) {
      state.activeResponseCard.classList.remove("active-card");
    }
    state.activeResponseCard = card;

    const headerHtml = `
      <div class="ai-card-header">
        <div class="ai-card-title-wrap">
          <span class="sparkle-icon" aria-hidden="true">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 2l2.3 7.7L22 12l-7.7 2.3L12 22l-2.3-7.7L2 12l7.7-2.3L12 2z" />
            </svg>
          </span>
          <h3 class="ai-card-title">${escapeHtml(title)}</h3>
        </div>
        <div class="ai-card-citations">
          ${!isGuardrail ? uniquePages.map((p) => `
            <button class="page-badge" type="button" data-page="${escapeHtml(p)}">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z" />
                <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z" />
              </svg>
              Page ${escapeHtml(p)}
            </button>
          `).join("") : ""}
          <button class="copy-mini-btn" type="button">Copy</button>
        </div>
      </div>
    `;

    const generatedQueries = Array.isArray(data?.generated_queries) ? data.generated_queries : [];
    const mqHtml = generatedQueries.length
      ? `
        <div class="multiquery-bar">
          <span class="multiquery-label">Multi-Query Angles:</span>
          ${generatedQueries.map((q) => `<span class="multiquery-chip">${escapeHtml(q)}</span>`).join("")}
        </div>
      `
      : "";

    const guardrailHtml = isGuardrail
      ? `<div class="ai-guardrail-banner">Not found in the uploaded book context.</div>`
      : "";

    const modeLabel = STRATEGY_INFO[data?.retriever_mode]?.label || STRATEGY_INFO[state.retrieverMode].label;
    const totalMs = data?.timings?.total_ms;
    const timingText = typeof totalMs === "number" ? `${(totalMs / 1000).toFixed(2)}s` : "";

    card.innerHTML = `
      ${headerHtml}
      ${mqHtml}
      ${guardrailHtml}
      <div class="ai-body">${formatAnswer(body || data?.answer || "")}</div>
      <div class="ai-meta-foot">
        <span>Strategy: <strong>${escapeHtml(modeLabel)}</strong>${data?.model_used ? ` &middot; ${escapeHtml(data.model_used)}` : ""}</span>
        <span>${escapeHtml(timingText)}</span>
      </div>
    `;

    const copyBtn = card.querySelector(".copy-mini-btn");
    copyBtn?.addEventListener("click", async (e) => {
      e.stopPropagation();
      try {
        await navigator.clipboard.writeText(data?.answer || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1400);
      } catch {
        copyBtn.textContent = "Copied";
      }
    });

    const pageBadges = card.querySelectorAll(".page-badge");
    pageBadges.forEach((badge) => {
      badge.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.activeResponseCard) {
          state.activeResponseCard.classList.remove("active-card");
        }
        card.classList.add("active-card");
        state.activeResponseCard = card;

        card.querySelectorAll(".page-badge").forEach((b) => b.classList.remove("active"));
        badge.classList.add("active");
        renderSourcePassages(passages, {
          isGuardrail,
          highlightPage: badge.dataset.page
        });
      });
    });

    card.addEventListener("click", () => {
      if (state.activeResponseCard && state.activeResponseCard !== card) {
        state.activeResponseCard.classList.remove("active-card");
      }
      card.classList.add("active-card");
      state.activeResponseCard = card;
      renderSourcePassages(passages, { isGuardrail });
    });

    chatMessages.appendChild(card);
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
    renderSourcePassages(passages, { isGuardrail });
  }

  async function uploadBook(file) {
    if (!file || state.isBusy) return;
    const ext = file.name.split(".").pop()?.toLowerCase();
    if (!["pdf", "txt"].includes(ext)) {
      showUploadScreen(state.ready);
      uploadProgress.classList.add("visible", "error");
      progressLabel.textContent = "Please choose a .pdf or .txt file.";
      progressPct.textContent = "";
      progressFill.style.width = "100%";
      return;
    }

    state.isBusy = true;
    showUploadScreen(false);
    uploadProgress.classList.remove("error");
    uploadProgress.classList.add("visible");
    progressLabel.textContent = `Uploading "${file.name}"...`;
    progressPct.textContent = "4%";
    progressFill.style.width = "4%";

    const timer = setInterval(async () => {
      try {
        const pResp = await fetch("/api/upload-progress", { cache: "no-store" });
        const pData = await pResp.json();
        if (pResp.ok && pData.ok && typeof pData.pct === "number" && pData.pct > 0) {
          progressFill.style.width = `${pData.pct}%`;
          progressPct.textContent = `${pData.pct}%`;
          if (pData.label) {
            progressLabel.textContent = pData.label;
          }
        }
      } catch {
        // Ignore transient polling hiccups.
      }
    }, 300);

    try {
      const resp = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name)
        },
        body: file
      });
      const data = await resp.json();
      clearInterval(timer);

      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Could not read this file.");
      }

      progressFill.style.width = "100%";
      progressPct.textContent = "100%";
      if (data.cached) {
        progressLabel.textContent = "Book already in memory — ready!";
      } else if (typeof data.elapsed_ms === "number") {
        progressLabel.textContent = `Book ready in ${(data.elapsed_ms / 1000).toFixed(1)}s!`;
      } else {
        progressLabel.textContent = "Book ready!";
      }

      state.ready = true;
      state.vectors = data.vectors;
      state.book = data;
      updateBookUI();

      setTimeout(() => {
        showChatScreen();
        resetConversation();
      }, 360);
    } catch (err) {
      clearInterval(timer);
      uploadProgress.classList.add("error");
      progressLabel.textContent = err.message || "Upload failed.";
      progressPct.textContent = "";
      progressFill.style.width = "100%";
      backToChatBtn.classList.toggle("hidden", !state.ready);
    } finally {
      bookFileInput.value = "";
      state.isBusy = false;
    }
  }

  async function sendQuestion(question) {
    const trimmed = question.trim();
    if (!trimmed || state.isBusy) return;
    state.isBusy = true;

    addUserMessage(trimmed);
    queryInput.value = "";
    queryInput.style.height = "auto";

    const pending = addPendingAssistantCard();
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 35000);

    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          query: trimmed,
          retriever_mode: state.retrieverMode,
          retriever: state.retrieverMode,
          model: "auto"
        })
      });
      const data = await resp.json();

      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Something went wrong.");
      }

      pending.remove();
      addAssistantCard(trimmed, data);
    } catch (err) {
      pending.remove();
      const msg =
        err?.name === "AbortError"
          ? "Request took too long. Please try asking again."
          : err.message || "Something went wrong.";
      addAssistantCard(trimmed, {
        answer: msg,
        is_guardrail: true,
        source_passages: []
      });
    } finally {
      clearTimeout(timeoutId);
      state.isBusy = false;
    }
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/status", { cache: "no-store" });
      const data = await resp.json();
      state.vectors = data.vectors || 0;
      state.book = data.book || null;
      state.ready = Boolean(data.ready);
      updateBookUI();

      if (state.ready) {
        showChatScreen();
        resetConversation();
      } else {
        showUploadScreen(false);
        renderSourcePassages([]);
      }
    } catch {
      state.ready = false;
      updateBookUI();
      showUploadScreen(false);
      uploadProgress.classList.add("visible", "error");
      progressLabel.textContent = "Start the app with: .\\.venv\\Scripts\\python.exe server.py";
      progressPct.textContent = "";
      progressFill.style.width = "100%";
    }
  }

  function wireDropzone(el) {
    el.addEventListener("dragover", (e) => {
      e.preventDefault();
      el.classList.add("dragover");
    });
    el.addEventListener("dragleave", () => {
      el.classList.remove("dragover");
    });
    el.addEventListener("drop", (e) => {
      e.preventDefault();
      el.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) uploadBook(file);
    });
  }

  try {
    const savedTheme = localStorage.getItem("askmybook_theme");
    applyTheme(savedTheme === "dark" ? "dark" : "light");
  } catch {
    applyTheme("light");
  }

  lightModeBtn.addEventListener("click", () => applyTheme("light"));
  darkModeBtn.addEventListener("click", () => applyTheme("dark"));

  strategyGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".strategy-pill");
    if (btn) setStrategy(btn.dataset.mode);
  });

  wireDropzone(mainDropzone);
  wireDropzone(shelfDropzone);

  bookFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) uploadBook(file);
  });

  headerBookBtn.addEventListener("click", () => {
    if (!state.ready) {
      bookFileInput.click();
    } else if (uploadHero.classList.contains("hidden")) {
      showUploadScreen(true);
    } else {
      showChatScreen();
    }
  });

  backToChatBtn.addEventListener("click", showChatScreen);

  document.getElementById("newChatBtn").addEventListener("click", () => {
    if (state.ready) {
      showChatScreen();
      resetConversation();
    } else {
      showUploadScreen(false);
    }
  });

  document.getElementById("bentoGrid").addEventListener("click", (e) => {
    const card = e.target.closest(".bento-card");
    if (card) sendQuestion(card.dataset.query);
  });

  togglePassagesBtn?.addEventListener("click", () => {
    passagesPanel.scrollIntoView({ behavior: "smooth" });
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendQuestion(queryInput.value);
  });

  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuestion(queryInput.value);
    }
  });

  queryInput.addEventListener("input", () => {
    queryInput.style.height = "auto";
    queryInput.style.height = `${Math.min(queryInput.scrollHeight, 120)}px`;
  });

  setStrategy("mmr");
  loadStatus();
})();
