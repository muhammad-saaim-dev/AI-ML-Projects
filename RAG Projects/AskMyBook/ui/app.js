(() => {
  const statusPill = document.getElementById("statusPill");
  const statusText = document.getElementById("statusText");
  const bookExtBadge = document.getElementById("bookExtBadge");
  const bookNameEl = document.getElementById("bookName");
  const bookSubEl = document.getElementById("bookSub");
  const statPagesEl = document.getElementById("statPages");
  const statPassagesEl = document.getElementById("statPassages");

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
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeLabel = document.getElementById("themeLabel");

  // Smart default retrieval strategy (MMR balanced) without exposing technical choices.
  const DEFAULT_RETRIEVER = "mmr";

  const state = {
    ready: false,
    book: null,
    vectors: 0,
    isBusy: false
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

  function formatAnswer(text) {
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    const blocks = [];
    let listType = null;
    let listItems = [];

    const flushList = () => {
      if (listItems.length && listType) {
        blocks.push(`<${listType}>${listItems.map((item) => `<li>${formatInline(item)}</li>`).join("")}</${listType}>`);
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
      if (headingMatch) {
        flushList();
        blocks.push(`<h3>${formatInline(headingMatch[1])}</h3>`);
        continue;
      }

      const bulletMatch = line.match(/^(?:[-*]|\u2022)\s+(.+)$/);
      if (bulletMatch) {
        if (listType !== "ul") {
          flushList();
          listType = "ul";
        }
        listItems.push(bulletMatch[1]);
        continue;
      }

      const numMatch = line.match(/^\d+[.)]\s+(.+)$/);
      if (numMatch) {
        if (listType !== "ol") {
          flushList();
          listType = "ol";
        }
        listItems.push(numMatch[1]);
        continue;
      }

      flushList();
      blocks.push(`<p>${formatInline(line)}</p>`);
    }

    flushList();
    return blocks.length ? blocks.join("") : "<p></p>";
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
      const ext = name.includes(".") ? name.split(".").pop().toUpperCase() : "BOOK";

      statusPill.classList.remove("waiting");
      statusText.textContent = pages ? `${name} · ${pages} pages` : `${name} · Ready`;

      bookExtBadge.textContent = ext.slice(0, 4);
      bookNameEl.textContent = name;
      bookSubEl.textContent = pages ? `${pages} pages · Ready to chat` : "Ready to chat";
      statPagesEl.textContent = pages ? pages.toLocaleString() : "—";
      statPassagesEl.textContent = (state.book?.vectors ?? state.vectors).toLocaleString();

      welcomeBookPill.textContent = name;
      welcomeHeading.textContent = `Ready to explore ${name}`;
    } else {
      statusPill.classList.add("waiting");
      statusText.textContent = "No book uploaded";
      bookExtBadge.textContent = "BOOK";
      bookNameEl.textContent = "No book yet";
      bookSubEl.textContent = "Upload a PDF or TXT file";
      statPagesEl.textContent = "0";
      statPassagesEl.textContent = "0";
    }
  }

  function resetConversation() {
    chatMessages.innerHTML = "";
    welcomeStage.classList.remove("hidden");
    messagesScroll.scrollTop = 0;
  }

  function addUserMessage(text) {
    welcomeStage.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg user";
    row.innerHTML = `<div class="msg-bubble"><p>${escapeHtml(text)}</p></div>`;
    chatMessages.appendChild(row);
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
  }

  function addAssistantMessage(html, rawText = "", options = {}) {
    welcomeStage.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg assistant";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.textContent = "AI";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    if (options.badge) {
      const head = document.createElement("div");
      head.className = "msg-head";

      const badge = document.createElement("div");
      badge.className = `answer-badge ${options.isGuardrail ? "guardrail" : ""}`;
      badge.textContent = options.badge;
      head.appendChild(badge);

      if (rawText) {
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(rawText);
            copyBtn.textContent = "Copied!";
            setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
          } catch {
            copyBtn.textContent = "Copied";
          }
        });
        head.appendChild(copyBtn);
      }

      bubble.appendChild(head);
    }

    const content = document.createElement("div");
    content.className = "msg-body";
    content.innerHTML = html;
    bubble.appendChild(content);

    if (options.chunks && options.chunks.length && !options.isGuardrail) {
      const wrap = document.createElement("div");
      wrap.className = "sources-wrap";

      const pages = [...new Set(options.chunks.map((c) => `Page ${c.page}`))];
      const bar = document.createElement("div");
      bar.className = "sources-bar";

      const chips = document.createElement("div");
      chips.className = "page-chips";
      chips.innerHTML = pages.map((p) => `<span class="page-chip">${escapeHtml(p)}</span>`).join("");

      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "sources-toggle";
      toggle.textContent = "Show book quotes ▾";

      const list = document.createElement("div");
      list.className = "sources-list";
      list.innerHTML = options.chunks
        .map(
          (c) => `
          <div class="source-item">
            <div class="source-page">Page ${escapeHtml(c.page)}</div>
            <div>${escapeHtml(String(c.text).slice(0, 280))}${String(c.text).length > 280 ? "..." : ""}</div>
          </div>`
        )
        .join("");

      toggle.addEventListener("click", () => {
        const isOpen = list.classList.toggle("open");
        toggle.textContent = isOpen ? "Hide book quotes ▴" : "Show book quotes ▾";
        messagesScroll.scrollTop = messagesScroll.scrollHeight;
      });

      bar.appendChild(chips);
      bar.appendChild(toggle);
      wrap.appendChild(bar);
      wrap.appendChild(list);
      bubble.appendChild(wrap);
    }

    row.appendChild(avatar);
    row.appendChild(bubble);
    chatMessages.appendChild(row);
    messagesScroll.scrollTop = messagesScroll.scrollHeight;
    return row;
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
        // Ignore transient polling hiccups during upload.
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
      }, 380);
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

    const pending = addAssistantMessage(
      `<div class="typing-dots"><span></span><span></span><span></span></div>`
    );

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000);

    try {
      const resp = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          query: trimmed,
          retriever: DEFAULT_RETRIEVER,
          model: "auto"
        })
      });
      const data = await resp.json();

      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Something went wrong.");
      }

      pending.remove();
      addAssistantMessage(formatAnswer(data.answer), data.answer, {
        badge: data.is_guardrail ? "Not found in this book" : "Answered from your book",
        isGuardrail: Boolean(data.is_guardrail),
        chunks: data.chunks || []
      });
    } catch (err) {
      pending.remove();
      const msg =
        err?.name === "AbortError"
          ? "Request took too long. Please try asking again."
          : err.message || "Something went wrong.";
      addAssistantMessage(`<p>${escapeHtml(msg)}</p>`, "", {
        badge: "Could not answer",
        isGuardrail: true
      });
    } finally {
      clearTimeout(timeoutId);
      state.isBusy = false;
    }
  }

  async function loadStatus() {
    try {
      const resp = await fetch("/api/status");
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

  wireDropzone(mainDropzone);
  wireDropzone(shelfDropzone);

  bookFileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) uploadBook(file);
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

  themeToggleBtn.addEventListener("click", () => {
    const isDark = document.body.classList.toggle("theme-dark");
    themeLabel.textContent = isDark ? "Light" : "Dark";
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

  loadStatus();
})();
