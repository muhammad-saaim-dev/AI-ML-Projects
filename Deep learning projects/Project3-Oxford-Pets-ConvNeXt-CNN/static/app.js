(() => {
  "use strict";

  const state = {
    info: null,
    activeTab: "single",
    currentSource: null, // { type: 'file', file } | { type: 'sample', filename, url }
    originalPreviewUrl: null,
    lastResult: null,
    viewMode: "gradcam", // 'gradcam' | 'input' | 'original'
    gradcamTargetIdx: null,
    history: [],
    batchResult: null,
    breedFilterSpecies: "All",
    breedSearch: "",
  };

  const els = {
    statusPill: document.getElementById("status-pill"),
    statusText: document.getElementById("status-text"),
    globalAlert: document.getElementById("global-alert"),
    globalAlertText: document.getElementById("global-alert-text"),
    globalAlertClose: document.getElementById("global-alert-close"),

    navTabs: document.querySelectorAll(".nav-tab"),
    tabPanels: document.querySelectorAll(".tab-panel"),

    dropzone: document.getElementById("dropzone"),
    dropzoneEmpty: document.getElementById("dropzone-empty"),
    fileInput: document.getElementById("file-input"),
    visualStage: document.getElementById("visual-stage"),
    stageFrame: document.getElementById("stage-frame"),
    stageBaseImg: document.getElementById("stage-base-img"),
    stageOverlayImg: document.getElementById("stage-overlay-img"),
    inferLoader: document.getElementById("infer-loader"),

    viewBtns: document.querySelectorAll(".stage-toolbar .seg-btn"),
    opacityControl: document.getElementById("opacity-control"),
    heatmapOpacity: document.getElementById("heatmap-opacity"),
    opacityValue: document.getElementById("opacity-value"),
    gradcamLegend: document.getElementById("gradcam-legend"),
    gradcamTargetLabel: document.getElementById("gradcam-target-label"),

    optGradcam: document.getElementById("opt-gradcam"),
    optTopk: document.getElementById("opt-topk"),
    btnRerun: document.getElementById("btn-rerun"),
    btnClear: document.getElementById("btn-clear"),
    btnReplace: document.getElementById("btn-replace"),
    samplesStrip: document.getElementById("samples-strip"),

    latencyBadge: document.getElementById("latency-badge"),
    resultEmpty: document.getElementById("result-empty"),
    resultBody: document.getElementById("result-body"),
    heroSpecies: document.getElementById("hero-species"),
    heroClassId: document.getElementById("hero-class-id"),
    heroTier: document.getElementById("hero-tier"),
    heroBreed: document.getElementById("hero-breed"),
    heroMeta: document.getElementById("hero-meta"),
    heroProb: document.getElementById("hero-prob"),
    catPercent: document.getElementById("cat-percent"),
    dogPercent: document.getElementById("dog-percent"),
    catBar: document.getElementById("cat-bar"),
    dogBar: document.getElementById("dog-bar"),
    diagMargin: document.getElementById("diag-margin"),
    diagEntropy: document.getElementById("diag-entropy"),
    diagSize: document.getElementById("diag-size"),
    diagDevice: document.getElementById("diag-device"),
    topkList: document.getElementById("topk-list"),

    historySection: document.getElementById("history-section"),
    historyStrip: document.getElementById("history-strip"),
    btnClearHistory: document.getElementById("btn-clear-history"),

    batchDropzone: document.getElementById("batch-dropzone"),
    batchInput: document.getElementById("batch-input"),
    btnBatchSamples: document.getElementById("btn-batch-samples"),
    btnBatchExport: document.getElementById("btn-batch-export"),
    batchLoading: document.getElementById("batch-loading"),
    batchSummary: document.getElementById("batch-summary"),
    batchTotal: document.getElementById("batch-total"),
    batchAvgConf: document.getElementById("batch-avg-conf"),
    batchSplit: document.getElementById("batch-split"),
    batchLatency: document.getElementById("batch-latency"),
    batchGrid: document.getElementById("batch-grid"),

    modelSpecs: document.getElementById("model-specs"),
    baselinesList: document.getElementById("baselines-list"),
    breedSearch: document.getElementById("breed-search"),
    speciesFilterBtns: document.querySelectorAll(".breed-controls .seg-btn"),
    breedsGrid: document.getElementById("breeds-grid"),
  };

  function showAlert(msg) {
    els.globalAlertText.textContent = msg;
    els.globalAlert.classList.remove("hidden");
  }

  function hideAlert() {
    els.globalAlert.classList.add("hidden");
  }

  function setActiveTab(tabName) {
    state.activeTab = tabName;
    els.navTabs.forEach((btn) => {
      const isMatch = btn.dataset.tab === tabName;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-selected", String(isMatch));
    });
    els.tabPanels.forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
  }

  function speciesClass(species) {
    return species === "Cat" ? "species-cat" : "species-dog";
  }

  function tierClass(tier) {
    if (tier === "High Confidence") return "tier-high";
    if (tier === "Moderate Confidence") return "tier-moderate";
    return "tier-low";
  }

  async function loadInfo() {
    try {
      const res = await fetch("/api/info");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.info = data;

      const rt = data.runtime;
      const paramsM = (rt.total_params / 1e6).toFixed(1);
      els.statusPill.className = "status-pill status-ready";
      els.statusText.textContent = `ConvNeXt-Base · ${paramsM}M params · ${rt.device} Ready`;

      renderSamples(data.samples || []);
      renderModelCard(data);
      renderBreedsDirectory();
    } catch (err) {
      els.statusPill.className = "status-pill status-error";
      els.statusText.textContent = "Model connection failed";
      showAlert(`Failed to connect to backend: ${err.message}`);
    }
  }

  function renderSamples(samples) {
    if (!samples.length) {
      els.samplesStrip.innerHTML = `<span class="muted small">No sample images found in samples/</span>`;
      els.btnBatchSamples.disabled = true;
      return;
    }

    els.btnBatchSamples.disabled = false;
    els.samplesStrip.innerHTML = "";
    samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      btn.innerHTML = `<img src="${s.url}" alt="${s.label}" /><span>${s.label}</span>`;
      btn.addEventListener("click", () => runSamplePrediction(s));
      els.samplesStrip.appendChild(btn);
    });
  }

  function renderStageVisuals() {
    if (!state.originalPreviewUrl && !state.lastResult) {
      els.dropzoneEmpty.classList.remove("hidden");
      els.visualStage.classList.add("hidden");
      els.dropzone.classList.remove("has-image");
      return;
    }

    els.dropzoneEmpty.classList.add("hidden");
    els.visualStage.classList.remove("hidden");
    els.dropzone.classList.add("has-image");

    const res = state.lastResult;
    const hasGradcam = Boolean(res && res.visuals && res.visuals.gradcam_overlay_url);
    const hasInput = Boolean(res && res.visuals && res.visuals.model_input_url);

    let effectiveView = state.viewMode;
    if (effectiveView === "gradcam" && !hasGradcam) {
      effectiveView = hasInput ? "input" : "original";
    }
    if (effectiveView === "input" && !hasInput) {
      effectiveView = "original";
    }

    els.viewBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === effectiveView);
    });

    if (effectiveView === "original") {
      els.stageFrame.classList.remove("square-fit");
      els.stageBaseImg.src = state.originalPreviewUrl || res.visuals.model_input_url;
      els.stageOverlayImg.classList.add("hidden");
      els.opacityControl.classList.add("hidden");
      els.gradcamLegend.classList.add("hidden");
    } else if (effectiveView === "input") {
      els.stageFrame.classList.add("square-fit");
      els.stageBaseImg.src = res.visuals.model_input_url;
      els.stageOverlayImg.classList.add("hidden");
      els.opacityControl.classList.add("hidden");
      els.gradcamLegend.classList.add("hidden");
    } else {
      els.stageFrame.classList.add("square-fit");
      els.stageBaseImg.src = res.visuals.model_input_url;
      els.stageOverlayImg.src = res.visuals.gradcam_overlay_url;
      els.stageOverlayImg.style.opacity = String(Number(els.heatmapOpacity.value) / 100);
      els.stageOverlayImg.classList.remove("hidden");
      els.opacityControl.classList.remove("hidden");
      els.gradcamLegend.classList.remove("hidden");

      const target = res.visuals.gradcam_target;
      if (target) {
        els.gradcamTargetLabel.textContent = `Attention Target: ${target.name} (#${target.class_id})`;
      }
    }
  }

  function renderPredictionResult(res) {
    state.lastResult = res;
    const top = res.top_prediction;
    const diag = res.diagnostics;
    const sp = res.species_breakdown;

    els.resultEmpty.classList.add("hidden");
    els.resultBody.classList.remove("hidden");
    els.latencyBadge.classList.remove("hidden");
    els.latencyBadge.textContent = `${diag.latency_ms} ms`;

    els.heroSpecies.textContent = top.species;
    els.heroSpecies.className = `species-pill ${speciesClass(top.species)}`;
    els.heroClassId.textContent = `Class #${top.class_id}`;
    els.heroTier.textContent = diag.confidence_tier;
    els.heroTier.className = `tier-pill ${tierClass(diag.confidence_tier)}`;
    els.heroBreed.textContent = top.name;
    els.heroMeta.textContent = `${res.filename || "Uploaded image"} · Input ${diag.original_size} → ${diag.model_input_size}`;
    els.heroProb.textContent = `${top.percent.toFixed(1)}%`;

    els.catPercent.textContent = `${sp.cat_percent.toFixed(1)}%`;
    els.dogPercent.textContent = `${sp.dog_percent.toFixed(1)}%`;
    els.catBar.style.width = `${Math.max(sp.cat_percent, 0)}%`;
    els.dogBar.style.width = `${Math.max(sp.dog_percent, 0)}%`;

    els.diagMargin.textContent = `+${diag.top2_margin_percent.toFixed(1)}%`;
    els.diagEntropy.textContent = diag.normalized_entropy.toFixed(3);
    els.diagSize.textContent = diag.original_size;
    els.diagDevice.textContent = diag.device;

    const activeCamId = res.visuals.gradcam_target ? res.visuals.gradcam_target.class_id : null;
    els.topkList.innerHTML = "";
    res.predictions.forEach((pred) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "topk-row" + (activeCamId === pred.class_id ? " active-cam" : "");
      row.innerHTML = `
        <div class="topk-fill" style="width: ${Math.min(100, pred.percent)}%"></div>
        <div class="topk-content">
          <div class="topk-left">
            <span class="topk-rank">#${pred.rank}</span>
            <span class="topk-name">${pred.name}</span>
            <span class="species-pill ${speciesClass(pred.species)}">${pred.species}</span>
          </div>
          <span class="topk-pct">${pred.percent.toFixed(2)}%</span>
        </div>
      `;
      row.addEventListener("click", () => {
        if (!els.optGradcam.checked) {
          els.optGradcam.checked = true;
        }
        state.viewMode = "gradcam";
        runCurrentSource(pred.class_id);
      });
      els.topkList.appendChild(row);
    });

    els.btnRerun.disabled = false;
    els.btnClear.disabled = false;
    renderStageVisuals();
  }

  function pushHistory(res, previewUrl) {
    const entry = {
      id: Date.now() + Math.random(),
      previewUrl: previewUrl || res.visuals.model_input_url,
      result: res,
      source: state.currentSource,
    };
    state.history = [entry, ...state.history.filter((h) => h.result !== res)].slice(0, 10);
    renderHistory();
  }

  function renderHistory() {
    if (!state.history.length) {
      els.historySection.classList.add("hidden");
      return;
    }
    els.historySection.classList.remove("hidden");
    els.historyStrip.innerHTML = "";

    state.history.forEach((entry) => {
      const top = entry.result.top_prediction;
      const card = document.createElement("button");
      card.type = "button";
      card.className = "history-card";
      card.innerHTML = `
        <img src="${entry.previewUrl}" alt="${top.name}" />
        <div class="history-card-title">${top.name}</div>
        <div class="history-card-sub">${top.percent.toFixed(1)}% · ${entry.result.diagnostics.latency_ms}ms</div>
      `;
      card.addEventListener("click", () => {
        state.currentSource = entry.source;
        state.originalPreviewUrl = entry.previewUrl;
        renderPredictionResult(entry.result);
      });
      els.historyStrip.appendChild(card);
    });
  }

  async function runFilePrediction(file, targetClassIdx = null) {
    hideAlert();
    if (!file.type.startsWith("image/")) {
      showAlert("Please select a valid image file (JPG, PNG, WEBP, BMP).");
      return;
    }

    state.currentSource = { type: "file", file };
    state.gradcamTargetIdx = targetClassIdx;
    if (targetClassIdx === null) {
      if (state.originalPreviewUrl && state.originalPreviewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(state.originalPreviewUrl);
      }
      state.originalPreviewUrl = URL.createObjectURL(file);
      state.lastResult = null;
      renderStageVisuals();
    }

    els.inferLoader.classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("top_k", els.optTopk.value);
      fd.append("gradcam", String(els.optGradcam.checked));
      if (targetClassIdx !== null) {
        fd.append("target_class_idx", String(targetClassIdx));
      }

      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      renderPredictionResult(data);
      if (targetClassIdx === null) {
        pushHistory(data, state.originalPreviewUrl);
      }
    } catch (err) {
      showAlert(`Prediction error: ${err.message}`);
    } finally {
      els.inferLoader.classList.add("hidden");
    }
  }

  async function runSamplePrediction(sample, targetClassIdx = null) {
    hideAlert();
    state.currentSource = { type: "sample", filename: sample.filename, url: sample.url };
    state.gradcamTargetIdx = targetClassIdx;
    if (targetClassIdx === null) {
      state.originalPreviewUrl = sample.url;
      state.lastResult = null;
      renderStageVisuals();
    }

    els.inferLoader.classList.remove("hidden");
    try {
      const res = await fetch("/api/predict-sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: sample.filename,
          top_k: Number(els.optTopk.value),
          gradcam: els.optGradcam.checked,
          target_class_idx: targetClassIdx,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      renderPredictionResult(data);
      if (targetClassIdx === null) {
        pushHistory(data, sample.url);
      }
    } catch (err) {
      showAlert(`Sample prediction error: ${err.message}`);
    } finally {
      els.inferLoader.classList.add("hidden");
    }
  }

  function runCurrentSource(targetClassIdx = null) {
    if (!state.currentSource) return;
    if (state.currentSource.type === "file") {
      runFilePrediction(state.currentSource.file, targetClassIdx);
    } else if (state.currentSource.type === "sample") {
      runSamplePrediction(state.currentSource, targetClassIdx);
    }
  }

  function clearSingleWorkspace() {
    state.currentSource = null;
    state.lastResult = null;
    state.gradcamTargetIdx = null;
    if (state.originalPreviewUrl && state.originalPreviewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(state.originalPreviewUrl);
    }
    state.originalPreviewUrl = null;
    els.fileInput.value = "";
    els.resultBody.classList.add("hidden");
    els.resultEmpty.classList.remove("hidden");
    els.latencyBadge.classList.add("hidden");
    els.btnRerun.disabled = true;
    els.btnClear.disabled = true;
    renderStageVisuals();
  }

  async function runBatchFiles(fileList) {
    hideAlert();
    const files = Array.from(fileList).filter((f) => f.type.startsWith("image/"));
    if (!files.length) {
      showAlert("No valid image files selected for batch evaluation.");
      return;
    }
    if (files.length > 16) {
      showAlert("Maximum 16 images allowed per batch.");
      return;
    }

    els.batchLoading.classList.remove("hidden");
    els.batchSummary.classList.add("hidden");
    els.batchGrid.innerHTML = "";
    els.btnBatchExport.disabled = true;

    try {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));

      const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      renderBatchResults(data);
    } catch (err) {
      showAlert(`Batch evaluation error: ${err.message}`);
    } finally {
      els.batchLoading.classList.add("hidden");
    }
  }

  async function runBatchOnAllSamples() {
    const samples = (state.info && state.info.samples) || [];
    if (!samples.length) return;
    try {
      const files = await Promise.all(
        samples.map(async (s) => {
          const resp = await fetch(s.url);
          const blob = await resp.blob();
          return new File([blob], s.filename, { type: blob.type || "image/png" });
        })
      );
      await runBatchFiles(files);
    } catch (err) {
      showAlert(`Could not load sample images for batch test: ${err.message}`);
    }
  }

  function renderBatchResults(data) {
    state.batchResult = data;
    const sum = data.summary;
    els.batchSummary.classList.remove("hidden");
    els.batchTotal.textContent = `${sum.succeeded} / ${sum.total}`;
    els.batchAvgConf.textContent = `${sum.avg_confidence_percent.toFixed(1)}%`;
    els.batchSplit.textContent = `${sum.cats_detected} / ${sum.dogs_detected}`;
    els.batchLatency.textContent = `${sum.total_latency_ms} ms`;
    els.btnBatchExport.disabled = !data.items.length;

    els.batchGrid.innerHTML = "";
    data.items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "batch-item";
      const body = document.createElement("div");
      body.className = "batch-item-body";

      const fileEl = document.createElement("div");
      fileEl.className = "batch-item-file";
      fileEl.title = item.filename;
      fileEl.textContent = item.filename;

      if (!item.ok) {
        const errEl = document.createElement("p");
        errEl.className = "muted small";
        errEl.textContent = item.error;
        body.append(fileEl, errEl);
      } else {
        const top = item.top_prediction;
        const runner = item.runner_up;
        const img = document.createElement("img");
        img.src = item.thumbnail_url;
        img.alt = top.name;
        card.appendChild(img);

        const speciesEl = document.createElement("span");
        speciesEl.className = `species-pill ${speciesClass(top.species)}`;
        speciesEl.textContent = top.species;

        const breedEl = document.createElement("div");
        breedEl.className = "batch-item-breed";
        breedEl.textContent = top.name;

        const metaEl = document.createElement("div");
        metaEl.className = "batch-item-meta";
        metaEl.innerHTML = `<span>${top.percent.toFixed(1)}%</span><span>${item.latency_ms} ms</span>`;

        const runnerEl = document.createElement("div");
        runnerEl.className = "muted small";
        runnerEl.style.marginTop = "6px";
        runnerEl.textContent = `2nd: ${runner ? `${runner.name} (${runner.percent.toFixed(1)}%)` : "--"}`;

        body.append(fileEl, speciesEl, breedEl, metaEl, runnerEl);
      }
      card.appendChild(body);
      els.batchGrid.appendChild(card);
    });
  }

  function exportBatchJson() {
    if (!state.batchResult) return;
    const clean = {
      summary: state.batchResult.summary,
      items: state.batchResult.items.map(({ thumbnail_url, ...rest }) => rest),
    };
    const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "convnext_pet_batch_results.json";
    a.click();
    URL.revokeObjectURL(url);
  }

  function renderModelCard(data) {
    const m = data.model;
    const rt = data.runtime;
    const tr = m.training_summary;

    const specs = [
      ["Architecture", m.architecture],
      ["Checkpoint File", `${m.checkpoint_file} (${rt.checkpoint_size_mb} MB)`],
      ["Total Parameters", rt.total_params.toLocaleString()],
      ["Dataset", tr.dataset],
      ["Input Spec", m.input_size],
      ["Optimizer & Loss", `${tr.optimizer} · ${tr.loss}`],
      ["Best Epoch Accuracy", `${tr.best_test_accuracy}% (Epoch ${tr.best_epoch})`],
      ["Saved Checkpoint Acc", `${tr.saved_test_accuracy}% (Epoch ${tr.saved_epoch})`],
    ];

    els.modelSpecs.innerHTML = specs
      .map(
        ([label, val]) => `
        <div class="kv-card">
          <span class="diag-label">${label}</span>
          <strong>${val}</strong>
        </div>`
      )
      .join("");

    els.baselinesList.innerHTML = tr.baselines
      .map(
        (b) => `
        <div class="baseline-row">
          <div class="baseline-top">
            <strong>${b.name}</strong>
            <span class="mono">${b.test_accuracy}% (${b.epochs} epochs)</span>
          </div>
          <div class="baseline-track">
            <div class="baseline-fill" style="width: ${b.test_accuracy}%"></div>
          </div>
        </div>`
      )
      .join("");
  }

  function renderBreedsDirectory() {
    if (!state.info) return;
    const q = state.breedSearch.trim().toLowerCase();
    const filtered = state.info.classes.filter((cls) => {
      if (state.breedFilterSpecies !== "All" && cls.species !== state.breedFilterSpecies) {
        return false;
      }
      if (!q) return true;
      return cls.name.toLowerCase().includes(q) || String(cls.id) === q || `#${cls.id}` === q;
    });

    els.breedsGrid.innerHTML = filtered
      .map(
        (cls) => `
        <div class="breed-card">
          <div class="breed-card-top">
            <span class="mono small muted">#${cls.id}</span>
            <span class="species-pill ${speciesClass(cls.species)}">${cls.species}</span>
          </div>
          <div class="breed-card-name">${cls.name}</div>
        </div>`
      )
      .join("");
  }

  // Event Wiring
  els.globalAlertClose.addEventListener("click", hideAlert);

  els.navTabs.forEach((btn) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
  });

  els.dropzone.addEventListener("click", (e) => {
    if (!state.currentSource || e.target.closest("#dropzone-empty")) {
      els.fileInput.click();
    }
  });
  els.btnReplace.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      runFilePrediction(e.target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("drag-over");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) runFilePrediction(file);
  });

  document.addEventListener("paste", (e) => {
    if (state.activeTab !== "single") return;
    const items = (e.clipboardData && e.clipboardData.items) || [];
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) runFilePrediction(file);
        break;
      }
    }
  });

  els.viewBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      renderStageVisuals();
    });
  });

  els.heatmapOpacity.addEventListener("input", () => {
    const val = els.heatmapOpacity.value;
    els.opacityValue.textContent = `${val}%`;
    els.stageOverlayImg.style.opacity = String(Number(val) / 100);
  });

  els.optGradcam.addEventListener("change", () => runCurrentSource(null));
  els.optTopk.addEventListener("change", () => runCurrentSource(state.gradcamTargetIdx));
  els.btnRerun.addEventListener("click", () => runCurrentSource(state.gradcamTargetIdx));
  els.btnClear.addEventListener("click", clearSingleWorkspace);
  els.btnClearHistory.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // Batch events
  els.batchDropzone.addEventListener("click", () => els.batchInput.click());
  els.batchInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length) runBatchFiles(e.target.files);
  });
  ["dragenter", "dragover"].forEach((evt) => {
    els.batchDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.batchDropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.batchDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.batchDropzone.classList.remove("drag-over");
    });
  });
  els.batchDropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      runBatchFiles(e.dataTransfer.files);
    }
  });
  els.btnBatchSamples.addEventListener("click", runBatchOnAllSamples);
  els.btnBatchExport.addEventListener("click", exportBatchJson);

  // Breeds filter events
  els.breedSearch.addEventListener("input", (e) => {
    state.breedSearch = e.target.value;
    renderBreedsDirectory();
  });
  els.speciesFilterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.breedFilterSpecies = btn.dataset.species;
      els.speciesFilterBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderBreedsDirectory();
    });
  });

  loadInfo();
})();
