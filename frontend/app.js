/* ═══════════════════════════════════════════════════════════════════
   Spatia+ — Frontend Application Logic
   ═══════════════════════════════════════════════════════════════════ */

(() => {
  "use strict";

  // ── State ──────────────────────────────────────────────────────
  const state = {
    apiUrl: "http://localhost:8000",
    currentStep: 1,
    baseFile: null,       // File object
    refFile: null,        // File object (optional)
    prompt: "",
    plan: null,           // JSON plan from agent
    relitImage: null,     // base64 data-uri of the relit image
    relitBlob: null,      // Blob of the relit image for sending to next step
    workingImage: null,   // the image going into the edit step (relit or original)
    workingBlob: null,    // Blob of workingImage
    maskClickX: null,
    maskClickY: null,
    hasMask: false,
    resultBase64: null,
  };

  // ── DOM refs ───────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const dom = {
    apiInput: $("#api-url-input"),
    healthBtn: $("#health-btn"),
    healthDot: $(".health-dot"),
    // Step 1
    baseDrop: $("#base-drop"),
    baseFile: $("#base-file"),
    basePlaceholder: $("#base-placeholder"),
    basePreview: $("#base-preview"),
    refDrop: $("#ref-drop"),
    refFileInput: $("#ref-file"),
    refPlaceholder: $("#ref-placeholder"),
    refPreview: $("#ref-preview"),
    refClear: $("#ref-clear"),
    promptInput: $("#prompt-input"),
    captionBtn: $("#caption-btn"),
    planBtn: $("#plan-btn"),
    // Step 2
    planDisplay: $("#plan-display"),
    backTo1: $("#back-to-1"),
    executePlanBtn: $("#execute-plan-btn"),
    // Step 3
    relightPreview: $("#relight-preview"),
    relightLoading: $("#relight-loading"),
    lightMode: $("#light-mode"),
    skipRelight: $("#skip-relight"),
    confirmRelight: $("#confirm-relight"),
    tryRelightBtn: $("#try-relight-btn"),
    autoSkipRelight: $("#auto-skip-relight"),
    // Step 4
    maskCanvas: $("#mask-canvas"),
    maskStatus: $("#mask-status"),
    clearMaskBtn: $("#clear-mask-btn"),
    guidanceScale: $("#guidance-scale"),
    editSteps: $("#edit-steps"),
    ipScale: $("#ip-scale"),
    depthThreshold: $("#depth-threshold"),
    depthBlend: $("#depth-blend"),
    maskBlur: $("#mask-blur"),
    backToRelight: $("#back-to-relight"),
    runEditBtn: $("#run-edit-btn"),
    // Step 5
    resultOriginal: $("#result-original"),
    resultEdited: $("#result-edited"),
    downloadBtn: $("#download-btn"),
    restartBtn: $("#restart-btn"),
    nextStepBtn: $("#next-step-btn"),
    // Toast
    toast: $("#toast"),
  };

  // ── Helpers ────────────────────────────────────────────────────

  function showToast(msg, type = "info", duration = 3500) {
    dom.toast.textContent = msg;
    dom.toast.className = `toast ${type}`;
    dom.toast.hidden = false;
    requestAnimationFrame(() => dom.toast.classList.add("show"));
    clearTimeout(dom.toast._tid);
    dom.toast._tid = setTimeout(() => {
      dom.toast.classList.remove("show");
      setTimeout(() => (dom.toast.hidden = true), 300);
    }, duration);
  }

  function setLoading(btn, loading) {
    const text = btn.querySelector(".btn-text");
    const spin = btn.querySelector(".spinner");
    if (text) text.hidden = loading;
    if (spin) spin.hidden = !loading;
    btn.disabled = loading;
  }

  function goToStep(n) {
    // Update panels
    $$(".panel").forEach((p) => p.classList.remove("visible"));
    $(`#step-${n}`).classList.add("visible");

    // Update stepper
    $$("#stepper .step").forEach((s) => {
      const sn = +s.dataset.step;
      s.classList.remove("active", "done");
      if (sn < n) s.classList.add("done");
      if (sn === n) s.classList.add("active");
    });

    state.currentStep = n;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function apiCall(endpoint, formData, opts = {}) {
    const url = `${state.apiUrl}${endpoint}`;
    const res = await fetch(url, { method: "POST", body: formData, ...opts });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return res.json();
  }

  function updatePlanBtn() {
    const hasBase = !!state.baseFile;
    const hasPromptOrRef = state.prompt.trim().length > 0 || !!state.refFile;
    dom.planBtn.disabled = !(hasBase && hasPromptOrRef);
  }

  /** Convert a data-URI base64 string to a Blob */
  function dataUriToBlob(dataUri) {
    const [header, b64] = dataUri.split(",");
    const mime = header.match(/:(.*?);/)[1];
    const bin = atob(b64);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    return new Blob([arr], { type: mime });
  }

  // ── Relight debounce ───────────────────────────────────────────
  let _relightTimer = null;
  function debouncedRelight() {
    clearTimeout(_relightTimer);
    _relightTimer = setTimeout(callRelight, 400);
  }

  // ── Init slider value displays ─────────────────────────────────
  function initSliders() {
    $$("input[type=range]").forEach((slider) => {
      const valSpan = slider.parentElement.querySelector(".slider-val");
      if (!valSpan) return;

      const update = () => {
        const v = parseFloat(slider.value);
        valSpan.textContent = Number.isInteger(v) ? v : v.toFixed(2);
      };
      slider.addEventListener("input", update);
      update();
    });
  }

  // ═════════════════════════════════════════════════════════════════
  //  EVENT WIRING
  // ═════════════════════════════════════════════════════════════════

  function init() {
    console.log("[Spatia+ Frontend] Initialising application...");
    initSliders();

    // ── API URL ────────────────────────────────────────────────
    dom.apiInput.value = state.apiUrl;
    dom.apiInput.addEventListener("change", () => {
      state.apiUrl = dom.apiInput.value.replace(/\/+$/, "");
      console.log("[Spatia+] API URL changed to", state.apiUrl);
    });
    dom.healthBtn.addEventListener("click", () => {
      console.log("[Spatia+] Health button clicked!");
      checkHealth();
    });

    // ── File uploads ───────────────────────────────────────────
    setupDropZone(dom.baseDrop, dom.baseFile, handleBaseFile);
    setupDropZone(dom.refDrop, dom.refFileInput, handleRefFile);
    dom.refClear.addEventListener("click", (e) => {
      e.stopPropagation();
      state.refFile = null;
      dom.refPreview.classList.remove("shown");
      dom.refPlaceholder.hidden = false;
      dom.refClear.hidden = true;
      updatePlanBtn();
    });

    // ── Clipboard paste (Ctrl+V / Cmd+V) ──────────────────────
    document.addEventListener("paste", handlePaste);

    // ── Full-page drag & drop overlay ─────────────────────────
    setupPageDrop();

    // ── Prompt ─────────────────────────────────────────────────
    dom.promptInput.addEventListener("input", () => {
      state.prompt = dom.promptInput.value;
      updatePlanBtn();
    });
    dom.captionBtn.addEventListener("click", autoCaption);

    // ── Step 1 → 2 ────────────────────────────────────────────
    dom.planBtn.addEventListener("click", generatePlan);

    // ── Step 2 ─────────────────────────────────────────────────
    dom.backTo1.addEventListener("click", () => goToStep(1));
    dom.executePlanBtn.addEventListener("click", executePlan);

    // ── Step 3: Relight mode ───────────────────────────────────
    dom.lightMode.addEventListener("change", () => {
      switchRelightSliders(dom.lightMode.value);
    });
    // Try button triggers the relight (no auto-trigger on slider drag)
    dom.tryRelightBtn.addEventListener("click", callRelight);
    dom.skipRelight.addEventListener("click", skipRelight);
    dom.confirmRelight.addEventListener("click", confirmRelight);

    // ── Step 4: Mask canvas click ──────────────────────────────
    dom.maskCanvas.addEventListener("click", handleCanvasClick);
    dom.clearMaskBtn.addEventListener("click", clearMask);
    dom.backToRelight.addEventListener("click", () => goToStep(3));
    dom.runEditBtn.addEventListener("click", runStyleTransfer);

    // Wire edit sliders (including mask tuning)
    [dom.guidanceScale, dom.editSteps, dom.ipScale, dom.depthThreshold, dom.depthBlend, dom.maskBlur].forEach((s) => {
      s.addEventListener("input", () => {
        const valSpan = s.parentElement.querySelector(".slider-val");
        if (valSpan) {
          const v = parseFloat(s.value);
          valSpan.textContent = Number.isInteger(v) ? v : v.toFixed(2);
        }
      });
    });

    // ── Step 5 ─────────────────────────────────────────────────
    dom.downloadBtn.addEventListener("click", downloadResult);
    dom.restartBtn.addEventListener("click", restart);
    dom.nextStepBtn.addEventListener("click", () => {
      state.workingBlob = dataUriToBlob(state.resultBase64);
      loadMaskCanvas(state.workingBlob);
      dom.runEditBtn.querySelector(".btn-text").textContent = `Run Step ${state._currentEditStepIndex + 1}/${state._editSteps.length}`;
      goToStep(4);
    });
  }

  // ═════════════════════════════════════════════════════════════════
  //  FILE HANDLING
  // ═════════════════════════════════════════════════════════════════

  function setupDropZone(zone, input, handler) {
    zone.addEventListener("click", () => input.click());
    input.addEventListener("change", () => {
      if (input.files[0]) handler(input.files[0]);
    });
    zone.addEventListener("dragover", (e) => {
      e.preventDefault(); zone.classList.add("dragover");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault(); zone.classList.remove("dragover");
      if (e.dataTransfer.files[0]) handler(e.dataTransfer.files[0]);
    });
  }

  /** Route an image file to the right slot: base if empty, else reference */
  function routeImageFile(file) {
    if (!file || !file.type.startsWith("image/")) return false;
    if (!state.baseFile) {
      handleBaseFile(file);
      showToast("Pasted as base image", "success");
      if (state.currentStep !== 1) goToStep(1);
    } else {
      handleRefFile(file);
      showToast("Pasted as reference image", "success");
      if (state.currentStep !== 1) goToStep(1);
    }
    return true;
  }

  /** Handle Ctrl+V / Cmd+V paste from clipboard */
  function handlePaste(e) {
    // Don't intercept paste when typing in text fields
    const tag = e.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA") return;

    const items = e.clipboardData?.items;
    if (!items) return;

    for (const item of items) {
      if (item.type.startsWith("image/")) {
        e.preventDefault();
        const file = item.getAsFile();
        if (file) routeImageFile(file);
        return;
      }
    }
  }

  /** Full-page drag-and-drop: drop images anywhere on the page */
  function setupPageDrop() {
    // Create overlay element
    const overlay = document.createElement("div");
    overlay.id = "drop-overlay";
    overlay.innerHTML = `
      <div class="drop-overlay-content">
        <div class="drop-overlay-icon">📸</div>
        <p>Drop image here</p>
        <span class="drop-overlay-hint">Base image (or reference if base exists)</span>
      </div>
    `;
    document.body.appendChild(overlay);

    let dragCounter = 0;

    document.addEventListener("dragenter", (e) => {
      // Only show overlay for files (not text or other drags)
      if (!e.dataTransfer?.types?.includes("Files")) return;
      e.preventDefault();
      dragCounter++;
      overlay.classList.add("visible");
    });

    document.addEventListener("dragleave", (e) => {
      dragCounter--;
      if (dragCounter <= 0) {
        dragCounter = 0;
        overlay.classList.remove("visible");
      }
    });

    document.addEventListener("dragover", (e) => {
      if (!e.dataTransfer?.types?.includes("Files")) return;
      e.preventDefault();
    });

    overlay.addEventListener("drop", (e) => {
      e.preventDefault();
      dragCounter = 0;
      overlay.classList.remove("visible");
      const file = e.dataTransfer?.files?.[0];
      if (file) routeImageFile(file);
    });

    // Also dismiss on drop elsewhere
    document.addEventListener("drop", (e) => {
      e.preventDefault();
      dragCounter = 0;
      overlay.classList.remove("visible");
    });
  }

  function handleBaseFile(file) {
    state.baseFile = file;
    const url = URL.createObjectURL(file);
    dom.basePreview.src = url;
    dom.basePreview.classList.add("shown");
    dom.basePlaceholder.hidden = true;
    updatePlanBtn();
  }

  function handleRefFile(file) {
    state.refFile = file;
    const url = URL.createObjectURL(file);
    dom.refPreview.src = url;
    dom.refPreview.classList.add("shown");
    dom.refPlaceholder.hidden = true;
    dom.refClear.hidden = false;
    updatePlanBtn();
  }

  // ═════════════════════════════════════════════════════════════════
  //  API CALLS
  // ═════════════════════════════════════════════════════════════════

  async function checkHealth() {
    try {
      state.apiUrl = dom.apiInput.value.replace(/\/+$/, "");
      const res = await fetch(`${state.apiUrl}/health`);
      const data = await res.json();
      dom.healthDot.classList.add("ok");
      dom.healthDot.classList.remove("err");
      showToast(data.message || "Connected!", "success");
    } catch (e) {
      dom.healthDot.classList.add("err");
      dom.healthDot.classList.remove("ok");
      showToast(`Connection failed: ${e.message}`, "error");
    }
  }

  async function autoCaption() {
    if (!state.refFile) {
      showToast("Upload a reference image first", "error");
      return;
    }
    dom.captionBtn.disabled = true;
    dom.captionBtn.textContent = "…";
    try {
      const fd = new FormData();
      fd.append("image", state.refFile);
      const data = await apiCall("/api/caption", fd);
      dom.promptInput.value = data.caption;
      state.prompt = data.caption;
      updatePlanBtn();
      showToast("Caption generated!", "success");
    } catch (e) {
      showToast(`Caption error: ${e.message}`, "error");
    } finally {
      dom.captionBtn.disabled = false;
      dom.captionBtn.textContent = "✨ Caption";
    }
  }

  // ── Step 1 → 2: Generate Plan ─────────────────────────────────

  async function generatePlan() {
    setLoading(dom.planBtn, true);
    try {
      const fd = new FormData();
      fd.append("prompt", state.prompt || "Apply the reference style");
      if (state.baseFile) {
        fd.append("image", state.baseFile);
      }
      const data = await apiCall("/api/generate_plan", fd);
      state.plan = data.plan;
      renderPlan(data.plan, data.summary);
      goToStep(2);
    } catch (e) {
      showToast(`Plan error: ${e.message}`, "error");
    } finally {
      setLoading(dom.planBtn, false);
    }
  }

  function renderPlan(plan, summary) {
    let html = "";
    plan.forEach((step, i) => {
      const toolName = step.tool || "unknown";
      const prompt = (step.params && step.params.prompt) ? step.params.prompt : "";
      const sg = step.spatial_grounding || {};
      const mode = sg.mode || "none";

      // Build badges
      let badges = "";
      if (mode === "depth_zone" && sg.depth_zone) {
        badges = `<span class="plan-badge zone">🎯 ${sg.depth_zone}</span>`;
      } else if (mode === "vlm_keywords") {
        const target = sg.target || "auto";
        badges = `<span class="plan-badge vlm">🧠 VLM → ${target}</span>`;
      } else if (mode === "click") {
        badges = `<span class="plan-badge click">👆 Click-to-mask</span>`;
      } else {
        badges = `<span class="plan-badge global">🌐 Global</span>`;
      }

      html += `
        <div class="plan-step">
          <div class="plan-step-num">${i + 1}</div>
          <div class="plan-step-info">
            <h4>${toolName.replace(/_/g, " ")}</h4>
            ${prompt ? `<p class="plan-prompt">"${prompt}"</p>` : ""}
            <div class="plan-badges">${badges}</div>
          </div>
        </div>`;
    });
    if (summary) {
      html += `<p style="margin-top:1rem;color:var(--text-dim);font-size:0.85rem">${summary}</p>`;
    }
    dom.planDisplay.innerHTML = html;
  }

  // ── Step 2 → 3 or 4: Execute Plan ─────────────────────────────

  async function executePlan() {
    // Determine what tools are in the plan
    const hasRelight = state.plan && state.plan.some(
      (s) => s.tool && s.tool.toLowerCase().includes("relight")
    );
    const hasEdit = state.plan && state.plan.some(
      (s) => s.tool && (s.tool.toLowerCase().includes("diffusion") || s.tool.toLowerCase().includes("style"))
    );

    state._hasEditStep = hasEdit; // Save for the flow logic
    state._editSteps = hasEdit ? state.plan.filter(s => s.tool && (s.tool.toLowerCase().includes("diffusion") || s.tool.toLowerCase().includes("style"))) : [];
    state._currentEditStepIndex = 0;

    const shouldAutoSkip = dom.autoSkipRelight?.checked ?? true;

    if (hasRelight || !shouldAutoSkip) {
      // Load the base image into the relight preview and go to step 3
      const url = URL.createObjectURL(state.baseFile);
      dom.relightPreview.src = url;
      state.workingBlob = state.baseFile;
      dom.confirmRelight.disabled = true; // No result yet
      goToStep(3);
      showToast("Adjust sliders and click ✦ Try Relight to preview", "info");
    } else if (hasEdit) {
      // Skip directly to mask/edit step
      state.workingBlob = state.baseFile;
      loadMaskCanvas(state.baseFile);
      goToStep(4);
    } else {
      // Nothing to do? Just go to result.
      dom.resultOriginal.src = URL.createObjectURL(state.baseFile);
      dom.resultEdited.src = dom.resultOriginal.src;
      goToStep(5);
    }
  }

  // ── Step 3: Relight ───────────────────────────────────────────

  function switchRelightSliders(mode) {
    const map = {
      "Tunnel Lighting": "sliders-tunnel",
      "Area Spotlighting": "sliders-area",
      "Cone Spotlight (3D)": "sliders-cone",
      "Zone Lighting": "sliders-zone",
    };
    Object.values(map).forEach((id) => ($(`#${id}`).hidden = true));
    const target = map[mode];
    if (target) $(`#${target}`).hidden = false;
  }

  async function callRelight() {
    if (!state.baseFile) return;
    dom.relightLoading.hidden = false;
    setLoading(dom.tryRelightBtn, true);

    try {
      const fd = new FormData();
      fd.append("image", state.baseFile);
      fd.append("mode", dom.lightMode.value);

      // Gather all visible slider values
      const visibleGroup = $(`#step-3 .slider-group:not([hidden])`);
      if (visibleGroup) {
        visibleGroup.querySelectorAll("input[type=range]").forEach((slider) => {
          fd.append(slider.dataset.param, slider.value);
        });
      }

      const data = await apiCall("/api/relight", fd);
      state.relitImage = data.image_base64;
      dom.relightPreview.src = data.image_base64;

      // Store blob for next step
      state.relitBlob = dataUriToBlob(data.image_base64);

      // Enable the confirm button now that we have a result
      dom.confirmRelight.disabled = false;
      showToast("Relight preview ready! Click 'Use This Lighting' to proceed, or adjust and try again.", "success");
    } catch (e) {
      showToast(`Relight error: ${e.message}`, "error");
    } finally {
      dom.relightLoading.hidden = true;
      setLoading(dom.tryRelightBtn, false);
    }
  }

  function skipRelight() {
    state.workingBlob = state.baseFile;

    if (state._hasEditStep === false) {
      // Skipped relight AND no edit step? Just show original image
      dom.resultOriginal.src = URL.createObjectURL(state.baseFile);
      dom.resultEdited.src = dom.resultOriginal.src;
      goToStep(5);
    } else {
      loadMaskCanvas(state.baseFile);
      goToStep(4);
    }
  }

  function confirmRelight() {
    state.workingBlob = state.relitBlob ? state.relitBlob : state.baseFile;

    if (state._hasEditStep === false) {
      // No edit step planned, so relighting IS the final step!
      dom.resultOriginal.src = URL.createObjectURL(state.baseFile);
      dom.resultEdited.src = state.relitImage;
      state.resultBase64 = state.relitImage; // Allows downloading this
      goToStep(5);
      showToast("Relighting complete!", "success");
    } else {
      loadMaskCanvas(state.workingBlob);
      goToStep(4);
    }
  }

  // ── Step 4: Mask canvas ───────────────────────────────────────

  function loadMaskCanvas(blobOrFile) {
    const url = URL.createObjectURL(blobOrFile);
    const img = new Image();
    img.onload = () => {
      const canvas = dom.maskCanvas;
      // Scale canvas to fit container while keeping aspect ratio
      const maxW = canvas.parentElement.clientWidth - 10;
      const scale = Math.min(1, maxW / img.width);
      canvas.width = img.width * scale;
      canvas.height = img.height * scale;
      canvas._imgW = img.width;
      canvas._imgH = img.height;
      canvas._scale = scale;

      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      canvas._baseImg = img;
      URL.revokeObjectURL(url);
    };
    img.src = url;
  }

  async function handleCanvasClick(e) {
    const canvas = dom.maskCanvas;
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;

    // Map to original image coordinates
    const scale = canvas._scale || 1;
    state.maskClickX = Math.round(cx / scale);
    state.maskClickY = Math.round(cy / scale);

    showToast(`Generating mask at (${state.maskClickX}, ${state.maskClickY})…`, "info");

    try {
      const fd = new FormData();
      fd.append("image", state.workingBlob);
      fd.append("click_x", state.maskClickX);
      fd.append("click_y", state.maskClickY);
      fd.append("depth_threshold", dom.depthThreshold.value);
      fd.append("depth_blend", dom.depthBlend.value);
      fd.append("mask_blur", dom.maskBlur.value);

      const data = await apiCall("/api/preview_click_mask", fd);

      // Draw mask overlay
      const maskImg = new Image();
      maskImg.onload = () => {
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(canvas._baseImg, 0, 0, canvas.width, canvas.height);
        ctx.globalAlpha = 0.5;
        ctx.drawImage(maskImg, 0, 0, canvas.width, canvas.height);
        ctx.globalAlpha = 1.0;
      };
      maskImg.src = data.mask_preview_base64;

      state.hasMask = true;
      dom.maskStatus.textContent = `Mask at (${state.maskClickX}, ${state.maskClickY})`;
      dom.maskStatus.classList.add("has-mask");
      dom.clearMaskBtn.hidden = false;
    } catch (e) {
      showToast(`Mask error: ${e.message}`, "error");
    }
  }

  function clearMask() {
    state.hasMask = false;
    state.maskClickX = null;
    state.maskClickY = null;
    dom.maskStatus.textContent = "No mask selected";
    dom.maskStatus.classList.remove("has-mask");
    dom.clearMaskBtn.hidden = true;

    // Redraw base image
    const canvas = dom.maskCanvas;
    const ctx = canvas.getContext("2d");
    if (canvas._baseImg) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(canvas._baseImg, 0, 0, canvas.width, canvas.height);
    }
  }

  // ── Step 4 → 5: Run Style Transfer ────────────────────────────

  async function runStyleTransfer() {
    setLoading(dom.runEditBtn, true);
    try {
      const editSteps = state._editSteps && state._editSteps.length > 0
        ? state._editSteps
        : [{ tool: "text_diffusion", params: { prompt: state.prompt || "" }, spatial_grounding: { mode: "none" } }];

      const stepIdx = state._currentEditStepIndex || 0;
      const step = editSteps[stepIdx];
      const stepPrompt = (step.params && step.params.prompt) ? step.params.prompt : (state.prompt || "");
      const sg = step.spatial_grounding || {};

      console.log(`[CosXL Debug] Executing step ${stepIdx + 1}/${editSteps.length}.`);
      console.log(`[CosXL Debug] Exact Prompt going into cosxl-edit: "${stepPrompt}"`);
      showToast(`CosXL Prompt: ${stepPrompt}`, "info", 6000);

      const fd = new FormData();
      fd.append("image", state.workingBlob);
      fd.append("prompt", stepPrompt);
      fd.append("guidance_scale", dom.guidanceScale.value);
      fd.append("steps", dom.editSteps.value);
      fd.append("ip_adapter_scale", dom.ipScale.value);
      fd.append("mask_blur", dom.maskBlur.value);
      fd.append("depth_threshold", dom.depthThreshold.value);
      fd.append("depth_blend", dom.depthBlend.value);

      if (state.refFile) {
        fd.append("style_image", state.refFile);
      }

      // Manual mask ALWAYS takes priority — user explicitly clicked to override
      if (state.hasMask && state.maskClickX != null && stepIdx === 0) {
        fd.append("grounding_mode", "Manual (Click to Select)");
        fd.append("click_x", state.maskClickX);
        fd.append("click_y", state.maskClickY);
        console.log(`[Grounding] Using MANUAL mask at (${state.maskClickX}, ${state.maskClickY}) — overrides plan grounding`);
      } else if (sg.mode === "depth_zone" && sg.depth_zone) {
        fd.append("grounding_mode", "Auto (VLM + Keywords)");
        // Override prompt with zone info for the VLM
        fd.append("grounding_prompt", `Edit the ${sg.depth_zone}`);
      } else if (sg.mode === "vlm_keywords") {
        fd.append("grounding_mode", "Auto (VLM + Keywords)");
      } else {
        fd.append("grounding_mode", "None");
      }

      const data = await apiCall("/api/style_transfer", fd);
      const lastBase64 = data.image_base64;

      state.resultBase64 = lastBase64;
      dom.resultOriginal.src = URL.createObjectURL(state.workingBlob);
      dom.resultEdited.src = lastBase64;
      goToStep(5);

      state._currentEditStepIndex = stepIdx + 1;

      if (state._currentEditStepIndex < editSteps.length) {
        dom.restartBtn.hidden = true;
        dom.nextStepBtn.hidden = false;
        showToast(`Step ${state._currentEditStepIndex} complete. Click Next Step!`, "success");
      } else {
        dom.restartBtn.hidden = false;
        if (dom.nextStepBtn) dom.nextStepBtn.hidden = true;
        dom.runEditBtn.querySelector(".btn-text").textContent = "Run Style Transfer";
        showToast(
          editSteps.length > 1
            ? `All ${editSteps.length} edit steps complete!`
            : "Edit complete!",
          "success"
        );
      }
    } catch (e) {
      showToast(`Edit error: ${e.message}`, "error");
    } finally {
      setLoading(dom.runEditBtn, false);
    }
  }

  // ── Step 5 ─────────────────────────────────────────────────────

  function downloadResult() {
    if (!state.resultBase64) return;
    const a = document.createElement("a");
    a.href = state.resultBase64;
    a.download = `spatia_result_${Date.now()}.png`;
    a.click();
  }

  function restart() {
    // Reset state
    state.baseFile = null;
    state.refFile = null;
    state.prompt = "";
    state.plan = null;
    state.relitImage = null;
    state.relitBlob = null;
    state.workingImage = null;
    state.workingBlob = null;
    state.maskClickX = null;
    state.maskClickY = null;
    state.hasMask = false;
    state.resultBase64 = null;
    state._editSteps = null;
    state._currentEditStepIndex = 0;

    if (dom.nextStepBtn) dom.nextStepBtn.hidden = true;
    dom.restartBtn.hidden = false;
    dom.runEditBtn.querySelector(".btn-text").textContent = "Run Style Transfer";

    // Reset UI
    dom.basePreview.classList.remove("shown");
    dom.basePlaceholder.hidden = false;
    dom.refPreview.classList.remove("shown");
    dom.refPlaceholder.hidden = false;
    dom.refClear.hidden = true;
    dom.promptInput.value = "";
    dom.planDisplay.innerHTML = "";
    dom.maskStatus.textContent = "No mask selected";
    dom.maskStatus.classList.remove("has-mask");
    dom.clearMaskBtn.hidden = true;

    updatePlanBtn();
    goToStep(1);
  }

  // ── Boot ───────────────────────────────────────────────────────
  init();
})();
