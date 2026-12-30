/* ==========================================================================
   SabkeLiyeSaathi — vanilla JS for the 3 workspaces, local status polling,
   live HTML5 doodle canvas, and private JSON notebook editing.
   ========================================================================== */

(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    engine: "ollama",
    language: "en",
    workspace: "decode",
    profile: null,
    contexts: new Set(),
    editing: null,
    lastPhrase: "",
    lastContexts: [],
    lastChange: "",
  };

  /* --------------------------- helpers --------------------------- */

  async function api(path, options = {}) {
    const headers = {
      "Content-Type": "application/json",
      "X-Engine": state.engine,
      ...(options.headers || {}),
    };
    const response = await fetch(path, { ...options, headers });
    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      /* non-JSON error */
    }
    if (!response.ok) {
      throw new Error((data && data.error) || `Local request failed (${response.status})`);
    }
    return data;
  }

  let toastTimer = null;
  function toast(message) {
    const el = $("#toast");
    el.textContent = message;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
  }

  async function copyText(text, successMsg) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const helper = document.createElement("textarea");
        helper.value = text;
        helper.style.position = "fixed";
        helper.style.opacity = "0";
        document.body.appendChild(helper);
        helper.select();
        document.execCommand("copy");
        helper.remove();
      }
      toast(successMsg || "Copied to clipboard");
    } catch (_) {
      toast("Could not copy — select the text manually");
    }
  }

  function childDisplayName() {
    const child = (state.profile && state.profile.child) || {};
    return child.nickname || child.name || "Aarav";
  }

  function updateChildNames() {
    $$("[data-child-name]").forEach((el) => {
      if (!el.dataset.upper) {
        el.dataset.upper = el.textContent === el.textContent.toUpperCase() ? "1" : "0";
      }
      const name = childDisplayName();
      el.textContent = el.dataset.upper === "1" ? name.toUpperCase() : name;
    });
  }

  /* --------------------------- local status --------------------------- */

  function renderStatus(st) {
    const badge = $("#statusBadge");
    const label = $("#statusLabel");
    badge.classList.remove("is-ready", "is-off", "is-loading");
    badge.classList.add(st.ready ? "is-ready" : "is-off");
    label.textContent = (st.ready ? "● " : "○ ") + (st.label || "LOCAL CHECK FAILED");
    badge.title = (st.detail || "") + (st.ready ? "" : `\n\nSetup: ${st.command || ""}`);

    const modalOpen = !$("#setupModal").hidden;
    if (modalOpen) {
      $("#setupTitle").textContent = st.ready
        ? `${st.engine === "lmstudio" ? "LM Studio" : "Ollama"} is ready`
        : (st.engine === "lmstudio" ? "LM Studio not detected" : "Ollama not detected");
      $("#setupDetail").textContent = st.detail || "";
      $("#setupCommand").textContent = st.command || "";
      $("#recheckBtn").textContent = st.ready ? "Done" : "Check Now";
    }
  }

  async function checkStatus(showModalIfOff = false) {
    try {
      const st = await api(`/api/status?engine=${encodeURIComponent(state.engine)}`, { method: "GET" });
      state.status = st;
      renderStatus(st);
      if (showModalIfOff && !st.ready) openSetupModal(st);
    } catch (_) {
      const fallback = {
        ready: false,
        engine: state.engine,
        label: state.engine === "lmstudio" ? "LM STUDIO NOT DETECTED" : "OLLAMA NOT DETECTED",
        detail: "Could not reach the local status endpoint.",
        command: state.engine === "lmstudio"
          ? "Load a qwen2.5 model in LM Studio and start the local server"
          : "ollama pull qwen2.5:7b",
      };
      state.status = fallback;
      renderStatus(fallback);
      if (showModalIfOff) openSetupModal(fallback);
    }
  }

  function openSetupModal(st) {
    const info = st || state.status || {};
    $("#setupModal").hidden = false;
    renderStatus({ ...info, ready: !!info.ready });
  }
  function closeSetupModal() { $("#setupModal").hidden = true; }

  /* --------------------------- workspace tabs --------------------------- */

  function setWorkspace(name) {
    state.workspace = name;
    $$(".rail-tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.workspace === name));
    $$(".workspace").forEach((ws) => ws.classList.toggle("active", ws.id === `workspace-${name}`));
    if (name === "story") redrawCanvas();
  }

  /* --------------------------- profile notebook --------------------------- */

  async function loadProfile() {
    try {
      state.profile = await api("/api/profile", { method: "GET" });
      renderProfile();
      updateChildNames();
    } catch (err) {
      toast(`Could not load profile: ${err.message}`);
    }
  }

  function makeEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  function renderProfile() {
    const p = state.profile;
    if (!p) return;

    $("#profileName").value = p.child.name || "";
    $("#profileNickname").value = p.child.nickname || "";
    $("#profileAge").value = p.child.age || "";
    $("#profileNotes").value = p.child.notes || "";

    renderSectionList("dictionary", $("#dictionaryList"));
    renderSectionList("triggers", $("#triggersList"));
    renderSectionList("comforts", $("#comfortsList"));
    updateRawJson();
  }

  function renderSectionList(section, container) {
    const entries = (state.profile && state.profile[section]) || [];
    container.replaceChildren();

    if (!entries.length) {
      container.appendChild(makeEl("p", "hint-text", "Nothing here yet — add your first entry below."));
      return;
    }

    const fields = section === "dictionary" ? ["phrase", "meaning"]
      : section === "triggers" ? ["trigger", "strategy"]
      : ["item", "kind"];

    entries.forEach((entry) => {
      const row = makeEl("div", "notebook-row");
      const isEditing = state.editing && state.editing.section === section && state.editing.id === entry.id;

      if (isEditing) {
        const form = makeEl("form", "edit-form");
        fields.forEach((field) => {
          let input;
          if (section === "comforts" && field === "kind") {
            input = makeEl("select");
            ["Object", "Routine"].forEach((opt) => {
              const option = makeEl("option", "", opt);
              option.value = opt;
              input.appendChild(option);
            });
            input.value = entry.kind === "Routine" ? "Routine" : "Object";
          } else {
            input = makeEl("input");
            input.type = "text";
            input.value = entry[field] || "";
            input.placeholder = field;
            input.required = true;
          }
          input.name = field;
          form.appendChild(input);
        });
        const actions = makeEl("div", "edit-form-actions");
        const save = makeEl("button", "mini-btn mini-btn-mustard", "Save");
        save.type = "submit";
        const cancel = makeEl("button", "mini-btn", "Cancel");
        cancel.type = "button";
        cancel.addEventListener("click", () => { state.editing = null; renderProfile(); });
        actions.append(cancel, save);
        form.appendChild(actions);
        form.addEventListener("submit", async (e) => {
          e.preventDefault();
          const item = Object.fromEntries(new FormData(form).entries());
          try {
            const updated = await api("/api/profile", {
              method: "PUT",
              body: JSON.stringify({ section, id: entry.id, item }),
            });
            state.editing = null;
            afterProfileChange(updated, "Notebook entry updated");
          } catch (err) {
            toast(err.message);
          }
        });
        row.appendChild(form);
      } else {
        const main = makeEl("div", "notebook-row-main");
        const primary = makeEl("div", "notebook-primary");
        if (section === "comforts") {
          primary.appendChild(makeEl("span", `kind-badge ${(entry.kind || "").toLowerCase() === "routine" ? "routine" : ""}`, entry.kind || "Object"));
        }
        primary.appendChild(makeEl("span", "", section === "comforts" ? entry.item : entry[fields[0]]));
        main.appendChild(primary);
        main.appendChild(makeEl("p", "notebook-secondary", entry[fields[1]] || ""));
        row.appendChild(main);

        const actions = makeEl("div", "row-actions");
        const editBtn = makeEl("button", "mini-btn", "Edit");
        editBtn.type = "button";
        editBtn.addEventListener("click", () => { state.editing = { section, id: entry.id }; renderProfile(); });
        const delBtn = makeEl("button", "mini-btn mini-btn-danger", "Delete");
        delBtn.type = "button";
        delBtn.addEventListener("click", async () => {
          try {
            const updated = await api("/api/profile", {
              method: "DELETE",
              body: JSON.stringify({ section, id: entry.id }),
            });
            state.editing = null;
            afterProfileChange(updated, "Removed from local notebook");
          } catch (err) {
            toast(err.message);
          }
        });
        actions.append(editBtn, delBtn);
        row.appendChild(actions);
      }
      container.appendChild(row);
    });
  }

  function afterProfileChange(updated, message) {
    state.profile = updated;
    renderProfile();
    updateChildNames();
    toast(message + " → data/child_profile.json");
  }

  function updateRawJson() {
    $("#rawJsonPre").textContent = state.profile ? JSON.stringify(state.profile, null, 2) : "";
  }

  function wireProfileForms() {
    $("#saveChildBtn").addEventListener("click", async () => {
      try {
        const updated = await api("/api/profile", {
          method: "PUT",
          body: JSON.stringify({
            child: {
              name: $("#profileName").value,
              nickname: $("#profileNickname").value,
              age: $("#profileAge").value,
              notes: $("#profileNotes").value,
            },
          }),
        });
        afterProfileChange(updated, "Child details saved");
      } catch (err) {
        toast(err.message);
      }
    });

    const addForms = [
      ["dictionaryAddForm", "dictionary", ["phrase", "meaning"]],
      ["triggersAddForm", "triggers", ["trigger", "strategy"]],
      ["comfortAddForm", "comforts", ["item", "kind"]],
    ];
    addForms.forEach(([formId, section, fields]) => {
      const form = $("#" + formId);
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const raw = Object.fromEntries(new FormData(form).entries());
        const item = {};
        fields.forEach((f) => { item[f] = (raw[f] || "").trim(); });
        try {
          const updated = await api("/api/profile", {
            method: "POST",
            body: JSON.stringify({ section, item }),
          });
          form.reset();
          afterProfileChange(updated, "Added to local notebook");
        } catch (err) {
          toast(err.message);
        }
      });
    });

    $("#toggleRawJsonBtn").addEventListener("click", () => {
      const wrap = $("#rawJsonWrap");
      wrap.hidden = !wrap.hidden;
      if (!wrap.hidden) {
        updateRawJson();
        $("#toggleRawJsonBtn").textContent = "Hide Raw Local JSON";
      } else {
        $("#toggleRawJsonBtn").textContent = "View Raw Local JSON";
      }
    });
    $("#copyJsonBtn").addEventListener("click", () => copyText($("#rawJsonPre").textContent, "Local JSON copied"));
  }

  /* --------------------------- workspace 1: decode --------------------------- */

  function syncContextChips() {
    $$("#contextChips .chip").forEach((chip) => {
      chip.classList.toggle("active", state.contexts.has(chip.dataset.context));
    });
  }

  async function decodePhrase(customPhrase, customContexts) {
    const phrase = (customPhrase !== undefined ? customPhrase : $("#phraseInput").value).trim();
    if (!phrase) {
      toast("Type a phrase or tap a sticky note first");
      $("#phraseInput").focus();
      return;
    }
    const contexts = customContexts !== undefined ? customContexts : Array.from(state.contexts);
    state.lastPhrase = phrase;
    state.lastContexts = contexts.slice();

    const btn = $("#decodeBtn");
    btn.disabled = true;
    btn.querySelector("span").textContent = "Qwen is thinking on your device…";
    try {
      const data = await api("/api/decode", {
        method: "POST",
        body: JSON.stringify({ phrase, context: contexts, language: state.language, engine: state.engine }),
      });
      renderDecode(data);
    } catch (err) {
      toast(`Decode failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.querySelector("span").textContent = "Decode with Local AI";
    }
  }

  function renderDecode(data) {
    $("#decodeEmpty").hidden = true;
    $("#decodeResults").hidden = false;

    $("#resMeaning").textContent = data.meaning || "No meaning returned.";

    const matchTag = $("#resProfileMatch");
    if (data.profile_match) {
      matchTag.textContent = `✎ From ${childDisplayName()}'s personal dictionary: “${data.profile_match}”`;
      matchTag.hidden = false;
    } else {
      matchTag.hidden = true;
    }

    const stamp = $("#resConfidenceStamp");
    stamp.textContent = (data.confidence || "UNSURE").toUpperCase();
    stamp.className = "confidence-stamp " + (data.confidence || "UNSURE").toLowerCase();
    $("#resReason").textContent = data.reason || "";
    $("#resCalmResponse").textContent = data.calm_response || "";

    const triggersBox = $("#resTriggers");
    triggersBox.replaceChildren();
    const matches = data.matched_triggers || [];
    if (matches.length) {
      matches.forEach((m) => {
        const item = makeEl("div", "trigger-item");
        item.appendChild(makeEl("div", "trigger-name", m.trigger));
        item.appendChild(makeEl("p", "trigger-strategy", "Calm strategy: " + (m.strategy || "Stay quiet and offer a comfort item.")));
        triggersBox.appendChild(item);
      });
    } else {
      const none = makeEl("div", "trigger-none", "✓ No matching sensory trigger in this notebook — also check body language and the room.");
      triggersBox.appendChild(none);
    }

    const fallback = $("#fallbackNote");
    if (data.offline_fallback) {
      fallback.textContent = "○ Local Qwen model not detected — showing an on-device notebook reply. Click the status stamp in the header for the one-line setup command.";
      fallback.hidden = false;
    } else {
      fallback.hidden = true;
    }
  }

  function wireDecodeWorkspace() {
    $$("#contextChips .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const value = chip.dataset.context;
        if (state.contexts.has(value)) state.contexts.delete(value);
        else state.contexts.add(value);
        syncContextChips();
      });
    });

    $$("#demoStickies .sticky").forEach((sticky) => {
      sticky.addEventListener("click", () => {
        const phrase = sticky.dataset.phrase;
        const contexts = sticky.dataset.context ? [sticky.dataset.context] : [];
        $("#phraseInput").value = phrase;
        state.contexts = new Set(contexts);
        syncContextChips();
        decodePhrase(phrase, contexts);
      });
    });

    $("#decodeBtn").addEventListener("click", () => decodePhrase());
    $("#phraseInput").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") decodePhrase();
    });
    $("#copyScriptBtn").addEventListener("click", () => {
      copyText($("#resCalmResponse").textContent, "Calm response script copied");
    });
  }

  /* --------------------------- workspace 2: story --------------------------- */

  async function makeStory(quickChange) {
    const change = (quickChange !== undefined ? quickChange : $("#changeInput").value).trim();
    if (!change) {
      toast("Describe what is changing first");
      $("#changeInput").focus();
      return;
    }
    $("#changeInput").value = change;
    state.lastChange = change;

    const btn = $("#storyBtn");
    btn.disabled = true;
    btn.querySelector("span").textContent = "Building the story card…";
    try {
      const data = await api("/api/story", {
        method: "POST",
        body: JSON.stringify({ change, language: state.language, engine: state.engine }),
      });
      renderStory(data);
    } catch (err) {
      toast(`Story failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.querySelector("span").textContent = "Make 4-Step Story Card";
    }
  }

  function renderStory(data) {
    $("#storyEmpty").hidden = true;
    $("#storyBoard").hidden = false;
    $("#printCardBtn").hidden = false;
    $("#storyTitleText").textContent = data.title || "A Little Story About a Change";

    const stepsBox = $("#storySteps");
    stepsBox.replaceChildren();
    (data.steps || []).forEach((step, idx) => {
      const card = makeEl("article", "card story-step");
      const head = makeEl("div", "story-step-head");
      head.appendChild(makeEl("span", "step-number", String(idx + 1)));
      head.appendChild(makeEl("h4", "", step.label || `Step ${idx + 1}`));
      card.appendChild(head);
      card.appendChild(makeEl("p", "", step.text || ""));
      if (step.visual_cue) {
        card.appendChild(makeEl("span", "visual-cue", "✎ " + step.visual_cue));
      }
      stepsBox.appendChild(card);
    });

    $("#storyCalmTip").textContent = "Caregiver tip: " + (data.calm_tip || "");
    const fallback = $("#storyFallbackNote");
    if (data.offline_fallback) {
      fallback.textContent = "○ Local Qwen model not detected — this story was assembled from the on-device comfort notebook. Click the status stamp for setup.";
      fallback.hidden = false;
    } else {
      fallback.hidden = true;
    }
    $("#storyBoard").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function wireStoryWorkspace() {
    $$(".quickfill").forEach((btn) => {
      btn.addEventListener("click", () => makeStory(btn.dataset.change));
    });
    $("#storyBtn").addEventListener("click", () => makeStory());
    $("#printCardBtn").addEventListener("click", () => window.print());
  }

  /* --------------------------- live HTML5 doodle canvas --------------------------- */

  const sketchpad = $("#sketchpad");
  const canvas = $("#doodleCanvas");
  const ctx = canvas.getContext("2d");
  const strokes = [];
  let currentStroke = null;
  let brushColor = "#2B2B28";
  let brushSize = 5;
  let activeTool = "brush";

  function drawPaper() {
    ctx.fillStyle = "#FFFDF8";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Faint dot grid, drawn into the canvas so exported PNGs keep the paper feel.
    ctx.fillStyle = "rgba(43, 43, 40, 0.12)";
    for (let x = 16; x < canvas.width; x += 22) {
      for (let y = 16; y < canvas.height; y += 22) {
        ctx.beginPath();
        ctx.arc(x, y, 1, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.strokeStyle = "rgba(226, 143, 107, 0.35)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(42, 0);
    ctx.lineTo(42, canvas.height);
    ctx.stroke();
  }

  function drawStroke(stroke) {
    const pts = stroke.points;
    if (!pts.length) return;
    ctx.strokeStyle = stroke.tool === "eraser" ? "#FFFDF8" : stroke.color;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = stroke.size;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (pts.length === 1) {
      ctx.beginPath();
      ctx.arc(pts[0][0], pts[0][1], stroke.size / 2, 0, Math.PI * 2);
      ctx.fill();
      return;
    }
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length - 1; i++) {
      const midX = (pts[i][0] + pts[i + 1][0]) / 2;
      const midY = (pts[i][1] + pts[i + 1][1]) / 2;
      ctx.quadraticCurveTo(pts[i][0], pts[i][1], midX, midY);
    }
    const last = pts[pts.length - 1];
    ctx.lineTo(last[0], last[1]);
    ctx.stroke();
  }

  function redrawCanvas() {
    drawPaper();
    strokes.forEach(drawStroke);
    if (currentStroke) drawStroke(currentStroke);
  }

  function pointerPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return [
      ((event.clientX - rect.left) / rect.width) * canvas.width,
      ((event.clientY - rect.top) / rect.height) * canvas.height,
    ];
  }

  canvas.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    currentStroke = { tool: activeTool, color: brushColor, size: brushSize, points: [pointerPoint(e)] };
    redrawCanvas();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!currentStroke) return;
    currentStroke.points.push(pointerPoint(e));
    redrawCanvas();
  });
  function finishStroke() {
    if (!currentStroke) return;
    strokes.push(currentStroke);
    currentStroke = null;
  }
  canvas.addEventListener("pointerup", finishStroke);
  canvas.addEventListener("pointercancel", finishStroke);
  canvas.addEventListener("lostpointercapture", finishStroke);

  function wireSketchpad() {
    $$("#sketchpad .swatch").forEach((swatch) => {
      swatch.addEventListener("click", () => {
        $$("#sketchpad .swatch").forEach((s) => s.classList.remove("active"));
        swatch.classList.add("active");
        if (swatch.dataset.tool === "eraser") {
          activeTool = "eraser";
        } else {
          activeTool = "brush";
          brushColor = swatch.dataset.color || "#2B2B28";
        }
      });
    });

    const sizeInput = $("#brushSize");
    sizeInput.addEventListener("input", () => {
      brushSize = Number(sizeInput.value);
      $("#brushSizeValue").textContent = String(brushSize);
    });

    $("#clearCanvasBtn").addEventListener("click", () => {
      strokes.length = 0;
      currentStroke = null;
      redrawCanvas();
      toast("Doodle pad cleared");
    });

    $("#downloadDoodleBtn").addEventListener("click", () => {
      const link = document.createElement("a");
      link.download = "SabkeLiyeSaathi-visual-cue.png";
      link.href = canvas.toDataURL("image/png");
      link.click();
      toast("Doodle saved as PNG");
    });

    redrawCanvas();
  }

  /* --------------------------- quick doodle drawer --------------------------- */

  const drawer = $("#sketchDrawer");
  const backdrop = $("#drawerBackdrop");
  const inlineSlot = $("#sketch-inline-slot");
  const drawerSlot = $("#sketch-drawer-slot");
  let backdropTimer = null;

  function openDrawer() {
    clearTimeout(backdropTimer);
    drawerSlot.appendChild(sketchpad);
    backdrop.hidden = false;
    drawer.classList.add("open");
    drawer.setAttribute("aria-hidden", "false");
    redrawCanvas();
  }
  function closeDrawer() {
    drawer.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
    backdropTimer = setTimeout(() => { backdrop.hidden = true; }, 260);
    inlineSlot.appendChild(sketchpad);
    redrawCanvas();
  }

  /* --------------------------- header controls --------------------------- */

  async function refreshActiveOutput() {
    if (state.workspace === "decode" && state.lastPhrase) {
      await decodePhrase(state.lastPhrase, state.lastContexts);
    } else if (state.workspace === "story" && state.lastChange) {
      await makeStory(state.lastChange);
    }
  }

  function wireHeader() {
    $$(".rail-tab").forEach((tab) => {
      tab.addEventListener("click", () => setWorkspace(tab.dataset.workspace));
    });

    $$("[data-lang]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("[data-lang]").forEach((b) => b.classList.toggle("active", b === btn));
        state.language = btn.dataset.lang;
        toast(state.language === "ta" ? "Language: Tamil (தமிழ்)" : "Language: English");
        refreshActiveOutput();
      });
    });

    $$("[data-engine]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("[data-engine]").forEach((b) => b.classList.toggle("active", b === btn));
        state.engine = btn.dataset.engine;
        checkStatus(false);
        refreshActiveOutput();
      });
    });

    $("#darkModeBtn").addEventListener("click", () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = isDark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("sls-theme", next);
      $("meta[name='theme-color']").setAttribute("content", next === "dark" ? "#1E201D" : "#FAF6F0");
      $("#darkModeBtn").title = next === "dark" ? "Light paper mode" : "Dark sketchbook mode";
      toast(next === "dark" ? "Dark slate sketchbook mode" : "Warm paper canvas mode");
    });

    $("#statusBadge").addEventListener("click", () => openSetupModal());
    $("#closeModalBtn").addEventListener("click", closeSetupModal);
    $("#setupModal").addEventListener("click", (e) => {
      if (e.target === $("#setupModal")) closeSetupModal();
    });
    $("#copyCommandBtn").addEventListener("click", () => {
      copyText($("#setupCommand").textContent, "Terminal command copied");
    });
    $("#recheckBtn").addEventListener("click", async () => {
      if (state.status && state.status.ready) {
        closeSetupModal();
        toast("Local Qwen is ready");
      } else {
        $("#recheckBtn").textContent = "Checking…";
        await checkStatus(false);
        if (state.status && state.status.ready) {
          closeSetupModal();
          toast("Local Qwen is ready");
        } else {
          $("#recheckBtn").textContent = "Check Now";
          toast("Still not detected — check the command above");
        }
      }
    });

    $("#sketchDrawerBtn").addEventListener("click", openDrawer);
    $("#closeDrawerBtn").addEventListener("click", closeDrawer);
    backdrop.addEventListener("click", closeDrawer);

    window.addEventListener("beforeprint", () => {
      if (drawer.classList.contains("open")) closeDrawer();
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeSetupModal();
        if (drawer.classList.contains("open")) closeDrawer();
      }
    });
  }

  /* --------------------------- boot --------------------------- */

  function init() {
    const savedTheme = localStorage.getItem("sls-theme");
    if (savedTheme === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
      $("meta[name='theme-color']").setAttribute("content", "#1E201D");
      $("#darkModeBtn").title = "Light paper mode";
    }
    wireHeader();
    wireDecodeWorkspace();
    wireStoryWorkspace();
    wireProfileForms();
    wireSketchpad();
    loadProfile();
    checkStatus(false);
    setInterval(() => checkStatus(false), 5000);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
