/* ==========================================================================
   SabkeLiyeSaathi — application controller.

   Small, explicit modules:
     Settings    on-device preferences (localStorage + /api/settings)
     Onboarding  first-launch language + care-mode flow
     Profiles    multi-child switcher / management
     Notebook    editable local JSON profile
     Status      local Qwen health stamp & setup modal
     Decode      workspace 01
     Story       workspace 02
     Sketch      live HTML5 canvas + quick drawer
     Outputs     re-localises any visible AI output after a language change
   ========================================================================== */

(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const I18n = window.SLSI18n;
  const t = (key, vars) => I18n.t(key, vars);
  const SETTINGS_KEY = "sls-settings-v2";

  const state = {
    settings: {
      language: "en", care_mode: "single", active_profile_id: "aarav",
      engine: "ollama", theme: "light", onboarded: false, text_scale: "normal",
    },
    language: "en",
    engine: "ollama",
    workspace: "decode",
    profile: null,
    profiles: [],
    activeProfileId: "aarav",
    contexts: new Set(),
    editing: null,
    status: null,
    probe: null,
    lastPhrase: "",
    lastDecode: null,
    lastContexts: [],
    lastChange: "",
    busy: { decode: false, story: false },
  };

  /* --------------------------- helpers --------------------------- */

  async function api(path, options = {}) {
    const headers = {
      "Content-Type": "application/json",
      "X-Engine": state.engine,
      "X-Language": state.language,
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
      const error = new Error((data && data.error) || `Local request failed (${response.status})`);
      error.data = data;
      throw error;
    }
    return data;
  }

  function makeEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  let toastTimer = null;
  function toast(message) {
    const el = $("#toast");
    el.textContent = message;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
  }

  async function copyText(text, successKey) {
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
      toast(t(successKey || "ws1.copied"));
    } catch (_) {
      toast(t("ws1.copied"));
    }
  }

  function childDisplayName() {
    const child = (state.profile && state.profile.child) || {};
    return child.nickname || child.name || "Aarav";
  }

  function currentPath() {
    return (state.profile && state.profile.meta && state.profile.meta.file) || "data/child_profile.json";
  }

  /* --------------------------- Settings --------------------------- */

  const PREFERENCE_KEYS = ["language", "care_mode", "active_profile_id", "engine", "theme", "onboarded", "text_scale"];

  const Settings = {
    readLocal() {
      try {
        const raw = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
        return raw && typeof raw === "object" ? raw : {};
      } catch (_) {
        return {};
      }
    },

    pick(data) {
      const out = {};
      PREFERENCE_KEYS.forEach((key) => {
        if (data && data[key] !== undefined) out[key] = data[key];
      });
      return out;
    },

    async load() {
      let remote = {};
      try {
        remote = await api("/api/settings", { method: "GET" });
      } catch (_) {
        /* offline-first: local preference still applies */
      }
      const local = this.readLocal();
      // localStorage is the durable first-launch record; the server copy keeps
      // prompts and profile selection in sync even if browser storage is cleared.
      const merged = { ...remote, ...(local.onboarded ? this.pick(local) : {}) };
      state.settings = { ...state.settings, ...this.pick(merged) };
      state.language = I18n.normalize(state.settings.language);
      state.engine = state.settings.engine === "lmstudio" ? "lmstudio" : "ollama";
      if (state.settings.care_mode !== "multi") state.settings.care_mode = "single";
      this.writeLocal();
      try {
        await api("/api/settings", {
          method: "PUT",
          body: JSON.stringify(this.pick(state.settings)),
        });
      } catch (_) {
        /* keep the local copy */
      }
    },

    writeLocal() {
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.pick(state.settings)));
      } catch (_) {
        /* private mode: the server-side file still persists */
      }
    },

    async save(patch) {
      const clean = this.pick(patch);
      if (clean.language) clean.language = I18n.normalize(clean.language);
      state.settings = { ...state.settings, ...clean };
      this.writeLocal();
      try {
        const fresh = await api("/api/settings", {
          method: "PUT",
          body: JSON.stringify(clean),
        });
        state.settings = { ...state.settings, ...this.pick(fresh) };
      } catch (_) {
        /* local preference is already saved */
      }
      return state.settings;
    },
  };

  /* --------------------------- UI / dynamic labels --------------------------- */

  const UI = {
    buildLanguageSelects() {
      ["#languageSelect", "#settingsLanguage"].forEach((selector) => {
        const select = $(selector);
        select.replaceChildren();
        I18n.languages.forEach((lang) => {
          const option = makeEl("option", "", `${lang.native} · ${lang.english}`);
          option.value = lang.code;
          select.appendChild(option);
        });
        select.value = state.language;
      });
    },

    applyDynamic() {
      const name = childDisplayName();
      $$("[data-dyn]").forEach((el) => {
        const key = el.dataset.dyn;
        if (key === "status.label") {
          Status.render(state.status);
          return;
        }
        if (key === "care.badge") {
          el.textContent = state.settings.care_mode === "multi"
            ? t("care.multi", { count: state.profiles.length || 1 })
            : t("care.single");
          return;
        }
        const vars = {};
        if (["ws1.subtitle", "ws1.question", "ws2.empty_body"].includes(key)) vars.name = name;
        if (key === "ws2.board_tag") vars.name = name.toUpperCase();
        if (key === "ws3.subtitle") vars.path = currentPath();
        el.textContent = t(key, vars);
      });
      Why.render(state.lastDecode);
      Safety.render(state.lastDecode);
    },

    applyTextScale(scale) {
      const next = ["normal", "large", "larger"].includes(scale) ? scale : "normal";
      document.documentElement.setAttribute("data-scale", next);
      if ($("#settingsTextScale")) $("#settingsTextScale").value = next;
    },

    applyTheme(theme) {
      const next = theme === "dark" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      $("meta[name='theme-color']").setAttribute("content", next === "dark" ? "#1E201D" : "#FAF6F0");
      $("#darkModeBtn").title = t(next === "dark" ? "header.light" : "header.dark");
      $("#darkModeBtn").setAttribute("aria-label", t(next === "dark" ? "header.light" : "header.dark"));
    },

    renderButtons() {
      $("#decodeBtn span").textContent = t(state.busy.decode ? "ws1.decoding" : "ws1.decode");
      $("#storyBtn span").textContent = t(state.busy.story ? "ws2.making" : "ws2.make_story");
      $("#toggleRawJsonBtn").textContent = t($("#rawJsonWrap").hidden ? "ws3.view_json" : "ws3.hide_json");
      $$("[data-engine]").forEach((btn) => btn.classList.toggle("active", btn.dataset.engine === state.engine));
      ["#languageSelect", "#settingsLanguage"].forEach((selector) => {
        if ($(selector)) $(selector).value = state.language;
      });
      if ($("#settingsCareMode")) $("#settingsCareMode").value = state.settings.care_mode;
      if ($("#settingsTextScale")) $("#settingsTextScale").value = state.settings.text_scale || "normal";
      Status.renderModal();
    },

    setWorkspace(name) {
      state.workspace = name;
      $$(".rail-tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.workspace === name));
      $$(".workspace").forEach((ws) => ws.classList.toggle("active", ws.id === `workspace-${name}`));
      if (name === "story") Sketch.redraw();
    },
  };

  /* --------------------------- Status --------------------------- */

  const Status = {
    render(st) {
      const info = st || state.status;
      const badge = $("#statusBadge");
      const label = $("#statusLabel");
      badge.classList.remove("is-ready", "is-off", "is-loading");
      if (!info) {
        badge.classList.add("is-loading");
        label.textContent = t("status.checking");
        return;
      }
      badge.classList.add(info.ready ? "is-ready" : "is-off");
      const key = info.status_key || (info.ready ? "ready" : (info.engine === "lmstudio" ? "lm_off" : "ollama_off"));
      // Some translations already contain the ● / ○ stamp mark; never double it.
      const translated = t("status." + key).replace(/^[○●•]\s*/, "");
      label.textContent = (info.ready ? "● " : "○ ") + translated;
      badge.title = (info.detail || "") + (info.ready ? "" : `\n\nSetup: ${info.command || ""}`);
    },

    renderModal() {
      if ($("#setupModal").hidden) return;
      const info = state.status || {};
      const lm = info.engine === "lmstudio";
      $("#setupTitle").textContent = t(info.ready ? "modal.title_ready" : (lm ? "modal.title_lm_off" : "modal.title_off"));
      $("#setupDetail").textContent = info.detail || "";
      $("#setupCommand").textContent = lm ? t("modal.setup_cmd_lm") : (info.command || t("modal.setup_cmd_ollama"));
      $("#recheckBtn").textContent = t(info.ready ? "modal.done" : "modal.check");
    },

    async check(showModalIfOff = false, probe = false) {
      try {
        const path = `/api/status?engine=${encodeURIComponent(state.engine)}${probe ? "&probe=1" : ""}`;
        const st = await api(path, { method: "GET" });
        state.status = st;
        if (st.probe) {
          state.probe = st.probe;
          // A green /v1/models stamp only means the server is reachable. Keep
          // the stamp honest by exposing the real generation-check result.
          if (!st.probe.ok) st.detail = `${st.detail || ""}\n\n${st.probe.detail}`;
        }
        this.render(st);
        this.renderModal();
        if (showModalIfOff && !st.ready) this.open();
      } catch (_) {
        const fallback = {
          ready: false,
          engine: state.engine,
          status_key: state.engine === "lmstudio" ? "lm_off" : "ollama_off",
          detail: "Could not reach the local status endpoint.",
          command: state.engine === "lmstudio" ? t("modal.setup_cmd_lm") : t("modal.setup_cmd_ollama"),
        };
        state.status = fallback;
        this.render(fallback);
        if (showModalIfOff) this.open();
      }
    },

    open() {
      $("#setupModal").hidden = false;
      this.renderModal();
    },
    close() { $("#setupModal").hidden = true; },
  };

  /* --------------------------- Notebook (workspace 03) --------------------------- */

  const Notebook = {
    async load() {
      try {
        state.profile = await api("/api/profile", { method: "GET" });
        this.render();
        UI.applyDynamic();
      } catch (err) {
        toast(`${t("toast.profile_failed")}: ${err.message}`);
      }
    },

    render() {
      const p = state.profile;
      if (!p) return;
      $("#profileName").value = p.child.name || "";
      $("#profileNickname").value = p.child.nickname || "";
      $("#profileAge").value = p.child.age || "";
      $("#profileNotes").value = p.child.notes || "";
      this.renderSectionList("dictionary", $("#dictionaryList"));
      this.renderSectionList("triggers", $("#triggersList"));
      this.renderSectionList("comforts", $("#comfortsList"));
      $("#rawJsonPath").textContent = currentPath();
      this.updateRawJson();
    },

    renderSectionList(section, container) {
      const entries = (state.profile && state.profile[section]) || [];
      container.replaceChildren();

      if (!entries.length) {
        container.appendChild(makeEl("p", "hint-text", t("ws3.empty_list")));
        return;
      }
      const fields = section === "dictionary" ? ["phrase", "meaning", "calm_response"]
        : section === "triggers" ? ["trigger", "strategy"]
        : ["item", "kind"];
      const placeholders = {
        phrase: t("ws3.phrase_placeholder"), meaning: t("ws3.meaning_placeholder"),
        calm_response: t("ws3.response_placeholder"), trigger: t("ws3.trigger_placeholder"),
        strategy: t("ws3.strategy_placeholder"), item: t("ws3.comfort_placeholder"),
      };

      entries.forEach((entry) => {
        const row = makeEl("div", "notebook-row");
        const isEditing = state.editing && state.editing.section === section && state.editing.id === entry.id;

        if (isEditing) {
          const form = makeEl("form", "edit-form");
          fields.forEach((field) => {
            let input;
            if (section === "comforts" && field === "kind") {
              input = makeEl("select");
              [["Object", t("ws3.kind_object")], ["Routine", t("ws3.kind_routine")]].forEach(([value, label]) => {
                const option = makeEl("option", "", label);
                option.value = value;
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
          const save = makeEl("button", "mini-btn mini-btn-mustard", t("common.save"));
          save.type = "submit";
          const cancel = makeEl("button", "mini-btn", t("common.cancel"));
          cancel.type = "button";
          cancel.addEventListener("click", () => { state.editing = null; Notebook.render(); });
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
              Notebook.afterChange(updated, "ws3.updated");
            } catch (err) {
              toast(err.message);
            }
          });
          row.appendChild(form);
        } else {
          const main = makeEl("div", "notebook-row-main");
          const primary = makeEl("div", "notebook-primary");
          if (section === "comforts") {
            const isRoutine = (entry.kind || "").toLowerCase() === "routine";
            primary.appendChild(makeEl("span", `kind-badge ${isRoutine ? "routine" : ""}`,
              t(isRoutine ? "ws3.kind_routine" : "ws3.kind_object")));
          }
          primary.appendChild(makeEl("span", "", section === "comforts" ? entry.item : entry[fields[0]]));
          main.appendChild(primary);
          main.appendChild(makeEl("p", "notebook-secondary", entry[fields[1]] || ""));
          row.appendChild(main);

          const actions = makeEl("div", "row-actions");
          const editBtn = makeEl("button", "mini-btn", t("common.edit"));
          editBtn.type = "button";
          editBtn.addEventListener("click", () => { state.editing = { section, id: entry.id }; Notebook.render(); });
          const delBtn = makeEl("button", "mini-btn mini-btn-danger", t("common.delete"));
          delBtn.type = "button";
          delBtn.addEventListener("click", async () => {
            try {
              const updated = await api("/api/profile", {
                method: "DELETE",
                body: JSON.stringify({ section, id: entry.id }),
              });
              state.editing = null;
              Notebook.afterChange(updated, "ws3.removed");
            } catch (err) {
              toast(err.message);
            }
          });
          actions.append(editBtn, delBtn);
          row.appendChild(actions);
        }
        container.appendChild(row);
      });
      if (section === "dictionary") this.applyDictionaryFilter();
    },

    applyDictionaryFilter() {
      const input = $("#dictionarySearch");
      const query = input ? input.value.trim().toLowerCase() : "";
      $$("#dictionaryList .notebook-row").forEach((row) => {
        row.hidden = !!query && !row.textContent.toLowerCase().includes(query);
      });
    },

    afterChange(updated, messageKey) {
      state.profile = updated;
      this.render();
      UI.applyDynamic();
      Profiles.refresh();
      MemoryPanel.refresh();
      toast(t(messageKey) + t("ws3.filed", { path: currentPath() }));
    },

    updateRawJson() {
      $("#rawJsonPre").textContent = state.profile ? JSON.stringify(state.profile, null, 2) : "";
    },

    wire() {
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
          Notebook.afterChange(updated, "ws3.saved_child");
        } catch (err) {
          toast(err.message);
        }
      });

      [
        ["dictionaryAddForm", "dictionary", ["phrase", "meaning", "calm_response"]],
        ["triggersAddForm", "triggers", ["trigger", "strategy"]],
        ["comfortAddForm", "comforts", ["item", "kind"]],
      ].forEach(([formId, section, fields]) => {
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
            Notebook.afterChange(updated, "ws3.added");
          } catch (err) {
            toast(err.message);
          }
        });
      });

      $("#toggleRawJsonBtn").addEventListener("click", () => {
        const wrap = $("#rawJsonWrap");
        wrap.hidden = !wrap.hidden;
        if (!wrap.hidden) Notebook.updateRawJson();
        UI.renderButtons();
      });
      $("#copyJsonBtn").addEventListener("click", () => copyText($("#rawJsonPre").textContent, "ws1.copied"));
      $("#dictionarySearch").addEventListener("input", () => Notebook.applyDictionaryFilter());
    },
  };

  /* --------------------------- Confidence meter & verified feedback --------------------------- */

  const Confidence = {
    render(data) {
      const score = Math.max(0, Math.min(1, Number(data.confidence_score) || 0));
      const percent = Math.round(score * 100);
      const level = score >= 0.8 ? "high" : score >= 0.6 ? "medium" : "low";
      const card = $("#confidenceCard");
      card.classList.remove("is-high", "is-medium", "is-low");
      card.classList.add("is-" + level);
      $("#confidenceLevel").textContent = t(`confidence.${level}`);
      $("#confidenceValue").textContent = `${percent}%`;
      $("#confidenceFill").style.width = `${percent}%`;
      const sourceKey = data.source_type ? `source.${data.source_type}` : "";
      $("#confidenceSource").textContent = sourceKey
        ? t("confidence.source", { source: t(sourceKey) })
        : "—";
      $("#confidenceHint").textContent = t("confidence.low_hint");
      $("#confidenceHint").hidden = !data.verification_required;
    },
  };

  const Feedback = {
    open() {
      const data = state.lastDecode || {};
      const form = $("#refineForm");
      form.elements.communication_cue.value = data.phrase || $("#phraseInput").value || "";
      // Never prefill the context field with a status/fallback sentence.
      form.elements.context.value = data.meaning_source === "fallback" ? "" : (data.meaning || "");
      form.elements.calm_response.value = data.calm_response || "";
      $("#refineModal").hidden = false;
      form.elements.calm_response.focus();
    },

    close() { $("#refineModal").hidden = true; },

    async save(event) {
      event.preventDefault();
      const form = event.target;
      const data = state.lastDecode || {};
      const cue = (form.elements.communication_cue.value || "").trim();
      const response = (form.elements.calm_response.value || "").trim();
      if (!cue || !response) {
        toast(t("toast.empty_phrase"));
        return;
      }
      const button = form.querySelector('[type="submit"]');
      button.disabled = true;
      try {
        await api("/api/feedback", {
          method: "POST",
          body: JSON.stringify({
            communication_cue: cue,
            context: form.elements.context.value,
            calm_response: response,
            matched_triggers: data.matched_triggers || [],
            replaces: (data.matches && data.matches[0] && data.matches[0].id) || "",
            language: state.language,
          }),
        });
        this.close();
        toast(t("refine.saved"));
        MemoryPanel.refresh();
        $("#phraseInput").value = cue;
        await Decode.run(cue, state.lastContexts, true);
      } catch (err) {
        toast(`${t("toast.refine_failed")}: ${err.message}`);
      } finally {
        button.disabled = false;
      }
    },
  };

  const MemoryPanel = {
    async refresh() {
      try {
        const stats = await api("/api/memory", { method: "GET" });
        $("#memoryStats").textContent = t("memory.stats", {
          total: stats.total,
          verified: (stats.by_source_type && stats.by_source_type.caregiver_verified) || 0,
        });
      } catch (_) {
        $("#memoryStats").textContent = "—";
      }
    },
  };

  /* --------------------------- Transparency, safety & read-aloud --------------------------- */

  const Why = {
    render(data) {
      const panel = $("#whyPanel");
      const button = $("#whyBtn");
      const list = $("#whyList");
      if (!panel || !button || !list) return;
      if (!data) {
        panel.hidden = true;
        button.setAttribute("aria-expanded", "false");
        list.replaceChildren();
        return;
      }
      const matches = (data.matches || []).slice(0, 3);
      list.replaceChildren();
      if (!matches.length) {
        list.appendChild(makeEl("p", "why-empty", t("why.empty")));
      } else {
        matches.forEach((m) => {
          const row = makeEl("div", "why-row");
          const body = makeEl("div", "why-body");
          body.appendChild(makeEl("span", "why-cue", `“${m.communication_cue || "—"}”`));
          if (m.context) body.appendChild(makeEl("span", "why-context", m.context));
          row.appendChild(body);
          const meta = makeEl("div", "why-meta");
          meta.appendChild(makeEl("span", "why-kind", t(`source.${m.source_type}`) || m.source_type));
          const sim = makeEl("span", "why-stat");
          sim.innerHTML = "";
          sim.appendChild(document.createTextNode(`${t("why.similarity")} `));
          const simB = makeEl("b", "", `${Math.round((m.similarity || 0) * 100)}%`);
          sim.appendChild(simB);
          meta.appendChild(sim);
          const pri = makeEl("span", "why-stat");
          pri.appendChild(document.createTextNode(`${t("why.priority")} `));
          pri.appendChild(makeEl("b", "", (m.source_priority || 0).toFixed(2)));
          meta.appendChild(pri);
          row.appendChild(meta);
          list.appendChild(row);
        });
      }
    },

    toggle() {
      const panel = $("#whyPanel");
      const button = $("#whyBtn");
      panel.hidden = !panel.hidden;
      button.setAttribute("aria-expanded", String(!panel.hidden));
    },

    close() {
      $("#whyPanel").hidden = true;
      $("#whyBtn").setAttribute("aria-expanded", "false");
    },
  };

  const Safety = {
    render(data) {
      const note = $("#safetyNote");
      if (!note) return;
      const info = (data && data.safety) || {};
      if (info.screened) {
        note.textContent = t("safety.filtered");
        note.classList.add("is-filtered");
        note.hidden = false;
      } else if (info.checked) {
        note.textContent = t("safety.checked");
        note.classList.remove("is-filtered");
        note.hidden = false;
      } else {
        note.hidden = true;
      }
    },
  };

  const SPEECH_LANGS = {
    en: "en-US", ta: "ta-IN", hi: "hi-IN", te: "te-IN", kn: "kn-IN", ml: "ml-IN",
    bn: "bn-IN", mr: "mr-IN", gu: "gu-IN", pa: "pa-IN", or: "or-IN", as: "as-IN", ur: "ur-PK",
  };

  const Speech = {
    available() { return typeof window !== "undefined" && "speechSynthesis" in window; },

    label() { return t(this.available() && window.speechSynthesis.speaking ? "a11y.stop_reading" : "a11y.read_aloud"); },

    sync() {
      const button = $("#readAloudBtn");
      if (!button) return;
      button.hidden = !this.available();
      const span = button.querySelector("span");
      if (span) span.textContent = this.label();
    },

    stop() {
      if (this.available()) window.speechSynthesis.cancel();
      this.sync();
    },

    toggle() {
      if (!this.available()) return;
      const synth = window.speechSynthesis;
      if (synth.speaking) { this.stop(); return; }
      const text = ($("#resCalmResponse") || {}).textContent || "";
      if (!text.trim()) return;
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = SPEECH_LANGS[state.language] || "en-US";
      utterance.rate = 0.92;
      utterance.pitch = 1;
      utterance.onend = () => this.sync();
      utterance.onerror = () => this.sync();
      this.sync();
      synth.speak(utterance);
      this.sync();
    },
  };

  /* --------------------------- Workspace 01: decode --------------------------- */

  const Decode = {
    syncChips() {
      $$("#contextChips .chip").forEach((chip) => {
        chip.classList.toggle("active", state.contexts.has(chip.dataset.context));
      });
    },

    async run(customPhrase, customContexts, silent = false) {
      const phrase = (customPhrase !== undefined ? customPhrase : $("#phraseInput").value).trim();
      if (!phrase) {
        if (!silent) {
          toast(t("toast.empty_phrase"));
          $("#phraseInput").focus();
        }
        return;
      }
      const contexts = customContexts !== undefined ? customContexts : Array.from(state.contexts);
      state.lastPhrase = phrase;
      state.lastContexts = contexts.slice();
      state.busy.decode = true;
      UI.renderButtons();
      $("#decodeBtn").disabled = true;
      try {
        const data = await api("/api/decode", {
          method: "POST",
          body: JSON.stringify({ phrase, context: contexts, language: state.language, engine: state.engine }),
        });
        this.render(data);
        state.lastDecode = data;
        if (!silent && data.verification_required) Feedback.open();
      } catch (err) {
        toast(`${t("toast.decode_failed")}: ${err.message}`);
      } finally {
        state.busy.decode = false;
        $("#decodeBtn").disabled = false;
        UI.renderButtons();
      }
    },

    render(data) {
      $("#decodeEmpty").hidden = true;
      $("#decodeResults").hidden = false;
      Confidence.render(data);
      Why.render(data);
      Safety.render(data);
      Speech.stop();

      $("#resMeaning").textContent = data.meaning || "";
      const matchTag = $("#resProfileMatch");
      if (data.profile_match) {
        matchTag.textContent = t("ws1.profile_match", { name: childDisplayName(), phrase: data.profile_match });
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
          item.appendChild(makeEl("p", "trigger-strategy", t("ws1.trigger_strategy") + (m.strategy || "")));
          triggersBox.appendChild(item);
        });
      } else {
        triggersBox.appendChild(makeEl("div", "trigger-none", t("ws1.trigger_none")));
      }

      const fallback = $("#fallbackNote");
      if (data.verification_required) {
        fallback.textContent = t("ws1.fallback");
        fallback.title = data.model_error || "";
        fallback.hidden = false;
      } else {
        fallback.hidden = true;
      }
    },

    clear() {
      state.lastDecode = null;
      state.lastPhrase = "";
      state.lastContexts = [];
      $("#decodeResults").hidden = true;
      $("#decodeEmpty").hidden = false;
      $("#fallbackNote").hidden = true;
      $("#safetyNote").hidden = true;
      Why.close();
      Speech.stop();
    },

    wire() {
      $$("#contextChips .chip").forEach((chip) => {
        chip.addEventListener("click", () => {
          const value = chip.dataset.context;
          if (state.contexts.has(value)) state.contexts.delete(value);
          else state.contexts.add(value);
          this.syncChips();
        });
      });
      $$("#demoStickies .sticky").forEach((sticky) => {
        sticky.addEventListener("click", () => {
          const phrase = sticky.dataset.phrase;
          const contexts = sticky.dataset.context ? [sticky.dataset.context] : [];
          $("#phraseInput").value = phrase;
          state.contexts = new Set(contexts);
          this.syncChips();
          this.run(phrase, contexts);
        });
      });
      $("#decodeBtn").addEventListener("click", () => this.run());
      $("#phraseInput").addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") this.run();
      });
      $("#copyScriptBtn").addEventListener("click", () => copyText($("#resCalmResponse").textContent, "ws1.copied"));
      $("#refineBtn").addEventListener("click", () => Feedback.open());
      $("#whyBtn").addEventListener("click", () => Why.toggle());
      $("#readAloudBtn").addEventListener("click", () => Speech.toggle());
    },
  };

  /* --------------------------- Workspace 02: story --------------------------- */

  const Story = {
    async run(quickChange, silent = false) {
      const change = (quickChange !== undefined ? quickChange : $("#changeInput").value).trim();
      if (!change) {
        if (!silent) {
          toast(t("toast.empty_change"));
          $("#changeInput").focus();
        }
        return;
      }
      $("#changeInput").value = change;
      state.lastChange = change;
      state.busy.story = true;
      UI.renderButtons();
      $("#storyBtn").disabled = true;
      try {
        const data = await api("/api/story", {
          method: "POST",
          body: JSON.stringify({ change, language: state.language, engine: state.engine }),
        });
        this.render(data);
      } catch (err) {
        toast(`${t("toast.story_failed")}: ${err.message}`);
      } finally {
        state.busy.story = false;
        $("#storyBtn").disabled = false;
        UI.renderButtons();
      }
    },

    render(data) {
      $("#storyEmpty").hidden = true;
      $("#storyBoard").hidden = false;
      $("#printCardBtn").hidden = false;
      $("#storyTitleText").textContent = data.title || t("backend.story_title");

      const stepsBox = $("#storySteps");
      stepsBox.replaceChildren();
      (data.steps || []).forEach((step, idx) => {
        const card = makeEl("article", "card story-step");
        const head = makeEl("div", "story-step-head");
        head.appendChild(makeEl("span", "step-number", String(idx + 1)));
        head.appendChild(makeEl("h4", "", step.label || t(`backend.label_${idx + 1}`)));
        card.appendChild(head);
        card.appendChild(makeEl("p", "", step.text || ""));
        if (step.visual_cue) card.appendChild(makeEl("span", "visual-cue", "✎ " + step.visual_cue));
        stepsBox.appendChild(card);
      });

      $("#storyCalmTip").textContent = t("ws2.calm_tip") + (data.calm_tip || "");
      const fallback = $("#storyFallbackNote");
      if (data.offline_fallback) {
        fallback.textContent = data.fallback_note || t("ws2.fallback");
        fallback.title = data.model_error || "";
        fallback.hidden = false;
      } else {
        fallback.hidden = true;
      }
    },

    clear() {
      state.lastChange = "";
      $("#storyBoard").hidden = true;
      $("#storyEmpty").hidden = false;
      $("#printCardBtn").hidden = true;
      $("#storyFallbackNote").hidden = true;
      $("#changeInput").value = "";
    },

    wire() {
      $$(".quickfill").forEach((btn) => btn.addEventListener("click", () => this.run(btn.dataset.change)));
      $("#storyBtn").addEventListener("click", () => this.run());
      $("#printCardBtn").addEventListener("click", () => window.print());
    },
  };

  /* --------------------------- Outputs re-localisation --------------------------- */

  const Outputs = {
    async refresh() {
      const jobs = [];
      if (state.lastPhrase) jobs.push(Decode.run(state.lastPhrase, state.lastContexts, true));
      if (state.lastChange) jobs.push(Story.run(state.lastChange, true));
      await Promise.all(jobs);
    },
    clear() { Decode.clear(); Story.clear(); },
  };

  /* --------------------------- Live HTML5 doodle canvas --------------------------- */

  const Sketch = (function () {
    const sketchpad = $("#sketchpad");
    const canvas = $("#doodleCanvas");
    const ctx = canvas.getContext("2d");
    const strokes = [];
    const drawer = $("#sketchDrawer");
    const backdrop = $("#drawerBackdrop");
    const inlineSlot = $("#sketch-inline-slot");
    const drawerSlot = $("#sketch-drawer-slot");
    let currentStroke = null;
    let brushColor = "#2B2B28";
    let brushSize = 5;
    let activeTool = "brush";
    let backdropTimer = null;

    function drawPaper() {
      ctx.fillStyle = "#FFFDF8";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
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

    function redraw() {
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

    function open() {
      clearTimeout(backdropTimer);
      drawerSlot.appendChild(sketchpad);
      backdrop.hidden = false;
      drawer.classList.add("open");
      drawer.setAttribute("aria-hidden", "false");
      redraw();
    }

    function close() {
      if (!drawer.classList.contains("open")) return;
      drawer.classList.remove("open");
      drawer.setAttribute("aria-hidden", "true");
      backdropTimer = setTimeout(() => { backdrop.hidden = true; }, 260);
      inlineSlot.appendChild(sketchpad);
      redraw();
    }

    function wire() {
      canvas.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        canvas.setPointerCapture(e.pointerId);
        currentStroke = { tool: activeTool, color: brushColor, size: brushSize, points: [pointerPoint(e)] };
        redraw();
      });
      canvas.addEventListener("pointermove", (e) => {
        if (!currentStroke) return;
        currentStroke.points.push(pointerPoint(e));
        redraw();
      });
      const finish = () => {
        if (!currentStroke) return;
        strokes.push(currentStroke);
        currentStroke = null;
      };
      canvas.addEventListener("pointerup", finish);
      canvas.addEventListener("pointercancel", finish);
      canvas.addEventListener("lostpointercapture", finish);

      $$("#sketchpad .swatch").forEach((swatch) => {
        swatch.addEventListener("click", () => {
          $$("#sketchpad .swatch").forEach((s) => s.classList.remove("active"));
          swatch.classList.add("active");
          if (swatch.dataset.tool === "eraser") activeTool = "eraser";
          else {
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
        redraw();
        toast(t("sketch.cleared"));
      });
      $("#downloadDoodleBtn").addEventListener("click", () => {
        const link = document.createElement("a");
        link.download = "SabkeLiyeSaathi-visual-cue.png";
        link.href = canvas.toDataURL("image/png");
        link.click();
        toast(t("sketch.saved"));
      });

      $("#sketchDrawerBtn").addEventListener("click", open);
      $("#closeDrawerBtn").addEventListener("click", close);
      backdrop.addEventListener("click", close);
      window.addEventListener("beforeprint", close);
      redraw();
    }

    return { wire, redraw, close, isOpen: () => drawer.classList.contains("open") };
  })();

  /* --------------------------- Care mode & profile switcher --------------------------- */

  const Profiles = {
    displayName(entry) {
      return entry.nickname || entry.name || entry.id;
    },

    async refresh() {
      try {
        const data = await api("/api/profiles", { method: "GET" });
        state.profiles = data.profiles || [];
        state.activeProfileId = data.active_id || (state.profiles[0] && state.profiles[0].id);
        if (data.care_mode) state.settings.care_mode = data.care_mode;
      } catch (_) {
        /* keep last known list */
      }
      this.render();
      UI.applyDynamic();
    },

    render() {
      const multi = state.settings.care_mode === "multi";
      $("#careBar").hidden = !multi;
      $("#settingsProfilesWrap").hidden = !multi;

      const select = $("#profileSelect");
      select.replaceChildren();
      state.profiles.forEach((entry) => {
        const option = makeEl("option", "", `${this.displayName(entry)} · ${entry.name || ""}`);
        option.value = entry.id;
        select.appendChild(option);
      });
      select.value = state.activeProfileId;

      const list = $("#settingsProfiles");
      list.replaceChildren();
      if (multi) {
        state.profiles.forEach((entry) => {
          const row = makeEl("div", `settings-profile-row ${entry.id === state.activeProfileId ? "active" : ""}`);
          row.appendChild(makeEl("strong", "", this.displayName(entry)));
          row.appendChild(makeEl("small", "", entry.file || ""));
          if (entry.id !== state.activeProfileId) {
            const choose = makeEl("button", "mini-btn", t("care.switcher"));
            choose.type = "button";
            choose.addEventListener("click", () => this.switchTo(entry.id));
            row.appendChild(choose);
          }
          const del = makeEl("button", "mini-btn mini-btn-danger", t("common.delete"));
          del.type = "button";
          del.addEventListener("click", () => this.remove(entry.id));
          row.appendChild(del);
          list.appendChild(row);
        });
      }
      UI.applyDynamic();
    },

    async switchTo(id) {
      try {
        const data = await api("/api/profiles/active", { method: "PUT", body: JSON.stringify({ active_id: id }) });
        state.profiles = data.profiles || [];
        state.activeProfileId = data.active_id;
        state.settings.active_profile_id = data.active_id;
        Settings.writeLocal();
        const entry = state.profiles.find((p) => p.id === data.active_id);
        Outputs.clear();
        this.render();
        await Notebook.load();
        toast(t("care.select_toast", { name: entry ? this.displayName(entry) : "" }));
      } catch (err) {
        toast(err.message);
      }
    },

    async add(formData) {
      try {
        const data = await api("/api/profiles", {
          method: "POST",
          body: JSON.stringify({
            name: (formData.get("name") || "").trim(),
            nickname: (formData.get("nickname") || "").trim(),
            age: formData.get("age") || "",
          }),
        });
        await Settings.save({ care_mode: "multi", active_profile_id: data.created });
        state.activeProfileId = data.created;
        $("#childModal").hidden = true;
        $("#childForm").reset();
        Outputs.clear();
        await this.refresh();
        await Notebook.load();
        toast(t("care.added_toast", { name: (formData.get("name") || "").trim() }));
      } catch (err) {
        toast(err.message);
      }
    },

    async remove(id) {
      const entry = state.profiles.find((p) => p.id === id) || { name: id };
      if (!window.confirm(t("care.delete_confirm", { name: this.displayName(entry) }))) return;
      try {
        const data = await api(`/api/profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
        state.profiles = data.profiles || [];
        state.activeProfileId = data.active_id;
        state.settings.active_profile_id = data.active_id;
        Settings.writeLocal();
        Outputs.clear();
        this.render();
        await Notebook.load();
        toast(t("care.deleted_toast", { name: this.displayName(entry) }));
      } catch (err) {
        toast(err.data && err.data.error === "KEEP_LAST_PROFILE" ? t("care.cannot_delete") : err.message);
      }
    },
  };

  /* --------------------------- Language & care mode switching --------------------------- */

  async function setLanguage(rawCode, options = {}) {
    const code = await I18n.set(rawCode);
    state.language = code;
    state.settings.language = code;
    Settings.writeLocal();
    Speech.stop();
    UI.renderButtons();
    Status.render(state.status);
    if (state.profile) Notebook.render();
    Profiles.render();
    UI.applyDynamic();
    try {
      await Settings.save({ language: code });
    } catch (_) {
      /* local copy is enough */
    }
    if (options.refresh !== false) Outputs.refresh();
    if (options.toast !== false) toast(t("care.language_toast", { lang: I18n.meta().native }));
    return code;
  }

  async function setCareMode(mode) {
    const next = mode === "multi" ? "multi" : "single";
    await Settings.save({ care_mode: next });
    Profiles.render();
    UI.applyDynamic();
    toast(t("care.changed_toast"));
  }

  /* --------------------------- First-launch onboarding --------------------------- */

  const Onboarding = {
    draft: { language: null, mode: null },

    renderLanguageGrid() {
      const grid = $("#languageGrid");
      grid.replaceChildren();
      I18n.languages.forEach((lang) => {
        const btn = makeEl("button", "lang-option");
        btn.type = "button";
        btn.dataset.code = lang.code;
        btn.dataset.search = `${lang.english} ${lang.native} ${lang.code}`.toLowerCase();
        btn.setAttribute("role", "radio");
        btn.setAttribute("aria-checked", "false");
        btn.appendChild(makeEl("span", "lang-native", lang.native));
        btn.appendChild(makeEl("span", "lang-english", lang.english));
        btn.appendChild(makeEl("span", "lang-check", "✓"));
        btn.addEventListener("click", async () => {
          this.draft.language = lang.code;
          $$(".lang-option", grid).forEach((other) => {
            const active = other === btn;
            other.classList.toggle("active", active);
            other.setAttribute("aria-checked", active ? "true" : "false");
          });
          $("#onboardContinue").disabled = false;
          // Preview the choice instantly — every label switches with it.
          await I18n.set(lang.code);
        });
        grid.appendChild(btn);
      });
      this.filter();
    },

    filter() {
      const query = ($("#languageSearch").value || "").trim().toLowerCase();
      let shown = 0;
      $$(".lang-option").forEach((btn) => {
        const match = !query || btn.dataset.search.includes(query);
        btn.hidden = !match;
        if (match) shown += 1;
      });
      $("#languageEmpty").hidden = shown > 0;
      $("#languageEmpty").textContent = t("onboard.search");
    },

    setStep(step) {
      $("#onboardStep1").hidden = step !== 1;
      $("#onboardStep2").hidden = step !== 2;
    },

    show() {
      this.draft = { language: null, mode: null };
      $("#languageSearch").value = "";
      $("#onboardContinue").disabled = true;
      $("#onboardFinish").disabled = true;
      $$(".mode-card").forEach((card) => card.classList.remove("active"));
      this.renderLanguageGrid();
      this.setStep(1);
      $("#onboarding").hidden = false;
      document.body.classList.add("booting");
    },

    async finish() {
      if (!this.draft.language || !this.draft.mode) return;
      await setLanguage(this.draft.language, { refresh: false, toast: false });
      await Settings.save({ language: this.draft.language, care_mode: this.draft.mode, onboarded: true });
      state.settings.onboarded = true;
      Settings.writeLocal();
      $("#onboarding").hidden = true;
      document.body.classList.remove("booting");
      Profiles.render();
      UI.applyDynamic();
      toast(t("care.language_toast", { lang: I18n.meta().native }));
    },

    wire() {
      $("#languageSearch").addEventListener("input", () => this.filter());
      $("#onboardContinue").addEventListener("click", () => this.setStep(2));
      $("#onboardBack").addEventListener("click", () => this.setStep(1));
      $$(".mode-card").forEach((card) => {
        card.addEventListener("click", () => {
          this.draft.mode = card.dataset.mode;
          $$(".mode-card").forEach((other) => other.classList.toggle("active", other === card));
          $("#onboardFinish").disabled = false;
        });
      });
      $("#onboardFinish").addEventListener("click", () => this.finish());
    },
  };

  /* --------------------------- wiring --------------------------- */

  function wireHeader() {
    $$(".rail-tab").forEach((tab) => {
      tab.addEventListener("click", () => UI.setWorkspace(tab.dataset.workspace));
    });

    $("#languageSelect").addEventListener("change", (e) => setLanguage(e.target.value));
    $("#settingsLanguage").addEventListener("change", (e) => setLanguage(e.target.value));
    $("#settingsCareMode").addEventListener("change", (e) => setCareMode(e.target.value));
    $("#settingsTextScale").addEventListener("change", (e) => {
      UI.applyTextScale(e.target.value);
      Settings.save({ text_scale: e.target.value });
    });

    $$("[data-engine]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.engine = btn.dataset.engine;
        Settings.save({ engine: state.engine });
        UI.renderButtons();
        Status.check(false, true);
        Outputs.refresh();
      });
    });

    $("#darkModeBtn").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      UI.applyTheme(next);
      Settings.save({ theme: next });
      toast(next === "dark" ? t("header.dark") : t("header.light"));
    });

    $("#statusBadge").addEventListener("click", () => Status.open());
    $("#closeModalBtn").addEventListener("click", () => Status.close());
    $("#setupModal").addEventListener("click", (e) => {
      if (e.target === $("#setupModal")) Status.close();
    });
    $("#copyCommandBtn").addEventListener("click", () => copyText($("#setupCommand").textContent, "modal.copied"));
    $("#recheckBtn").addEventListener("click", async () => {
      // Always run the real generation probe. /v1/models being green is not
      // proof that chat works, and closing the modal on that alone hid failures.
      $("#recheckBtn").textContent = t("modal.checking");
      await Status.check(false, true);
      UI.renderButtons();
      if (state.status && state.status.ready && (!state.probe || state.probe.ok)) {
        Status.close();
        toast(t("modal.ready_toast"));
      } else {
        toast(state.probe && !state.probe.ok ? state.probe.detail : t("modal.still_off"));
      }
    });
  }

  function wireModals() {
    const openSettings = () => {
      UI.renderButtons();
      Profiles.render();
      MemoryPanel.refresh();
      $("#settingsModal").hidden = false;
    };
    const closeSettings = () => { $("#settingsModal").hidden = true; };
    const openChild = () => { $("#childModal").hidden = false; $("#childForm [name='name']").focus(); };
    const closeChild = () => { $("#childModal").hidden = true; };

    $("#settingsBtn").addEventListener("click", openSettings);
    $("#closeSettingsBtn").addEventListener("click", closeSettings);
    $("#closeSettingsFooter").addEventListener("click", closeSettings);
    $("#settingsModal").addEventListener("click", (e) => { if (e.target === $("#settingsModal")) closeSettings(); });
    $("#settingsAddChild").addEventListener("click", openChild);
    $("#addChildBtn").addEventListener("click", openChild);
    $("#closeChildModalBtn").addEventListener("click", closeChild);
    $("#childModal").addEventListener("click", (e) => { if (e.target === $("#childModal")) closeChild(); });
    $("#childForm").addEventListener("submit", (e) => {
      e.preventDefault();
      Profiles.add(new FormData(e.target));
    });
    $("#closeRefineBtn").addEventListener("click", () => Feedback.close());
    $("#refineModal").addEventListener("click", (e) => { if (e.target === $("#refineModal")) Feedback.close(); });
    $("#refineForm").addEventListener("submit", (e) => Feedback.save(e));

    $("#profileSelect").addEventListener("change", (e) => Profiles.switchTo(e.target.value));
    $("#deleteChildBtn").addEventListener("click", () => Profiles.remove(state.activeProfileId));

    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      Status.close();
      closeSettings();
      closeChild();
      Feedback.close();
      Sketch.close();
      Speech.stop();
    });
  }

  /* --------------------------- boot --------------------------- */

  async function boot() {
    I18n.onApply = () => UI.applyDynamic();
    try {
      await I18n.init("en");
    } catch (err) {
      document.body.classList.remove("booting");
      toast(`Localization files unavailable: ${err.message}`);
      return;
    }

    wireHeader();
    wireModals();
    Decode.wire();
    Story.wire();
    Notebook.wire();
    Sketch.wire();
    Onboarding.wire();

    await Settings.load();
    await I18n.set(state.settings.language);
    state.language = I18n.code;
    UI.buildLanguageSelects();
    UI.applyTheme(state.settings.theme);
    UI.applyTextScale(state.settings.text_scale);
    UI.renderButtons();
    Speech.sync();
    Onboarding.renderLanguageGrid();
    await Notebook.load();
    await Profiles.refresh();
    MemoryPanel.refresh();
    Status.check(false);
    setInterval(() => Status.check(false), 5000);

    if (!state.settings.onboarded) Onboarding.show();
    else document.body.classList.remove("booting");
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
