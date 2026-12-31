/* ==========================================================================
   Client-side localization engine.

   locales/languages.json + locales/<code>.json are local files bundled with the
   app. A missing key always falls back to English, so adding a language only
   needs one registry entry and one JSON file — no JS or HTML edits.
   ========================================================================== */

(function (global) {
  "use strict";

  const LOCALES = "static/locales/";
  const FALLBACK_CODE = "en";

  async function fetchJSON(path) {
    const response = await fetch(path, { cache: "no-cache" });
    if (!response.ok) throw new Error(`Cannot load ${path}`);
    return response.json();
  }

  class I18n {
    constructor() {
      this.code = FALLBACK_CODE;
      this.languages = [];
      this.strings = {};
      this.cache = Object.create(null);
      this.onApply = null;
    }

    async init(language) {
      const [languages, english] = await Promise.all([
        fetchJSON(LOCALES + "languages.json"),
        fetchJSON(LOCALES + FALLBACK_CODE + ".json"),
      ]);
      this.languages = languages;
      this.cache[FALLBACK_CODE] = english;
      await this.set(language || FALLBACK_CODE);
    }

    normalize(raw) {
      const value = String(raw || "").trim().toLowerCase();
      if (!value) return FALLBACK_CODE;
      const base = value.split("-")[0].split("_")[0];
      const found = this.languages.find(
        (lang) =>
          lang.code === value ||
          lang.code === base ||
          lang.english.toLowerCase() === value ||
          lang.native.toLowerCase() === value
      );
      return found ? found.code : FALLBACK_CODE;
    }

    meta(code) {
      return this.languages.find((lang) => lang.code === (code || this.code)) || this.languages[0];
    }

    async bundle(code) {
      if (!this.cache[code]) {
        try {
          this.cache[code] = await fetchJSON(LOCALES + code + ".json");
        } catch (_) {
          this.cache[code] = {};
        }
      }
      return this.cache[code];
    }

    /** Translate a key, optionally interpolating {named} variables. */
    t(key, variables) {
      const template = this.strings[key] !== undefined
        ? this.strings[key]
        : (this.cache[FALLBACK_CODE] || {})[key];
      if (template === undefined) return key;
      if (!variables) return template;
      return template.replace(/\{(\w+)\}/g, (match, name) =>
        variables[name] !== undefined && variables[name] !== null ? String(variables[name]) : match
      );
    }

    /** Switch language: load the bundle, repaint the DOM, notify the app. */
    async set(rawCode) {
      const code = this.normalize(rawCode);
      const active = await this.bundle(code);
      this.code = code;
      this.strings = Object.assign({}, this.cache[FALLBACK_CODE], active);
      this.apply();
      return code;
    }

    apply() {
      const meta = this.meta();
      document.documentElement.lang = this.code;
      document.documentElement.dir = this.code === "ur" ? "rtl" : "ltr";
      document.title = "SabkeLiyeSaathi — " + this.t("app.tagline_offline");

      const paint = (selector, attribute) => {
        document.querySelectorAll(selector).forEach((el) => {
          const key = el.getAttribute(attribute);
          if (!key) return;
          const value = this.t(key);
          if (selector.includes("placeholder")) el.setAttribute("placeholder", value);
          else if (selector.includes("title")) el.setAttribute("title", value);
          else if (selector.includes("aria")) el.setAttribute("aria-label", value);
          else el.textContent = value;
        });
      };
      paint("[data-i18n]", "data-i18n");
      paint("[data-i18n-placeholder]", "data-i18n-placeholder");
      paint("[data-i18n-title]", "data-i18n-title");
      paint("[data-i18n-aria]", "data-i18n-aria");

      document.querySelectorAll("[data-language-native]").forEach((el) => {
        el.textContent = meta ? meta.native : "";
      });
      if (typeof this.onApply === "function") this.onApply();
    }
  }

  global.SLSI18n = new I18n();
})(window);
