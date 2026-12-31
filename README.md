# SabkeLiyeSaathi

**Offline Communication Co-Pilot for Autism & Down Syndrome** — built for the Unleash LLM Innovation Challenge (Inclusive Health track).

A warm, hand-drawn "paint canvas / sketchbook studio" web app that helps parents and teachers understand a child's echolalia and idiolect, build 4-step visual stories for sudden routine changes, and doodle a visual cue right beside the card. **Everything runs on the same device. No cloud APIs, no accounts, no telemetry, and zero external fonts or CDNs.**

---

## Run it locally in 3 steps

### 1. Install & start your local Qwen model (Ollama)
```bash
# Install Ollama from https://ollama.com, then:
ollama pull qwen2.5:7b
ollama serve
```
Keep Ollama running. The header stamp turns green: **`● 100% OFFLINE • QWEN READY`**.

> **Prefer LM Studio?** Load any `qwen2.5` model, start the local server (`Developer → Local Server → Start Server`), and switch the header toggle from **Ollama** to **LM Studio**. No code edits needed.

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the app
```bash
python app.py
```
Open **http://localhost:5000** in your browser — even with Wi-Fi completely turned off.

On first launch, a two-step paint-paper onboarding sheet asks for **your language** and **your care mode**. Both choices are stored locally, so the sheet never appears again. Change them anytime from the header **language picker** or the **⚙ Setup & preferences** dialog.

---

## Languages

13 languages out of the box: **English, தமிழ் (Tamil), हिन्दी (Hindi), తెలుగు (Telugu), ಕನ್ನಡ (Kannada), മലയാളം (Malayalam), বাংলা (Bengali), मराठी (Marathi), ગુજરાતી (Gujarati), ਪੰਜਾਬੀ (Punjabi), ଓଡ଼ିଆ (Odia), অসমীয়া (Assamese), اردو (Urdu)**.

Localization is data-driven and scalable:

| File | Purpose |
| --- | --- |
| `static/locales/languages.json` | Registry: code, English name, native name, script |
| `static/locales/<code>.json` | ~209 flat translation keys (UI, onboarding, care mode, fallbacks, toasts) |
| `i18n.py` | Backend registry, cached loader, English fallback, `t()`, script-aware Qwen instructions |
| `static/i18n.js` | Browser-side loader, `data-i18n` DOM painting, RTL for Urdu |

**Adding a language = one registry entry + one JSON file.** Missing keys fall back to English, so partial translations never break the UI. Switching language instantly relocalises every label, button, placeholder, aria-label, status stamp, notebook row and visible AI output (the last decode/story are re-requested in the new language). The Qwen prompt itself uses `i18n.language_instruction()` so replies come back in the right language and script.

---

## What's inside

| Workspace | What it does |
| --- | --- |
| **01 · Decode Phrase** | Type a repeated phrase or tap one of the 4 demo sticky notes. Local Qwen explains the likely meaning, stamps `HIGH` / `MEDIUM` / `UNSURE`, writes a literal calm-response script with a Copy button, and cross-checks sensory triggers from the child's profile. |
| **02 · Routine-Change Story Card** | Describe a sudden change (or use a quick-fill) to generate a personalised 4-step visual story. Includes a **live HTML5 doodle canvas** (charcoal, sage, terracotta, mustard, eraser, brush size, Clear, Save PNG), a quick drawer accessible from any tab, and Print / Save Card. |
| **03 · Private Child Profile** | Editable local JSON notebook with child details, an echolalia/idiolect dictionary, sensory triggers + calm strategies, and comforting items/routines. **View Raw Local JSON** points at whichever child file is currently open. |

**Pre-seeded sample profile:** Aarav ("Aaru"), age 9 — 8 Tamil/English echolalia phrases (*"Fan off, spider coming"*, *"Red car go bye-bye"*, *"Amma bus yellow"*, …), 4 sensory triggers with calm strategies, and 4 comforting items/routines.

### First-launch onboarding & care mode
- **Step 1** — music-app-style language picker with search; picking a card previews the whole sheet in that language immediately.
- **Step 2** — **One child** (parent/home) or **Multiple children** (childcare centre, group home, classroom).
- In multi mode a **profile switcher bar** appears below the header: select a child, **+ Add child**, **Delete child**, plus per-child management inside **⚙ Setup & preferences**. Each child gets its own JSON notebook under `data/profiles/`, so dictionaries, triggers, comforts and story cards never mix.
- Preferences live in `localStorage` (`sls-settings-v2`) and `data/settings.json`; child files are indexed in `data/profiles.json`. All are runtime-only local files.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/i18n?language=<code>` | Language registry + merged string bundle (English fallback baked in) |
| `GET\|PUT /api/settings` | Local preferences: `language`, `care_mode`, `active_profile_id`, `engine`, `theme`, `onboarded` |
| `GET\|POST /api/profiles` | List child profiles / create a new separate notebook |
| `PUT /api/profiles/active` | Switch the active child (`{active_id}`) |
| `DELETE /api/profiles/<id>` | Remove a child notebook (at least one profile is kept) |
| `GET /api/status?engine=ollama\|lmstudio` | Health-check of the local model server; `status_key` drives the localised stamp |
| `POST /api/decode` | `{phrase, context[], language, engine}` → meaning, confidence, calm script, matched triggers |
| `POST /api/story` | `{change, language, engine}` → 4-step visual story board (labels/localised template in any locale) |
| `GET /api/profile` | Read the **active** child's notebook (+ `meta.file` path) |
| `POST /api/profile` | Add item: `{section, item}` (`dictionary`, `triggers`, `comforts`) or replace full profile |
| `PUT /api/profile` | Update `{child}` or `{section, id, item}` |
| `DELETE /api/profile` | Delete `{section, id}` |

All LLM responses are parsed by a tolerant JSON extractor (handles markdown fences, surrounding prose and trailing commas), and every workspace has a graceful, fully-localised on-device notebook fallback if the local model is not running yet.

### Environment overrides (optional)
- `OLLAMA_HOST` (default `http://localhost:11434`)
- `OLLAMA_MODEL` (default `qwen2.5:7b`)
- `LM_STUDIO_HOST` (default `http://localhost:1234`)
- `PORT` (default `5000`)

---

## Privacy by design

- The only network calls the backend makes are to `localhost:11434` (Ollama) or `localhost:1234` (LM Studio).
- Child data never leaves the device; notebooks are written atomically under `data/`.
- Frontend assets are bundled locally — the app renders identically with the Wi-Fi off.
- Toggle **Dark Slate Sketchbook** mode in the header for a chalk-on-board feel, or switch any of the 13 languages from the header picker.
