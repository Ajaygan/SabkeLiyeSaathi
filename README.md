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

## Memory: one vector store, no runtime JSON

All behavioral patterns live in **one local FAISS vector database**. There are no hardcoded response arrays and no runtime JSON notebook reads.

```
data/vector_store/
    memory.sqlite3   canonical records, embeddings, settings, child profiles
    index.faiss      FAISS IndexFlatIP (cosine) search index
```

`memory.sqlite3` is the store's internal metadata engine (the same role ChromaDB's sqlite plays); the FAISS index is derived from those rows and rebuilt automatically. A `records_revision` key keeps the index in sync even when a CLI helper writes from another process.

| Module | Responsibility |
| --- | --- |
| `embeddings.py` | Deterministic Unicode-aware hashed n-gram embeddings — offline, no model download, works for every Indian script |
| `vector_store.py` | The single storage layer: records, state, profiles, FAISS cosine search |
| `memory.py` | Priority-weighted ranking, confidence scoring, notebook projection, verified feedback |
| `llm_client.py` | Local Qwen (Ollama / LM Studio), status check, transcript triple extraction |
| `profiles.py` | Settings, care mode and child metadata — rows in the same store DB |
| `i18n.py` / `static/i18n.js` | 13-language registry and translated UI strings (not behavioral data) |

A record is `{context, communication_cue, calm_response}` plus `triggers`, `kind` (`pattern` / `trigger` / `comfort`), `source_type`, `language` and `child_id`. `data/child_profile.json` remains in the repo **only as a historical import dataset** — nothing at runtime reads it.

### CLI helpers (manual, never part of a request)

| Command | Purpose |
| --- | --- |
| `python seed_from_json.py [--json dataset.json] [--reset]` | **One-time import** of any legacy JSON dataset; tags records `source_type: "seed"`. `app.py` calls `bootstrap_if_empty()` once on a fresh clone, so no manual step is needed. |
| `python ingest_transcripts.py --text notes/` / `--youtube URL_OR_ID` | Pulls raw text files or YouTube transcripts, extracts `{context, communication_cue, calm_response}` with local Qwen (offline labelled-block parser as fallback), and writes to **the same store** as `source_type: "transcript"`. |
| `python export_training_data.py --out data/exports/training.jsonl` | **Manual** JSON/JSONL export for future Unsloth/QLoRA fine-tuning. Supports `--style chat`, `--format json`, `--source-type`, `--no-metadata`. |

`ingest_transcripts.py` is the only component that may reach the internet (YouTube). It is a CLI command: the running app stays 100% offline. JSON/JSONL appears **only** as this manual export, plus the one-time seed import.

Offline labelled-block format for `--text` files (used when Qwen is unavailable or `--no-llm`):

```
Context: the classroom assembly replaced morning class
Cue: Bus yellow, no class
Response: I heard you. Today is assembly, then class. Let's look at the picture together.
---
```

### Priority-weighted retrieval & confidence

Every decode query does a FAISS cosine search and ranks matches by

```
rank_score = similarity * (0.6 + 0.4 * source_priority)
caregiver_verified (1.0)  >  transcript (0.85)  >  seed (0.65)
```

`confidence_score` (0.0–1.0) combines the best ranked match, agreement of the top three, and source priority. The API returns `calm_response`, `matched_triggers`, `confidence_score`, `source_type` and `verification_required`; the UI shows an ink-bordered confidence bar (sage / mustard / terracotta), percentage, source badge and low-confidence hint.

### Live feedback

When `confidence_score < 0.60` the **Verify this response** sheet opens automatically; the **Refine Response** button opens it any time. Saving writes a `source_type: "caregiver_verified"` record straight into the FAISS store, so the next identical query immediately returns the caregiver's own words at higher priority and confidence. Notebook edits use the same path — there is no second storage system.

---

## Languages

13 languages out of the box: **English, தமிழ் (Tamil), हिन्दी (Hindi), తెలుగు (Telugu), ಕನ್ನಡ (Kannada), മലയാളം (Malayalam), বাংলা (Bengali), मराठी (Marathi), ગુજરાતી (Gujarati), ਪੰਜਾਬੀ (Punjabi), ଓଡ଼ିଆ (Odia), অসমীয়া (Assamese), اردو (Urdu)**.

Localization is data-driven: `static/locales/languages.json` (registry) + `static/locales/<code>.json` (239 flat keys). **Adding a language = one registry entry + one JSON file.** Missing keys fall back to English. Switching language instantly relocalises every label, button, placeholder, aria-label, status stamp, confidence meter and visible AI output. `i18n.language_instruction()` tells local Qwen which script to write in; Urdu switches the layout to RTL.

---

## What's inside

| Workspace | What it does |
| --- | --- |
| **01 · Decode Phrase** | Type a repeated phrase or tap one of the 4 demo sticky notes. Ranked vector memories supply a calm response, likely meaning, sensory triggers and a confidence meter; local Qwen may add an explanation on low-confidence queries. |
| **02 · Routine-Change Story Card** | Describe a sudden change (or use a quick-fill) to generate a personalised 4-step visual story. Includes a **live HTML5 doodle canvas** (charcoal, sage, terracotta, mustard, eraser, brush size, Clear, Save PNG), a quick drawer accessible from any tab, and Print / Save Card. Comfort items and triggers come from the vector store. |
| **03 · Private Child Profile** | A projection of vector-store records: child details, echolalia/idiolect dictionary, sensory triggers + calm strategies, comforting items/routines. Edits index new `caregiver_verified` records; **View vector records** shows the store projection. |

**Pre-seeded sample profile:** Aarav ("Aaru"), age 9 — 8 Tamil/English echolalia phrases (*"Fan off, spider coming"*, *"Red car go bye-bye"*, *"Amma bus yellow"*, …), 4 sensory triggers and 4 comforting items/routines, imported once as `seed` records.

### First-launch onboarding & care mode
- **Step 1** — music-app-style language picker with search; picking a card previews the whole sheet in that language immediately.
- **Step 2** — **One child** (parent/home) or **Multiple children** (childcare centre, group home, classroom).
- In multi mode a **profile switcher bar** appears: select a child, **+ Add child**, **Delete child**, plus per-child management inside **⚙ Setup & preferences**. Each child's records are scoped by `child_id`; shared records (`child_id: ""`) apply to everyone.
- Preferences live in `localStorage` and in the vector store's `state` table.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/memory` | Store stats, source priorities, low-confidence threshold |
| `GET\|PUT /api/settings` | Preferences: `language`, `care_mode`, `active_profile_id`, `engine`, `theme`, `onboarded` |
| `GET /api/i18n?language=<code>` | Language registry + merged string bundle |
| `GET\|POST /api/profiles`, `PUT /api/profiles/active`, `DELETE /api/profiles/<id>` | Child profile management |
| `GET /api/status?engine=ollama\|lmstudio` | Health-check of the local model server |
| `POST /api/decode` | `{phrase, context[], language, engine}` → `calm_response`, `matched_triggers`, `confidence_score`, `source_type`, `matches`, meaning/stamp |
| `POST /api/feedback` | `{communication_cue, context, calm_response, matched_triggers?, replaces?}` → writes a `caregiver_verified` record, returns updated confidence |
| `POST /api/story` | `{change, language, engine}` → 4-step visual story board |
| `GET\|POST\|PUT\|DELETE /api/profile` | Notebook projection of the active child's vector records (no runtime JSON files) |

### Environment overrides (optional)
- `OLLAMA_HOST` (default `http://localhost:11434`), `OLLAMA_MODEL` (`qwen2.5:7b`)
- `LM_STUDIO_HOST` (default `http://localhost:1234`), `PORT` (default `5000`)
- `SLS_VECTOR_DIR` (default `data/vector_store`)

---

## Privacy by design

- The only network calls the app makes are to `localhost:11434` (Ollama) or `localhost:1234` (LM Studio); YouTube access exists only in the manual ingestion CLI.
- Child data never leaves the device; all memories, settings and profiles live in the local FAISS/SQLite store.
- Frontend assets are bundled locally — the app renders identically with the Wi-Fi off.
- Toggle **Dark Slate Sketchbook** mode in the header for a chalk-on-board feel, or switch any of the 13 languages from the header picker.
