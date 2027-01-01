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

> **Prefer LM Studio?** Load any `qwen2.5` model, start the local server (`Developer → Local Server → Start Server` on port 1234), and switch the header toggle from **Ollama** to **LM Studio**. No code edits needed.

**If the stamp is green but a story says the model was not used:** click the stamp → **Check Now**. That runs a real one-token generation (`/api/status?probe=1`), so the modal tells you the exact reason (model not loaded, wrong model id, empty reply, HTTP error) instead of guessing. The app prefers a *loaded* Qwen, retries other listed model ids when LM Studio says "model not found", and tolerates fenced JSON, content-parts and `<think>` reasoning tags. A phrase with no stored pattern is never described as "local model offline" — that message used to be a false alarm, and `backend.reason_unknown` now says what actually happened in all 13 languages.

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

## Architecture at a glance

```mermaid
flowchart LR
    U[Caregiver browser<br/>13 languages · RTL · read-aloud] --> F[Flask app.py<br/>local only]
    F --> M[memory.py<br/>priority ranking + confidence]
    M --> V[(vector_store.py<br/>FAISS + SQLite)]
    E[embeddings.py<br/>offline Indic n-grams] --> V
    F --> Q[llm_client.py<br/>local Qwen via Ollama / LM Studio]
    F --> S[safety.py<br/>wording guardrail]
    CLI[manual CLI helpers<br/>seed · ingest · India-First · export] --> V
    V --> X[training/train_lora.py<br/>optional QLoRA → GGUF]
```

The Flask app never opens a runtime JSON notebook. CLI helpers are the only
things that read datasets or write JSON/JSONL, and they all land in the same
vector store.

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
| `python india_first.py --data <AIKosh file> --slug <name> --to vector` | **Manual** India-First dataset adapter: converts a downloaded AIKosh/IndiaAI dataset into triples and indexes them in the same store as `transcript` records with `origin: "aikosh:<slug>"` (provenance preserved). Also `--to blocks` for `ingest_transcripts.py`. |
| `python export_training_data.py --out data/exports/training.jsonl` | **Manual** JSON/JSONL export for future Unsloth/QLoRA fine-tuning. Supports `--style chat`, `--format json`, `--source-type`, `--no-metadata`. |
| `python training/evaluate.py --mode retrieval --isolated` | Offline evaluation: retrieval consistency, confidence separation, low-confidence routing and caregiver-feedback lift on a throwaway store. |
| `python training/train_lora.py --data ... --gguf` | GPU/Colab-only QLoRA adapter + GGUF for LM Studio. Needs `training/requirements.txt`; see `docs/INDIA_FIRST.md`. |

`ingest_transcripts.py` is the only component that may reach the internet (YouTube). Datasets are always downloaded by hand from AIKosh. All of these are CLI commands: the running app stays 100% offline. JSON/JSONL appears **only** as this manual export, plus the one-time seed import and optional manual dataset ingestion.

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

## India-First datasets & a custom local model (optional)

Built for the [Unleash LLM Innovation Challenge](https://unleashllm.in/)'s
optional India-First Dataset Track. The challenge requires an **open-source LLM**
(Qwen 2.5 via Ollama/LM Studio satisfies that); a custom trained model is *not*
a rule. This repo adds a reproducible path for teams that want the extra edge:

1. Register as an Explorer on [AIKosh](https://aikosh.indiaai.gov.in/home/datasets),
   check the licence on the dataset page, download the file yourself.
2. `python india_first.py --data <file> --slug <name> --license "<licence>" --to vector --language ta`
   → curated Indic examples land in the **same** vector store, tagged
   `source_type: "transcript"` with an `aikosh:<slug>` provenance tag.
3. `python export_training_data.py --out data/exports/indic_mix.jsonl --style chat`
   → the only JSON/JSONL writer.
4. `python training/train_lora.py --data data/exports/indic_mix.jsonl --data <AIKosh file> --gguf`
   on a Colab T4 → QLoRA adapter on a small open-weight base model + a GGUF that
   LM Studio loads locally (no cloud endpoint, no app code changes).
5. `python training/evaluate.py --mode retrieval --isolated` and
   `--mode model --data <holdout.jsonl>` → before/after numbers for the pitch.

Full dataset list with licences, provenance rules, Colab setup and honest-claim
guidance: **[docs/INDIA_FIRST.md](docs/INDIA_FIRST.md)**. Competition compliance
mapping, the one-page report draft and the 5–7 minute video script:
**[docs/COMPETITION.md](docs/COMPETITION.md)**. No dataset files, adapters or
weights are committed (`training/output/`, `*.gguf`, `data/exports/` ignored).

---

## Languages

13 languages out of the box: **English, தமிழ் (Tamil), हिन्दी (Hindi), తెలుగు (Telugu), ಕನ್ನಡ (Kannada), മലയാളം (Malayalam), বাংলা (Bengali), मराठी (Marathi), ગુજરાતી (Gujarati), ਪੰਜਾਬੀ (Punjabi), ଓଡ଼ିଆ (Odia), অসমীয়া (Assamese), اردو (Urdu)**.

Localization is data-driven: `static/locales/languages.json` (registry) + `static/locales/<code>.json` (253 flat keys, parity enforced by tests). **Adding a language = one registry entry + one JSON file.** Missing keys fall back to English. Switching language instantly relocalises every label, button, placeholder, aria-label, status stamp, confidence meter and visible AI output. `i18n.language_instruction()` tells local Qwen which script to write in; Urdu switches the layout to RTL.

---

## What's inside

| Workspace | What it does |
| --- | --- |
| **01 · Decode Phrase** | Type a repeated phrase or tap one of the 4 demo sticky notes. Ranked vector memories supply a calm response, likely meaning, sensory triggers and a confidence meter; **Why this answer?** shows the top matches with similarity/priority, **Read aloud** speaks the script with the device's own voice, and local Qwen may add an explanation on low-confidence queries (screened for safe wording). |
| **02 · Routine-Change Story Card** | Describe a sudden change (or use a quick-fill) to generate a personalised 4-step visual story. Includes a **live HTML5 doodle canvas** (charcoal, sage, terracotta, mustard, eraser, brush size, Clear, Save PNG), a quick drawer accessible from any tab, and Print / Save Card. Comfort items and triggers come from the vector store. |
| **03 · Private Child Profile** | A projection of vector-store records: child details, echolalia/idiolect dictionary, sensory triggers + calm strategies, comforting items/routines. Edits index new `caregiver_verified` records; **View vector records** shows the store projection. |

**Pre-seeded sample profile:** Aarav ("Aaru"), age 9 — 8 Tamil/English echolalia phrases (*"Fan off, spider coming"*, *"Red car go bye-bye"*, *"Amma bus yellow"*, …), 4 sensory triggers and 4 comforting items/routines, imported once as `seed` records.

### First-launch onboarding & care mode
- **Step 1** — music-app-style language picker with search; picking a card previews the whole sheet in that language immediately.
- **Step 2** — **One child** (parent/home) or **Multiple children** (childcare centre, group home, classroom).
- In multi mode a **profile switcher bar** appears: select a child, **+ Add child**, **Delete child**, plus per-child management inside **⚙ Setup & preferences**. Each child's records are scoped by `child_id`; shared records (`child_id: ""`) apply to everyone.
- Preferences live in `localStorage` and in the vector store's `state` table.

---

## Inclusive & transparent by design

| Feature | Why it matters |
|---|---|
| **Why this answer?** disclosure | Shows the top 3 ranked vector records, their source badge, similarity and source priority — no black-box answer |
| **Caregiver-safe wording guardrail** (`safety.py`) | Screens local-Qwen meaning/story text for clinical, diagnostic or behaviour-shaming wording; unsafe text is replaced with store/template wording and the UI says so |
| **Read aloud** | Browser `speechSynthesis` speaks the calm script with the right Indic language tag — no cloud TTS, no extra download |
| **Text size** (A / A+ / A++) | One root font-size preference on the device, saved with the other local settings |
| Keyboard & screen readers | Skip link, visible dashed focus rings, `aria-live` confidence value, labelled controls, Escape closes every sheet |
| Reduced motion & print | `prefers-reduced-motion` support and a clean print/save-card stylesheet |
| Mobile & RTL | Sticky rail, single-column cards, 38px+ tap targets on small screens, full Urdu RTL mirroring |

---

## Verify in 60 seconds

```bash
make check     # 26 offline tests + JS/Python syntax + isolated retrieval evaluation
make run       # http://localhost:5000
# in a second terminal, while the app is running:
make ui        # 24 jsdom browser-level assertions, no browser/GPU needed
```

`make check` uses a throwaway vector store, so it never touches caregiver data.
A ready-to-use GitHub Actions config is at [`docs/ci.yml.example`](docs/ci.yml.example): copy it to `.github/workflows/ci.yml` to run the same checks plus `make ui` on every push. (The Arena GitHub App used for this session cannot push workflow files itself.) Full numbers,
methodology and honest limits: **[docs/RESULTS.md](docs/RESULTS.md)**.
Competition compliance, report draft and video script:
**[docs/COMPETITION.md](docs/COMPETITION.md)**.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/memory` | Store stats, source priorities, low-confidence threshold |
| `GET\|PUT /api/settings` | Preferences: `language`, `care_mode`, `active_profile_id`, `engine`, `theme`, `onboarded`, `text_scale` |
| `GET /api/i18n?language=<code>` | Language registry + merged string bundle |
| `GET\|POST /api/profiles`, `PUT /api/profiles/active`, `DELETE /api/profiles/<id>` | Child profile management |
| `GET /api/status?engine=ollama\|lmstudio` | Health-check of the local model server; `&probe=1` also runs one tiny generation to prove the model actually works (returns `probe.ok` / `probe.detail`) |
| `POST /api/decode` | `{phrase, context[], language, engine}` → `calm_response`, `matched_triggers`, `confidence_score`, `source_type`, `matches`, `safety`, `meaning_source`, meaning/stamp |
| `POST /api/feedback` | `{communication_cue, context, calm_response, matched_triggers?, replaces?}` → writes a `caregiver_verified` record, returns updated confidence |
| `POST /api/story` | `{change, language, engine}` → 4-step visual story board + `safety` report, `model_error`, `fallback_note` |
| `GET\|POST\|PUT\|DELETE /api/profile` | Notebook projection of the active child's vector records (no runtime JSON files) |

### Environment overrides (optional)
- `OLLAMA_HOST` (default `http://localhost:11434`), `OLLAMA_MODEL` (`qwen2.5:7b`)
- `LM_STUDIO_HOST` (default `http://localhost:1234`), `PORT` (default `5000`)
- `SLS_VECTOR_DIR` (default `data/vector_store`)

---

## Privacy by design

- The only network calls the app makes are to `localhost:11434` (Ollama) or `localhost:1234` (LM Studio); YouTube access exists only in the manual ingestion CLI.
- Child data never leaves the device; all memories, settings and profiles live in the local FAISS/SQLite store.
- `data/child_profile.json` is a **synthetic** demo profile, not real patient data. Any AIKosh dataset used for enrichment is public/open and downloaded manually; its licence and source URL are recorded in `docs/INDIA_FIRST.md`.
- Fine-tuning (QLoRA) is an optional GPU/Colab step, never part of a request. The trained artefact is an adapter on an existing open-weight model, not a model trained from scratch.
- Frontend assets are bundled locally — the app renders identically with the Wi-Fi off. Read-aloud uses the browser/device voices, not a cloud TTS endpoint.
- Toggle **Dark Slate Sketchbook** mode in the header for a chalk-on-board feel, or switch any of the 13 languages from the header picker.
- The confidence score is a transparent ranking heuristic (not a clinical probability); `safety.py` is a deterministic wording guardrail, not a medical certification.
