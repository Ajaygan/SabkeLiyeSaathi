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

---

## What's inside

| Workspace | What it does |
| --- | --- |
| **01 · Decode Phrase** | Type a repeated phrase or tap one of the 4 demo sticky notes. Local Qwen explains the likely meaning, stamps `HIGH` / `MEDIUM` / `UNSURE`, writes a literal calm-response script with a Copy button, and cross-checks sensory triggers from the child's profile. |
| **02 · Routine-Change Story Card** | Describe a sudden change (or use a quick-fill) to generate a personalised 4-step visual story (*What changed → What we will do → How to stay calm → What happens next*). Includes a **live HTML5 doodle canvas** (charcoal, sage, terracotta, mustard, eraser, brush size, Clear, Save PNG), a quick drawer accessible from any tab, and Print / Save Card. |
| **03 · Private Child Profile** | Editable local JSON notebook (`data/child_profile.json`) with child details, an echolalia/idiolect dictionary, sensory triggers + calm strategies, and comforting items/routines. **View Raw Local JSON** lets you watch the on-device file update in real time. |

**Pre-seeded sample profile:** Aarav ("Aaru"), age 9 — 8 Tamil/English echolalia phrases (*"Fan off, spider coming"*, *"Red car go bye-bye"*, *"Amma bus yellow"*, …), 4 sensory triggers with calm strategies, and 4 comforting items/routines.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/status?engine=ollama\|lmstudio` | Health-check of the local model server; returns ready state, model name and setup command |
| `POST /api/decode` | `{phrase, context[], language: "en"\|"ta", engine}` → structured meaning, confidence, script, matched triggers |
| `POST /api/story` | `{change, language, engine}` → 4-step visual story board |
| `GET /api/profile` | Read `data/child_profile.json` |
| `POST /api/profile` | Add item: `{section, item}` (`dictionary`, `triggers`, `comforts`) or replace full profile |
| `PUT /api/profile` | Update `{child}` or `{section, id, item}` |
| `DELETE /api/profile` | Delete `{section, id}` |

All LLM responses are parsed by a tolerant JSON extractor (handles markdown fences, surrounding prose and trailing commas), and every workspace has a graceful on-device notebook fallback if the local model is not running yet.

### Environment overrides (optional)
- `OLLAMA_HOST` (default `http://localhost:11434`)
- `OLLAMA_MODEL` (default `qwen2.5:7b`)
- `LM_STUDIO_HOST` (default `http://localhost:1234`)
- `PORT` (default `5000`)

---

## Privacy by design

- The only network calls the backend makes are to `localhost:11434` (Ollama) or `localhost:1234` (LM Studio).
- Child data never leaves the device; it is stored in `data/child_profile.json` with atomic writes.
- Frontend assets are bundled locally — the app renders identically with the Wi-Fi off.
- Toggle **Dark Slate Sketchbook** mode in the header for a chalk-on-board feel, or **English | Tamil** for bilingual responses.
