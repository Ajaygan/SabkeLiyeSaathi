# Competition compliance & pitch kit

Sources: [official challenge site](https://unleashllm.in/) (Edition 3 rules,
tracks, submissions, timeline) and the
[AIKosh catalogue](https://aikosh.indiaai.gov.in/home/datasets). Checked
2026-12-30. Prototype Build phase: **Dec 24, 2026 – Jan 9, 2027** (video pitch).

## 1. Are we compliant?

| Rule / criterion | Official wording (paraphrased) | Our status |
|---|---|---|
| Open-source LLM (mandatory) | Projects must use open-source LLMs, as "main hero" or "sidekick"; no LLM → not considered | ✅ Qwen 2.5 (Apache-2.0 open weights) locally via Ollama / LM Studio; `OLLAMA_MODEL` or LM Studio model can be swapped to Llama for ecosystem alignment |
| Custom / trained model | **Not a rule.** Fine-tuning appears in the optional 45h Advanced Future Skills Prime skilling course, alongside RAG | ⚠️ No weights trained by default. Optional QLoRA path in `docs/INDIA_FIRST.md`; never claim "trained from scratch" |
| Responsible AI (scored) | fairness, transparency, data privacy, safety | ✅ offline, no cloud/telemetry, on-device data; confidence meter + source badge + **Why this answer?** match disclosure = transparency; `safety.py` screens local-Qwen wording for clinical / judgemental terms and says when it filtered; literal calm scripts instead of diagnosis |
| Inclusive Health (T01) | LLM-driven healthcare for diverse populations, patient engagement, multilingual resources for health workers | ✅ caregiver co-pilot for autism / Down syndrome, 13 Indian languages, Urdu RTL, visual 4-step story cards |
| India-First Dataset Track (optional) | Curated Indian open datasets via AIKosh / IndiaAI | ✅ adapter + reproducible pipeline in `docs/INDIA_FIRST.md`; list actual datasets/URLs/licences used |
| Idea submission | team, title, 100-word description, one-page PDF | 📝 draft below |
| Prototype submission | 5–7 min MP4/MOV ≤100 MB, linked to Team ID, 5 required sections | 📝 script below |
| Open-source repo | Public GitHub, working code | ✅ [Ajaygan/SabkeLiyeSaathi](https://github.com/Ajaygan/SabkeLiyeSaathi), MIT-style LICENSE, reproducible README |
| Ease of use & inclusivity | UI judged for accessibility and inclusiveness | ✅ 13 languages + Urdu RTL, two-step onboarding, skip link, focus rings, `aria-live`, text-size control, browser read-aloud, reduced motion, mobile layout, print-ready story card |
| Technical rigour | jury scrutinises the prototype and code | ✅ 26 offline regression tests + 24 jsdom UI assertions, `make check` / `make ui`, GitHub Actions config in [`ci.yml.example`](ci.yml.example), `training/evaluate.py` harness, [`RESULTS.md`](RESULTS.md) with measured numbers |

**Verdict:** eligible and now measured. The remaining gap is presentation (the
video pitch) and, optionally, a GPU fine-tune — not compliance.

## 2. "Innovation & Utilization of Open LLMs" — the narrative

1. **Grounded, not generative guessing.** Every calm response, trigger and
   confidence comes from ranked matches in one local FAISS store; the LLM only
   adds an interpretation on low-confidence queries and is given retrieved
   records as grounding.
2. **Priority-weighted memory.** `caregiver_verified (1.0) > transcript (0.85) >
   seed (0.65)`; confidence blends similarity, top-3 agreement and source
   priority, with an explicit indicator instead of an opaque answer.
3. **Closed feedback loop.** Confidence < 0.60 or a "Refine Response" click saves
   the caregiver's own words straight into the vector store; the next identical
   query returns them at higher priority. The app gets more personal without a
   server, an account or a weight update.
4. **Inclusive by construction.** 13 Indian languages, script-aware prompts, RTL,
   offline embeddings that work for Indic scripts, and zero data leaving the
   device — privacy as a scored feature, not a footnote.
5. **Inclusive by construction.** Read-aloud in the caregiver's own language,
   adjustable text size, keyboard/screen-reader support, reduced motion, RTL,
   and a print-ready visual story card — accessibility for the people who
   actually use it, not a checklist afterthought.
6. **India-First + custom model (optional).** AIKosh Indic datasets feed the same
   store and a QLoRA adapter; before/after numbers from `training/evaluate.py`.

## 3. One-page report draft (official structure)

**Title / team:** SabkeLiyeSaathi — Offline Communication Co-Pilot for Autism &
Down Syndrome · [team name]

**Problem (1–2 lines):** Caregivers of children with echolalia and idiolect lack
an offline, multilingual way to interpret repeated phrases and prepare for
routine changes; cloud AI tools cannot be used with sensitive child data.

**Solution (2–3 lines):** A local-first sketchbook app that decodes phrases
against a single private FAISS vector memory, shows a confidence meter, and
turns caregiver corrections into verified memories. Visual 4-step story cards
support routine changes; optional local Qwen adds phrasing.

**Tech stack + key features (3–4 bullets):**
- Flask + FAISS (IndexFlatIP, 384-dim offline Unicode n-gram embeddings) + SQLite
  metadata; Qwen 2.5 via Ollama / LM Studio; no cloud APIs.
- Priority-weighted retrieval, `confidence_score`, `matched_triggers`,
  `calm_response`; live `caregiver_verified` feedback.
- 13-language data-driven i18n (incl. Urdu RTL), one/multi-child profiles,
  onboarding, doodle canvas, print/save story cards.
- Transparency ("Why this answer?"), deterministic caregiver-safe wording guardrail, read-aloud, text-size control, keyboard/RTL/mobile support.
- India-First dataset adapter + QLoRA/GGUF pipeline + evaluation harness, 26 offline tests and CI; measured numbers in `docs/RESULTS.md`.

**Expected impact (1–2 lines):** Privacy-safe communication support for Indian
families, special educators and care centres in their own language, usable with
Wi-Fi turned off; the verified-memory loop makes it personalise over time.

**Brief on LLM usage:** Open-source Qwen 2.5 (main-hero generation for story
cards, sidekick interpretation on low-confidence decode), strictly grounded in
local vector memories; optional QLoRA adapter trained on AIKosh India-First
Indic datasets. All inference on-device.

## 4. Video pitch script (5–7 min, required sections)

| Time | Section | What to show |
|---|---|---|
| 0:00–0:45 | 01 Introduction | Problem, who Aaru's caregivers are, why cloud AI is unacceptable here |
| 0:45–2:30 | 02 Prototype demo | Onboarding → language switch (தமிழ்) → decode "Fan off, spider coming" (80% + seed badge) → **Why this answer?** + Read aloud → unknown phrase (0% + auto verify sheet) → save correction → same phrase again (100% caregiver-verified) → Story Card + doodle → Child Profile notebook |
| 2:30–3:45 | 03 Minor code & technical explanation | `vector_store.py` (one store, FAISS + SQLite), `memory.py` ranking formula, `embeddings.py` offline Indic embeddings, `safety.py` guardrail, `app.py` `/api/decode`, `/api/feedback`; show `/api/memory` JSON with priority order and `make check` (26 tests) |
| 3:45–5:15 | 04 Innovation & Utilization of Open LLMs | The 6 points in §2; show `training/evaluate.py --mode retrieval --isolated` numbers from `RESULTS.md`; if ready, show base vs LoRA GGUF numbers in LM Studio |
| 5:15–6:30 | 05 Future Scope | AIKosh India-First datasets, QLoRA path, multi-child care centres, voice input, more Indian languages; evaluation-first framing |

**Checklist:** 5–7 min · MP4/MOV ≤100 MB · linked to Team ID · one submission
per team · public repo link · mention the synthetic seed profile and dataset
licences.

## 5. Data provenance (put this in the report/README)

| Asset | Origin | Licence / note |
|---|---|---|
| `data/child_profile.json` | Synthetic Aarav/"Aaru" demo profile created for this project | Not real patient data; one-time seed input only |
| `data/vector_store/` | Local runtime records (seed, ingested, caregiver-verified) | Stays on device; gitignored |
| `data/exports/*.jsonl` | Manual `export_training_data.py` output | Derived from the local store + any AIKosh data you imported; inherit their terms |
| AIKosh datasets | Downloaded manually, never bundled | See `docs/INDIA_FIRST.md` licence table; CC BY / CC BY-SA / CC0 / CC BY-NC as listed |
| Base model | Qwen 2.5 (Apache-2.0) or Llama (community licence) | Verify the exact model card on Hugging Face / LM Studio |

Never describe the system as trained from scratch or as using real patient
records. Fine-tuning, if done, is a QLoRA adapter on an existing open-weight
base model — say exactly that.

## 6. What you still need to prepare (on your machine)

The code, tests, results, report draft and video script are already in the repo.
These are the **submission-side** items, in priority order, before Jan 9 2027:

1. **Pull the finished branch on your Windows machine and rehearse once.**
   ```bash
   cd ~/SabkeLiyeSaathi
   git fetch origin && git checkout arena/024ef377-sabkeliyesaathi && git pull
   .venv/Scripts/python.exe -m pip install -r requirements.txt
   .venv/Scripts/python.exe app.py
   ```
   In LM Studio: load a `qwen2.5` model → Developer → Local Server → Start
   Server (port 1234), then flip the header toggle to **LM Studio**. Confirm the
   stamp turns green and `http://localhost:5000` works with Wi-Fi off. No
   Ollama install needed. If a story falls back to the notebook while the stamp
   is green, click the stamp → **Check Now**: it runs a real local generation
   probe and shows the exact server error, so you never demo a false alarm.
2. **Register / confirm the team.** Up to 5 members, team name + Team ID,
   title and the 100-word idea description on the challenge portal. The video
   must be linked to this Team ID, one submission per team.
3. **Export the one-page report as PDF.** Use §3 above verbatim, fill in the
   team name/ID, export to PDF, and keep the five official headings. Mention
   that `data/child_profile.json` is synthetic and that Qwen 2.5 is the
   open-source LLM (Apache-2.0).
4. **Record the 5–7 min video** following §4's five required sections. OBS
   Studio or any screen recorder, 1080p MP4, **≤100 MB**, clear narration,
   rehearse the demo beats (80% seed badge → Why this answer? → 0% → verify →
   100% caregiver-verified → Story Card → Tamil switch) so nothing is fumbled.
   Browser read-aloud uses local OS voices; install an Indic voice in Windows
   first if you want to demo Tamil speech.
5. **Optional, only if time permits: India-First + QLoRA.** AIKosh Explorer
   registration (MeriPehchaan / DigiLocker PIN) can take time, so start early.
   Download one open dataset, record its exact name, URL, licence and download
   date in [`INDIA_FIRST.md`](INDIA_FIRST.md), then run `india_first.py --to
   vector --dry-run` before the real import. If the listing is a Bhashini
   parallel corpus (VIDYAAPATI / ISHAAN), feed it to the Colab notebook as
   language-adaptation data instead of the vector store. A Colab T4 run of
   [`training/train_colab.ipynb`](../training/train_colab.ipynb) (T4 GPU) plus
   base-vs-adapter `evaluate.py --mode model` numbers would strengthen §4
   "Innovation". **Do not claim a fine-tuned model
   in the report or video unless you actually have the GGUF and those numbers.**
6. **Repo finishing touches.** Merge this branch into `main` (open a PR), and
   from your own GitHub account copy `docs/ci.yml.example` to
   `.github/workflows/ci.yml` to enable CI — the Arena GitHub App cannot push
   workflow files. Repo is already public with a LICENSE.

No cloud service, API key, GPU or paid account is required for items 1–4.
