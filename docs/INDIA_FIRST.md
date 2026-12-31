# India-First datasets & a custom local model

This is the **optional** India-First Dataset Track plus a real, reproducible
QLoRA fine-tuning path. It is *not* needed for the app to run, and the app stays
100% offline at runtime: every dataset file is downloaded manually by you, and
training happens on your own GPU / Colab. Nothing in this document is bundled
into the repository — no dataset files, no model weights, no adapters.

---

## 1. Why this fits the challenge

The [Unleash LLM Innovation Challenge](https://unleashllm.in/) has a new
**India-First Dataset Track** "rewarding teams that build on curated Indian open
datasets (via AIKosh / IndiaAI), anchoring solutions in real Indian languages,
regional contexts and local use cases". The mandatory rule remains *use an
open-source LLM*; the scored pillars are fairness, transparency, data privacy
and safety. The prototype video pitch must explain **Innovation & Utilization of
Open LLMs** and **Future Scope**.

Our angle: use curated Indian-language data to (a) enrich the private,
on-device vector memory and (b) adapt a small open-weight LLM to Indic
caregiver communication — then measure the before/after difference. Privacy is
preserved because training data is public/open or exported from the caregiver's
own local store, and inference never leaves the device.

---

## 2. Candidate AIKosh datasets (verified listings, Dec 2026)

| Dataset | Why it fits | Licence on listing | Languages |
|---|---|---|---|
| [Large-Scale Multilingual Training Datasets for LLMs](https://aikosh.indiaai.gov.in/home/use-cases/details/building_the_open_training_foundation_for_indic_ai.html) (AI Kosh × Meta × Sarvam AI) | 12B synthetic Indic tokens, **14 structured datasets** for LLM training/fine-tuning; formal, code-mixed (Hinglish/Tanglish) and transliteration styles; instruction following, conversational AI, translation. Explicitly names **healthcare communication** as a target domain. Ships a fine-tuned 17B Llama-4 MoE + reproducible fine-tuning pipeline. | Check the live listing | bn, gu, hi, kn, ml, mr, or, pa, ta, te |
| [Eka-IndicMTEB](https://aikosh.indiaai.gov.in/home/datasets/details/ekaindicmteb.html) | 2,532 doctor-verified Indian multilingual medical-term queries; good for domain-vocabulary evaluation of our embeddings/retrieval. Healthcare sector. | CC BY-SA 4.0 | en, hi, bn, ta, te, kn, mr, ml |
| [Aksharantar](https://aikosh.indiaai.gov.in/home/datasets/details/aksharantar.html) | 26M transliteration pairs; helps with Roman-script/code-mixed cues ("Amma bus yellow"). | CC BY-SA 4.0 | 20+ Indic languages |
| [AI4Bharat IndicCorp v2](https://aikosh.indiaai.gov.in/home/datasets/details/ai4bharat_indiccorp_v2.html) | Large cleaned monolingual Indic text corpus; useful for language-adaptation experiments. | CC0 1.0 | 23 Indian languages |
| [VAANI](https://aikosh.indiaai.gov.in/home/datasets/details/vaani_multi_modal_multi_lingual_dataset.html) | Spontaneous speech + transcripts across 86 languages / 120 districts; relevant if a voice-input feature is added later. | CC BY 4.0 | 86 languages |
| [Bharat QA Dataset](https://launchbase.in/articles/how-to-use-aikosh) (catalogue note) | Small India-focused QA set; usable as an eval slice. | **CC BY-NC 4.0** — non-commercial only, check before using | — |

**Access & licence discipline:** AIKosh listings are *Open*, *Restricted* or
*Private*; browsing is free but detailed pages/downloads require an **Explorer**
account (MeriPehchaan / DigiLocker PIN). Visibility is not the same as licence —
some datasets are CC BY-NC or share-alike. Record the exact dataset name, URL,
licence and download date in this file before submitting, and follow the
attribution/share-alike terms. See the
[AIKosh usage guide](https://launchbase.in/articles/how-to-use-aikosh) and the
[dataset catalogue](https://aikosh.indiaai.gov.in/home/datasets).

> **Recommended starting point:** the Meta × Sarvam AI 14-dataset release. Ten
> of our 13 UI languages overlap exactly, it covers code-mixed caregiver-style
> phrasing, and it already publishes a fine-tuning pipeline we can mirror at a
> much smaller scale.

---

## 3. Path A — India-First data into the single vector store

No runtime JSON is involved. `india_first.py` is a one-off CLI importer, exactly
like `seed_from_json.py` and `ingest_transcripts.py`.

```bash
# 1. Register as Explorer on AIKosh, open the dataset page, check licence, download the file.
# 2. Convert it to cue/context/calm-response triples and index them in the SAME FAISS store:
python india_first.py --data ~/Downloads/indic-conversational-ta.jsonl \
    --slug meta-sarvam-indic-conversational --license "CC BY 4.0" \
    --source-url https://aikosh.indiaai.gov.in/home/datasets \
    --to vector --language ta --dry-run        # inspect first, then remove --dry-run

# Column overrides if the schema is unusual:
python india_first.py --data ~/Downloads/care_queries.csv \
    --cue-col query --context-col situation --response-col answer \
    --to vector --language hi
```

Records are tagged `source_type: "transcript"` and
`origin: "aikosh:<slug>|license=...|source=..."` — so attribution travels with
the record, and the priority order stays
`caregiver_verified > transcript > seed`. Retrieval, confidence and the
caregiver feedback loop immediately see them (the store's revision key keeps
the running server's index fresh).

Alternatively emit plain labelled blocks for the existing ingestion CLI:

```bash
python india_first.py --data ~/Downloads/dataset.jsonl --to blocks --out data/india_first
python ingest_transcripts.py --text data/india_first --no-llm --language ta
```

Both routes end in the same vector database. There is no second store.

---

## 4. Path B — custom model update (QLoRA)

`export_training_data.py` remains the **only** JSON/JSONL writer. Training data
is a mix of (1) caregiver-verified + seeded + India-First records exported from
the vector store and (2) the raw AIKosh instruction/chat files you downloaded.

**Fastest route:** open [`training/train_colab.ipynb`](../training/train_colab.ipynb) in Colab
(Runtime → T4 GPU). It installs Unsloth, lets you upload the downloaded AIKosh
file(s) plus your exported store data, validates the conversion with `--dry-run`,
trains, and downloads the GGUF. The cells below spell out the same steps
manually.

```bash
# 1. Export chat-style examples from the store (manual command)
python export_training_data.py --out data/exports/indic_mix.jsonl --style chat

# 2. Hold out a slice for before/after evaluation (any JSONL splitter works)
head -n 4 data/exports/indic_mix.jsonl > data/exports/holdout.jsonl

# 3. On a Colab T4 (or local NVIDIA GPU), install GPU deps then train:
#    !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
#    !pip install --no-deps trl peft accelerate bitsandbytes
python training/train_lora.py \
    --data data/exports/indic_mix.jsonl \
    --data ~/Downloads/indic-conversational-ta.jsonl \
    --base-model unsloth/Qwen2.5-1.5B-Instruct \
    --max-steps 120 --gguf
```

`train_lora.py` reads `instruction/input/output`, `messages`, or
cue/response-column CSV/JSON/JSONL, deduplicates, preserves Indic scripts as-is
(no translation), formats with the base model's chat template, and trains a
4-bit QLoRA adapter (`r=16`). It saves:

```
training/output/sls-indic-lora/lora/     LoRA adapter
training/output/sls-indic-lora/gguf/     q4_k_m GGUF (with --gguf)
training/output/sls-indic-lora/merged_16bit/  (with --merge)
```

**Serve it locally:** import the GGUF into LM Studio → Developer → Local Server
→ Start Server on port 1234 → choose **LM Studio** in the app header. No code
changes, no cloud endpoint. Optionally set `LM_STUDIO_HOST` if the port differs.
`python training/train_lora.py --data <file> --dry-run` validates the conversion
without a GPU.

---

## 5. Measure it (this is the part worth showing the jury)

```bash
# Offline retrieval metrics on a throwaway store (never mutates your real data):
python training/evaluate.py --mode retrieval --isolated

# Base model, then fine-tuned GGUF — same holdout, same command, two model ids:
python training/evaluate.py --mode model --data data/exports/holdout.jsonl \
    --endpoint http://localhost:1234 --model qwen2.5-1.5b-instruct
python training/evaluate.py --mode model --data data/exports/holdout.jsonl \
    --endpoint http://localhost:1234 --model sls-indic-q4_k_m
```

Retrieval mode reports exact-cue hit rate, confidence separation for
exact / partial / unknown phrases, low-confidence routing rate (threshold 0.60)
and the lift from one `caregiver_verified` correction. Model mode reports exact
match, token F1, safety-keyword hits and mean latency. Put the before/after
numbers in the one-page report and the video pitch.

---

## 6. Honest claims

- ✅ "We use an open-source LLM (Qwen 2.5 / Llama) locally, grounded in a single
  private FAISS vector memory, and adapt it with a QLoRA adapter trained on
  AIKosh India-First Indic datasets plus caregiver-verified corrections."
- ❌ "We trained a custom LLM from scratch" — false and unnecessary.
- ❌ "Real patient data" — `data/child_profile.json` is **synthetic**, and the
  store contains only local caregiver entries; AIKosh datasets are public/open.
- Fine-tuning is a **differentiator**, not a rule. If a GPU run isn't ready by
  the deadline, ship Path A + the evaluation numbers and present Path B as
  Future Scope with this reproducible pipeline.
