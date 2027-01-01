# Measured results

All numbers below are reproducible on a **fresh clone with no GPU, no local LLM
and no internet**. They were produced on 2026-12-31 with:

```bash
make check          # regression suite + syntax + isolated retrieval evaluation
```

The evaluation harness uses a throwaway vector store (`--isolated`), so these
runs never touch caregiver data.

## Automated regression suite

`python -m unittest discover -s tests -v` → **26 tests, 0 failures** in ~6 s
(16 core offline tests + 10 sandboxed LM Studio integration tests).

Covered: single-store bootstrap (16 seed records, no runtime JSON), priority
order `caregiver_verified > transcript > seed`, cross-process FAISS revision
sync, deterministic offline Indic embeddings, `/api/decode` contract,
low-confidence → verified feedback → improved re-decode, settings validation,
decode + story in all 13 languages, notebook CRUD through vector records,
profile CRUD + last-profile guard, `/api/status`, safety guardrail, export +
ingestion sharing one store, locale parity / HTML i18n keys, unique HTML ids and
JS references, AIKosh parallel corpora converted to language-adaptation chats
(never into caregiver memory).

`tests/test_lmstudio.py` runs an in-process OpenAI-compatible server that stands
in for LM Studio. It covers the failure modes where `/v1/models` is green but
generation is not: a loaded-Qwen preference, `/api/status?probe=1` generation
check, retrying another model id on "model not found", content-parts / `<think>`
tags / markdown fences, specific HTTP error messages, honest template-fallback
notes, and decode never claiming "local model offline" for a phrase that simply
has no stored pattern. No GPU, no real model and no network access are needed.

## Retrieval & confidence (isolated clean store, 16 seed records)

`python training/evaluate.py --mode retrieval --isolated`:

| Metric | Result |
|---|---|
| Exact-cue retrieval consistency | **1.000** (8/8 dictionary phrases) |
| Mean `confidence_score` — exact cue | **0.843** |
| Mean `confidence_score` — partial cue | **0.503** |
| Mean `confidence_score` — unknown phrase | **0.000** |
| Low-confidence routing rate (threshold 0.60) | **1.000** (5/5 unknown phrases) |
| Caregiver-feedback lift on one unseen cue | **0.000 → 1.000**, source becomes `caregiver_verified` |
| Record count after the single correction | 17 (16 seed + 1 verified) |

Interpretation: the confidence score separates known, partially known and
unseen phrases cleanly; every unseen phrase is routed to the caregiver
verification sheet; one correction is enough to make the same cue return the
caregiver's own words at full confidence. This is *retrieval consistency* on
stored records, not a claim of generalisation to unseen children — the held-out
model evaluation below is the place for that.

## Browser-level smoke test

`make ui` (with the app running) → **24 assertions, 0 failures, 0 console
errors** in jsdom. Covers the confidence meter, "Why this answer?" disclosure,
read-aloud toggle, auto verification sheet on low confidence, verified
correction re-decoding at 100%, text-size preference, dictionary search, and
Tamil relocalisation. The same checks are packaged in [`ci.yml.example`](ci.yml.example) for GitHub Actions.

## Priority-weighted retrieval (unit-tested)

With three overlapping records for the same cue, `memory.retrieve` returns
`caregiver_verified` first (confidence 1.0, response `VERIFIED ANSWER`), then
`transcript`, then `seed`. Formula:
`rank_score = similarity × (0.6 + 0.4 × source_priority)`.

## Model evaluation (requires your local LM Studio)

`python training/evaluate.py --mode model --data <holdout.jsonl>` reports exact
match, token F1, safety-keyword hits and mean latency against
`/v1/chat/completions`. Run it twice — once with the base model, once with the
QLoRA GGUF from `training/train_lora.py` — to produce honest before/after
numbers. **No fine-tuned model numbers are claimed here**, because training
requires a GPU/Colab and a dataset downloaded from AIKosh; see
[`INDIA_FIRST.md`](INDIA_FIRST.md).

## What is deliberately *not* claimed

- No model has been trained from scratch; the optional artefact is a LoRA
  adapter on an existing open-weight base model.
- No real patient data: `data/child_profile.json` is synthetic and the store
  contains only local caregiver entries.
- The confidence score is a transparent ranking heuristic, not a calibrated
  probability or a clinical instrument. `safety.py` is a deterministic wording
  guardrail, not a medical safety certification.
- These are offline single-device measurements, not a multi-user clinical study.
