"""Colab / GPU-only QLoRA fine-tuning for SabkeLiyeSaathi.

This is the "custom model update" path. It takes open datasets that YOU
downloaded (AIKosh / IndiaAI India-First datasets) plus the JSONL exported by
``export_training_data.py``, and produces a LoRA adapter + a GGUF that LM
Studio can load locally. Nothing here runs inside the Flask app; training needs
an NVIDIA GPU (free Colab T4 works) and is never required for the app to run.

Typical Colab flow:
    !pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
    !pip install --no-deps trl peft accelerate bitsandbytes xformers
    !python train_lora.py --data caregiving.jsonl --data indic_instruct.jsonl \
        --base-model unsloth/Qwen2.5-1.5B-Instruct --gguf --max-steps 120

Then copy output/gguf/*.gguf into LM Studio's models folder, start its local
server on port 1234 and choose "LM Studio" in the app header.

    python train_lora.py --data data/exports/indic_mix.jsonl --dry-run
validates the data conversion without torch/Unsloth installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

INSTRUCTION = (
    "You are a calm, neurodiversity-affirming communication co-pilot. "
    "Given the context and the child's communication cue, reply with one short, "
    "literal, warm sentence a caregiver can say aloud."
)
# AIKosh / BHASHINI parallel corpora (VIDYAAPATI, ISHAAN, Garo-English, ...)
# are sentence-aligned translation pairs. They are legitimate *language
# adaptation* data for a small Indic QLoRA run, but they are NOT caregiver
# cue/response records and must never be imported into the vector store.
PAIR_SRC_KEYS = ("source", "src", "source_text", "source_sentence", "source_sent", "sentence1")
PAIR_TGT_KEYS = ("target", "tgt", "target_text", "target_sentence", "target_sent", "translation", "sentence2")
TRANSLATION_SYSTEM = (
    "You translate accurately between Indian languages. Reply only with the "
    "translation, preserving the meaning, names and script."
)
TRANSLATION_INSTRUCTION = "Translate this sentence into the target Indian language. Reply only with the translation."
DEFAULT_BASE = "unsloth/Qwen2.5-1.5B-Instruct"
DEFAULT_OUT = Path(__file__).resolve().parent / "output" / "sls-indic-lora"


def clean(value: Any, limit: int = 4000) -> str:
    if value is None or isinstance(value, (list, dict)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:limit]


def read_rows(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            return [dict(r) for r in csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ",")]
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        for line in text.splitlines():
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
        return rows
    value = json.loads(text)
    if isinstance(value, list):
        return [r for r in value if isinstance(r, dict)]
    if isinstance(value, dict):
        for key in ("data", "records", "examples", "rows", "train"):
            if isinstance(value.get(key), list):
                return [r for r in value[key] if isinstance(r, dict)]
    return []


def _column(row: Dict[str, Any], override: str, keys: tuple) -> str:
    if override:
        return clean(row.get(override))
    lowered = {str(k).lower(): v for k, v in row.items()}
    for key in keys:
        if lowered.get(key):
            return clean(lowered[key])
    return ""


def messages_for(row: Dict[str, Any], system: str, src_col: str = "", tgt_col: str = "") -> List[Dict[str, str]]:
    """Normalise instruction / chat / generic Indic / parallel-corpus rows."""
    src = _column(row, src_col, PAIR_SRC_KEYS)
    tgt = _column(row, tgt_col, PAIR_TGT_KEYS)
    if src and tgt:
        # Kept under a distinct system prompt so training never confuses a
        # translation pair with a caregiver cue -> calm_response example.
        return [{"role": "system", "content": TRANSLATION_SYSTEM},
                {"role": "user", "content": f"{TRANSLATION_INSTRUCTION}\n\n{src}"},
                {"role": "assistant", "content": tgt}]
    if isinstance(row.get("messages"), list) and row["messages"]:
        return [{"role": clean(m.get("role"), 40).lower(), "content": clean(m.get("content"), 4000)}
                for m in row["messages"] if isinstance(m, dict) and clean(m.get("content"))]
    instruction = clean(row.get("instruction") or row.get("prompt") or row.get("query") or row.get("input"))
    context = clean(row.get("input") or row.get("context") or "")
    output = clean(row.get("output") or row.get("response") or row.get("answer") or row.get("completion"))
    if not instruction or not output:
        return []
    # Our caregiver exports use instruction + input; generic Indic datasets use
    # instruction as the user turn, so keep that distinction.
    if row.get("instruction") and row.get("input") and "Communication cue:" in context:
        user = f"Context: {context.split('Communication cue:')[0].replace('Context:', '').strip()}\nCommunication cue: {context.split('Communication cue:')[-1].strip()}"
    elif context and context != instruction:
        user = f"{instruction}\n\n{context}"
    else:
        user = instruction
    return [{"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": output}]


def load_examples(paths: List[str], system: str, max_examples: int, min_chars: int,
                  src_col: str = "", tgt_col: str = "") -> List[List[Dict[str, str]]]:
    examples: List[List[Dict[str, str]]] = []
    seen = set()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = read_rows(path)
        count = 0
        for row in rows:
            messages = messages_for(row, system, src_col, tgt_col)
            if not messages or messages[-1]["role"] != "assistant":
                continue
            answer = messages[-1]["content"]
            if len(answer) < min_chars:
                continue
            key = (messages[-2]["content"], answer)
            if key in seen:
                continue
            seen.add(key)
            examples.append(messages)
            count += 1
        print(f"{path.name}: {len(rows)} rows -> {count} training examples")
    if max_examples > 0:
        examples = examples[:max_examples]
    return examples


def build_trainer(args: argparse.Namespace, examples: List[List[Dict[str, str]]]):
    """Import GPU-only libraries lazily so --dry-run works anywhere."""
    try:
        from unsloth import FastLanguageModel
        from datasets import Dataset
        import torch
    except ImportError as exc:
        raise SystemExit(
            "Training needs a GPU environment with unsloth/torch/datasets installed. "
            "See training/requirements.txt and docs/INDIA_FIRST.md. " + str(exc)
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
        use_gradient_checkpointing="unsloth_8bit", random_state=args.seed,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
             for m in examples]
    dataset = Dataset.from_list([{"text": text} for text in texts])
    print(f"Formatted {len(texts)} prompts. Sample:\n{texts[0][:700]}")
    try:
        from trl import SFTConfig, SFTTrainer  # TRL >= 0.12
        config_class = SFTConfig
    except ImportError:  # older TRL
        from transformers import TrainingArguments as config_class
        from trl import SFTTrainer
    config = config_class(
        output_dir=str(args.out / "checkpoints"),
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=5,
        max_steps=args.max_steps,
        num_train_epochs=args.epochs if args.max_steps <= 0 else 1,
        learning_rate=args.lr,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=args.seed,
        report_to="none",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
    )
    try:
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=config)
    except TypeError:  # older TRL uses tokenizer=
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset, args=config)
    return model, tokenizer, trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune an open LLM on caregiver + India-First data")
    parser.add_argument("--data", nargs="+", action="append", required=True,
                        help="JSON/JSONL/CSV dataset files (repeatable)")
    parser.add_argument("--base-model", default=DEFAULT_BASE, help="Open-weight base model (Unsloth HF id)")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--system", default=INSTRUCTION, help="System prompt for instruction-style rows")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs with a fixed step count (Colab smoke test: 60)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--max-examples", type=int, default=0, help="Cap examples (0 = all)")
    parser.add_argument("--min-chars", type=int, default=12, help="Skip very short answers")
    parser.add_argument("--src-col", default="", help="Parallel corpus source-sentence column (auto-detected if blank)")
    parser.add_argument("--tgt-col", default="", help="Parallel corpus target-sentence column (auto-detected if blank)")
    parser.add_argument("--gguf", action="store_true", help="Also export a q4_k_m GGUF for LM Studio")
    parser.add_argument("--merge", action="store_true", help="Also save a merged 16-bit model")
    parser.add_argument("--dry-run", action="store_true", help="Validate data conversion without GPU imports")
    args = parser.parse_args()
    args.out = Path(args.out).expanduser().resolve()

    paths = [path for group in args.data for path in group]
    examples = load_examples(paths, args.system, args.max_examples, args.min_chars, args.src_col, args.tgt_col)
    if not examples:
        parser.error("No usable examples. Files must have instruction/input/output, messages, or cue/response columns.")
    print(f"Total: {len(examples)} unique examples; languages are preserved as-is (no translation).")
    print("Licence check: record each dataset's AIKosh licence/URL in docs/INDIA_FIRST.md before submitting.")
    if args.dry_run:
        print("Dry-run sample messages:", json.dumps(examples[0], ensure_ascii=False)[:800])
        return

    model, tokenizer, trainer = build_trainer(args, examples)
    stats = trainer.train()
    print("Training metrics:", stats.metrics)

    lora_dir = args.out / "lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"LoRA adapter saved to {lora_dir}")
    if args.merge:
        merged = args.out / "merged_16bit"
        model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
        print(f"Merged 16-bit model saved to {merged}")
    if args.gguf:
        gguf_dir = args.out / "gguf"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method="q4_k_m")
        print(f"GGUF saved to {gguf_dir} — import it in LM Studio, start the server on port 1234")
    print("Evaluate: python training/evaluate.py --mode retrieval --isolated")


if __name__ == "__main__":
    main()
