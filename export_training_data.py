"""Manual export of vector-store memories to JSON/JSONL for Unsloth/QLoRA.

Strictly a CLI command. The app never writes or reads JSONL at runtime; the
single source of truth stays the FAISS vector store.

Usage:
    python export_training_data.py --out data/exports/training.jsonl
    python export_training_data.py --out data/exports/training.json --format json
    python export_training_data.py --out verified.jsonl --source-type caregiver_verified
    python export_training_data.py --out chat.jsonl --style chat
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import memory
import vector_store as vs

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "data" / "exports" / "training.jsonl"

INSTRUCTION = ("You are a calm, neurodiversity-affirming communication co-pilot. "
               "Given the context and the child's communication cue, reply with one short, "
               "literal, warm sentence a caregiver can say aloud.")


def to_example(record: Dict[str, Any], style: str, include_metadata: bool) -> Dict[str, Any]:
    cue = record["communication_cue"]
    context = record["context"]
    response = record["calm_response"]
    if style == "chat":
        example: Dict[str, Any] = {"messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": f"Context: {context}\nCommunication cue: {cue}"},
            {"role": "assistant", "content": response},
        ]}
    else:
        example = {"instruction": INSTRUCTION,
                   "input": f"Context: {context}\nCommunication cue: {cue}",
                   "output": response}
    if include_metadata:
        example["metadata"] = {
            "id": record["id"], "source_type": record["source_type"], "kind": record["kind"],
            "language": record["language"], "child_id": record["child_id"],
            "origin": record["origin"], "created_at": record["created_at"],
        }
    return example


def export(out_path: Path, fmt: str = "jsonl", style: str = "instruction",
           source_type: str = "", include_metadata: bool = True) -> Dict[str, Any]:
    vs.init()
    records = [r for r in vs.all_records() if r["calm_response"]]
    if source_type:
        if source_type not in vs.SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {vs.SOURCE_TYPES}")
        records = [r for r in records if r["source_type"] == source_type]
    examples = [to_example(record, style, include_metadata) for record in records]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        out_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        out_path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples), encoding="utf-8")
    return {"out": str(out_path), "format": fmt, "style": style, "examples": len(examples),
            "source_type": source_type or "all"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual JSON/JSONL export for Unsloth/QLoRA fine-tuning")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output file (.jsonl or .json)")
    parser.add_argument("--format", default="", choices=("", "jsonl", "json"), help="Inferred from --out when blank")
    parser.add_argument("--style", default="instruction", choices=("instruction", "chat"))
    parser.add_argument("--source-type", default="", choices=("", *vs.SOURCE_TYPES))
    parser.add_argument("--no-metadata", action="store_true")
    args = parser.parse_args()
    fmt = args.format or ("json" if args.out.endswith(".json") else "jsonl")
    result = export(Path(args.out).resolve(), fmt, args.style, args.source_type, not args.no_metadata)
    print(f"Exported {result['examples']} {result['style']} examples ({result['source_type']}) to {result['out']}")
    print(f"Vector store (unchanged): {memory.stats()['total']} records {memory.stats()['by_source_type']}")


if __name__ == "__main__":
    main()
