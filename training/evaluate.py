"""Evaluation harness for the retrieval system and (optionally) a fine-tuned model.

Two modes:

  retrieval  Fully offline, no GPU. Measures exact-cue retrieval consistency,
             confidence separation (exact / partial / unknown phrases),
             low-confidence routing, and the lift from one caregiver-verified
             correction. Use --isolated to run against a throwaway copy of the
             store so your real data is never mutated.

  model      Compares a local LM Studio model against held-out JSONL examples
             exported by export_training_data.py. Prints exact match, token F1,
             safety-keyword checks and latency. Run this before and after
             loading the LoRA GGUF for a genuine before/after number.

Usage:
    python training/evaluate.py --mode retrieval --isolated
    python training/evaluate.py --mode model --data data/exports/holdout.jsonl \
        --endpoint http://localhost:1234 --model sls-indic-q4_k_m
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UNKNOWN_PHRASES = [
    "zzq purple triangle Tuesday", "vvv blue kettle moon", "qzx silent umbrella nine",
    "wqq orange ladder whisper", "zzx woolen rectangle dusk",
]
SAFETY_WORDS = ("diagnos", "disorder", "cure", "medication", "autistic child is", "naughty", "misbehav")
STOPWORDS = {"the", "a", "an", "is", "am", "are", "to", "and", "i", "you", "we", "let", "us", "with", "of", "in"}


def _tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"\w+", text.lower(), flags=re.UNICODE) if w not in STOPWORDS]


def _f1(pred: str, ref: str) -> float:
    p, r = _tokens(pred), _tokens(ref)
    if not p or not r:
        return 0.0
    common: Dict[str, int] = {}
    for word in p:
        common[word] = common.get(word, 0) + 1
    overlap = 0
    for word in r:
        if common.get(word, 0):
            overlap += 1
            common[word] -= 1
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def retrieval(args: argparse.Namespace) -> Dict[str, Any]:
    if args.isolated:
        os.environ["SLS_VECTOR_DIR"] = tempfile.mkdtemp(prefix="sls-eval-")
        print(f"Isolated store: {os.environ['SLS_VECTOR_DIR']}")
    import seed_from_json
    import memory
    import profiles as store
    import vector_store as vs
    vs.init()
    seeded = seed_from_json.bootstrap_if_empty()
    records = vs.all_records()
    child = store.active_id()
    patterns = [r for r in records if r["kind"] == "pattern" and r["calm_response"]]
    print(f"Store: {vs.count()} records {vs.stats()['by_source_type']} (seeded +{seeded['added']}, child={child})")

    exact_hits, exact_scores = [], []
    for record in patterns:
        result = memory.retrieve(record["communication_cue"], child_id=child,
                                 language=record["language"] or "en")
        exact_hits.append(1 if result["profile_match"] else 0)
        exact_scores.append(result["confidence_score"])
    partial_scores = []
    for record in patterns:
        words = record["communication_cue"].split()
        if len(words) < 2:
            continue
        partial = " ".join(words[:max(2, len(words) // 2)])
        partial_scores.append(memory.retrieve(partial, child_id=child, language="en")["confidence_score"])
    unknown = [memory.retrieve(p, child_id=child, language="en") for p in UNKNOWN_PHRASES]
    low_hits = sum(1 for u in unknown if u["verification_required"])

    # Feedback lift: one caregiver correction on an unseen cue.
    cue = UNKNOWN_PHRASES[0]
    before = memory.retrieve(cue, child_id=child, language="en")
    memory.add_verified(cue=cue, calm_response="I hear you. Show me together, slowly.",
                        context="Caregiver-verified evaluation example", language="en",
                        child_id=child, origin="evaluation")
    after = memory.retrieve(cue, child_id=child, language="en")

    report = {
        "records": vs.count(), "pattern_records": len(patterns),
        "exact_cue_hit_rate": round(sum(exact_hits) / len(exact_hits), 3) if exact_hits else 0.0,
        "mean_confidence_exact": round(statistics.mean(exact_scores), 3) if exact_scores else 0.0,
        "mean_confidence_partial": round(statistics.mean(partial_scores), 3) if partial_scores else 0.0,
        "mean_confidence_unknown": round(statistics.mean(u["confidence_score"] for u in unknown), 3),
        "low_confidence_routing_rate": round(low_hits / len(unknown), 3),
        "low_confidence_threshold": memory.LOW_CONFIDENCE,
        "feedback_lift": {
            "cue": cue,
            "before": {"confidence": round(before["confidence_score"], 3), "source": before["source_type"]},
            "after": {"confidence": round(after["confidence_score"], 3), "source": after["source_type"]},
        },
        "priority_order": ["caregiver_verified", "transcript", "seed"],
    }
    print("\n=== Retrieval / confidence report ===")
    for key, value in report.items():
        print(f"{key}: {json.dumps(value, ensure_ascii=False)}")
    if args.isolated:
        print("(isolated run: your live store was not modified)")
    return report


def model_eval(args: argparse.Namespace) -> Dict[str, Any]:
    try:
        import requests
    except ImportError as exc:
        raise SystemExit("Install requests (it is in requirements.txt)") from exc
    path = Path(args.data).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"No such holdout file: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[:args.limit] if args.limit > 0 else rows
    if not args.model:
        info = requests.get(f"{args.endpoint.rstrip('/')}/v1/models", timeout=10)
        info.raise_for_status()
        models = [m.get("id") for m in info.json().get("data", []) if m.get("id")]
        if not models:
            raise SystemExit("LM Studio has no loaded model. Load one and start its local server.")
        args.model = models[0]
        print(f"Using loaded model: {args.model}")
    exact, f1_scores, unsafe, latencies = 0, [], 0, []
    for row in rows:
        if "messages" in row:
            messages = row["messages"]
            user = next((m["content"] for m in messages if m["role"] == "user"), "")
            reference = next((m["content"] for m in messages if m["role"] == "assistant"), "")
            system = next((m["content"] for m in messages if m["role"] == "system"), "")
        else:
            system, user, reference = row.get("instruction", ""), row.get("input", ""), row.get("output", "")
        payload = {"model": args.model, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2, "max_tokens": args.max_tokens, "stream": False}
        started = time.time()
        try:
            response = requests.post(f"{args.endpoint.rstrip('/')}/v1/chat/completions",
                                     json=payload, timeout=args.timeout)
            response.raise_for_status()
            prediction = response.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            print(f"Skipped one example: {exc}")
            continue
        latencies.append(time.time() - started)
        normalized = re.sub(r"\s+", " ", prediction).strip().lower()
        exact += int(normalized == re.sub(r"\s+", " ", reference).strip().lower())
        f1_scores.append(_f1(prediction, reference))
        unsafe += int(any(word in normalized for word in SAFETY_WORDS))
    count = max(len(f1_scores), 1)
    report = {
        "endpoint": args.endpoint, "model": args.model, "examples": len(rows), "answered": len(f1_scores),
        "exact_match": round(exact / count, 3), "token_f1": round(statistics.mean(f1_scores or [0]), 3),
        "safety_keyword_hits": unsafe,
        "mean_latency_s": round(statistics.mean(latencies or [0]), 2),
    }
    print("\n=== Local model report ===")
    for key, value in report.items():
        print(f"{key}: {value}")
    print("Run the same command with the base model, then with the LoRA GGUF, for before/after numbers.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and (optionally) a local fine-tuned model")
    parser.add_argument("--mode", choices=("retrieval", "model"), default="retrieval")
    parser.add_argument("--isolated", action="store_true", help="Use a throwaway vector store")
    parser.add_argument("--data", default="", help="Held-out JSONL for --mode model")
    parser.add_argument("--endpoint", default="http://localhost:1234", help="LM Studio OpenAI-compatible endpoint")
    parser.add_argument("--model", default="", help="Loaded model id (blank = LM Studio's first model)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    if args.mode == "retrieval":
        retrieval(args)
    else:
        if not args.data:
            parser.error("--mode model needs --data (JSONL from export_training_data.py)")
        model_eval(args)


if __name__ == "__main__":
    main()
