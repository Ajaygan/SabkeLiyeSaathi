"""One-time importer: legacy JSON dataset -> the single FAISS vector store.

This is the ONLY place in the project that reads a behavioral-pattern JSON
dataset. Every imported record is tagged ``source_type: "seed"``. Once the
store has been seeded, the app never touches the JSON file again.

Usage:
    python seed_from_json.py                          # data/child_profile.json
    python seed_from_json.py --json my_dataset.json  # legacy or triple-shaped JSON
    python seed_from_json.py --reset                 # clear store, then import

The app calls bootstrap_if_empty() once at startup, so a fresh clone gets the
pre-seeded Aarav patterns without any manual step.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import i18n
import memory
import profiles as store
import vector_store as vs

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "data" / "child_profile.json"
DEFAULT_CHILD_ID = "aarav"
SEED_FLAG = "seeded_from_json"


def _short(text: str) -> str:
    return re.split(r"(?<=[.!?।])\s+", str(text))[0][:150]


def derive_calm_response(meaning: str, language: str = "en") -> str:
    """Literal calm sentence built from localised phrases (not a response array)."""
    return "".join([
        i18n.t(language, "backend.calm_think", meaning=_short(meaning)),
        i18n.t(language, "backend.calm_here"),
        i18n.t(language, "backend.calm_together"),
    ])


def legacy_records(data: Dict[str, Any], child_id: str, origin: str, language: str) -> List[Dict[str, Any]]:
    """Map the old {child, dictionary, triggers, comforts} shape to triples."""
    records: List[Dict[str, Any]] = []
    for entry in data.get("dictionary", []) or []:
        cue, meaning = str(entry.get("phrase", "")).strip(), str(entry.get("meaning", "")).strip()
        if not cue:
            continue
        records.append({
            "kind": "pattern", "communication_cue": cue, "context": meaning,
            "calm_response": str(entry.get("calm_response", "")).strip() or derive_calm_response(meaning, language),
            "triggers": entry.get("triggers") or [],
        })
    for entry in data.get("triggers", []) or []:
        name, strategy = str(entry.get("trigger", "")).strip(), str(entry.get("strategy", "")).strip()
        if not name:
            continue
        records.append({
            "kind": "trigger", "communication_cue": name,
            "context": str(entry.get("context", "") or "Sensory trigger"),
            "calm_response": strategy, "triggers": [{"trigger": name, "strategy": strategy}],
        })
    for entry in data.get("comforts", []) or []:
        item = str(entry.get("item", "")).strip()
        if not item:
            continue
        records.append({
            "kind": "comfort", "communication_cue": item,
            "context": str(entry.get("kind", "") or "Object"), "calm_response": "",
        })
    for record in records:
        record.update({"source_type": "seed", "child_id": child_id, "origin": origin, "language": language})
    return records


def triple_records(data: Any, child_id: str, origin: str, language: str) -> List[Dict[str, Any]]:
    """Generic list of {context, communication_cue, calm_response} records."""
    items = data.get("records", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("JSON must be a legacy profile object or a list of triples")
    records = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cue = str(item.get("communication_cue") or item.get("cue") or item.get("phrase") or "").strip()
        if not cue:
            continue
        records.append({
            "kind": item.get("kind") or "pattern",
            "communication_cue": cue,
            "context": str(item.get("context") or item.get("meaning") or ""),
            "calm_response": str(item.get("calm_response") or item.get("response") or ""),
            "triggers": item.get("triggers") or [],
            "source_type": "seed", "child_id": child_id, "origin": origin, "language": language,
        })
    return records


def seed(dataset: Path = DEFAULT_DATASET, child_id: str = DEFAULT_CHILD_ID,
         language: str = "en", reset: bool = False) -> Dict[str, Any]:
    vs.init()
    if reset:
        vs.clear_records()
        vs.set_state(SEED_FLAG, "")
    origin = str(dataset.relative_to(BASE_DIR)) if dataset.is_relative_to(BASE_DIR) else str(dataset)
    data = json.loads(dataset.read_text(encoding="utf-8"))
    if isinstance(data, dict) and any(key in data for key in ("dictionary", "triggers", "comforts")):
        records = legacy_records(data, child_id, origin, language)
        child = data.get("child", {})
        if isinstance(child, dict) and child.get("name"):
            vs.add_profile(child_id, str(child.get("name")), str(child.get("nickname", "")),
                           str(child.get("age", "")), str(child.get("notes", "")))
            vs.set_state("active_profile_id", child_id)
    else:
        records = triple_records(data, child_id, origin, language)

    added, skipped = 0, 0
    for record in records:
        result = memory.add_ingested(record)
        added += int(bool(result["created"]))
        skipped += int(not result["created"])
    vs.set_state(SEED_FLAG, origin)
    return {"dataset": origin, "added": added, "skipped": skipped,
            "total": vs.count(), "by_source_type": vs.stats()["by_source_type"]}


def bootstrap_if_empty() -> Dict[str, Any]:
    """One-time first-launch seeding, called by app.py; never reads JSON again."""
    vs.init()
    if vs.count() == 0 and not vs.get_state(SEED_FLAG) and DEFAULT_DATASET.exists():
        return seed(DEFAULT_DATASET)
    return {"dataset": vs.get_state(SEED_FLAG, ""), "added": 0, "skipped": 0,
            "total": vs.count(), "by_source_type": vs.stats()["by_source_type"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time import of a JSON dataset into the FAISS vector store")
    parser.add_argument("--json", default=str(DEFAULT_DATASET), help="Path to the legacy JSON dataset")
    parser.add_argument("--child-id", default=DEFAULT_CHILD_ID, help="Profile id the seed records belong to")
    parser.add_argument("--language", default="en", help="Language tag for the imported records")
    parser.add_argument("--reset", action="store_true", help="Clear all vector records before importing")
    args = parser.parse_args()
    result = seed(Path(args.json).resolve(), args.child_id, args.language, args.reset)
    print(f"Seeded from {result['dataset']}: +{result['added']} records, {result['skipped']} already present")
    print(f"Vector store: {result['total']} records {result['by_source_type']}")
    print(f"Active child: {store.active_id()}")


if __name__ == "__main__":
    main()
