"""India-First dataset adapter (manual CLI, never imported by the Flask app).

The optional India-First Dataset Track rewards solutions anchored in curated
Indian open datasets (AIKosh / IndiaAI). This helper takes a dataset file that
*you* downloaded from AIKosh and turns it into either:

  * ``--to vector``  -> records in the SAME local FAISS vector store, tagged
                        ``source_type: "transcript"`` and
                        ``origin: "aikosh:<slug>"`` (so provenance survives).
  * ``--to blocks``  -> plain labelled-block .txt files that
                        ``ingest_transcripts.py`` can ingest later.

Neither mode is a runtime JSON read: like ``seed_from_json.py`` and
``ingest_transcripts.py`` this is a one-off CLI import. JSON/JSONL *output*
stays the job of ``export_training_data.py`` only.

Supported inputs: .csv, .tsv, .json (array of objects), .jsonl (one object per
line), or a directory containing any of those. Recognised shapes:

  * caregiver triples: {communication_cue|cue|phrase, context|meaning,
                        calm_response|response|strategy}
  * instruction style: {instruction, input, output}  (also export_training_data.py)
  * chat style:        {messages: [{role, content}, ...]}
  * arbitrary column names via --cue-col / --context-col / --response-col

Usage:
    python india_first.py --data ~/Downloads/aikosh-dataset.jsonl \
        --slug indic-conversational-ta --license "CC BY 4.0" \
        --source-url https://aikosh.indiaai.gov.in/ --to vector --language ta

    python india_first.py --data ~/Downloads/aikosh-dataset.csv \
        --cue-col query --response-col answer --to blocks --out data/india_first

    python india_first.py --data ~/Downloads/ --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

SUFFIXES = (".csv", ".tsv", ".json", ".jsonl", ".ndjson")
CUE_KEYS = ("communication_cue", "cue", "phrase", "query", "question", "instruction", "prompt", "text")
CONTEXT_KEYS = ("context", "meaning", "input", "situation", "notes", "explanation")
RESPONSE_KEYS = ("calm_response", "response", "output", "answer", "strategy", "completion", "assistant")
LANGUAGE_KEYS = ("language", "lang", "locale")

CONTEXT_LINE = re.compile(r"^\s*Context:\s*(.*)$", flags=re.I)
CUE_LINE = re.compile(r"^\s*(?:Communication cue|Cue):\s*(.*)$", flags=re.I)
# Handles both the multi-line export format and whitespace-collapsed CSV cells.
GROUNDED_INPUT = re.compile(r"Context:\s*(.*?)(?:Communication cue|Cue):\s*(.*)$", flags=re.I | re.S)


def _clean(value: Any, limit: int = 1200) -> str:
    if value is None or isinstance(value, (list, dict)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:limit]


def _pick(row: Dict[str, Any], keys: Iterable[str], override: str = "") -> str:
    if override:
        return _clean(row.get(override))
    lowered = {str(k).lower(): v for k, v in row.items()}
    for key in keys:
        if lowered.get(key):
            return _clean(lowered[key])
    return ""


def _split_grounded_input(text: str) -> Tuple[str, str]:
    """Parse 'Context: ... (newline or space) Communication cue: ...'."""
    match = GROUNDED_INPUT.search(text)
    if match:
        return _clean(match.group(1)), _clean(match.group(2))
    context, cue = "", ""
    for line in text.splitlines():
        match = CONTEXT_LINE.match(line)
        if match:
            context = _clean(match.group(1))
            continue
        match = CUE_LINE.match(line)
        if match:
            cue = _clean(match.group(1))
    if not context and not cue:
        return "", _clean(text)
    return context, cue


def _from_chat(messages: List[Dict[str, Any]]) -> Tuple[str, str, str]:
    system = user = assistant = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = _clean(message.get("role"), 40).lower()
        content = _clean(message.get("content"), 4000)
        if role == "system":
            system = content
        elif role == "user":
            user = content
        elif role == "assistant":
            assistant = content
    context, cue = _split_grounded_input(user)
    return context or system[:600], cue, assistant


def to_triple(row: Dict[str, Any], args: argparse.Namespace) -> Dict[str, str]:
    """Normalise one dataset row to {context, communication_cue, calm_response, language}."""
    messages = row.get("messages")
    if isinstance(messages, list) and messages and not (args.cue_col or args.response_col):
        context, cue, response = _from_chat(messages)
    else:
        cue = _pick(row, CUE_KEYS, args.cue_col)
        context = _pick(row, CONTEXT_KEYS, args.context_col)
        response = _pick(row, RESPONSE_KEYS, args.response_col)
        grounded = _clean(row.get("input") or row.get("context") or "", 4000)
        if not (args.cue_col or args.context_col) and ("Communication cue:" in grounded or "Cue:" in grounded):
            parsed_context, parsed_cue = _split_grounded_input(grounded)
            if parsed_cue:
                context, cue = parsed_context, parsed_cue
        if not cue and _clean(row.get("input")) and _clean(row.get("instruction")):
            cue, context = _clean(row["instruction"]), _clean(row["input"])
    language = _pick(row, LANGUAGE_KEYS, args.language_col) or args.language
    return {"context": context, "communication_cue": cue,
            "calm_response": response, "language": language}


def read_rows(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
            elif isinstance(value, list) and value and all(
                isinstance(m, dict) and "role" in m for m in value
            ):
                rows.append({"messages": value})  # bare chat transcript per line
        return rows
    value = json.loads(text)
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("data", "records", "examples", "rows", "train"):
            if isinstance(value.get(key), list):
                return [row for row in value[key] if isinstance(row, dict)]
        return [value]
    return []


def collect_files(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in SUFFIXES))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return files


def provenance(args: argparse.Namespace) -> str:
    """Compact, human-readable attribution stored in each record's origin field."""
    slug = args.slug.strip() or "dataset"
    parts = [f"aikosh:{slug}"]
    if args.license:
        parts.append(f"license={args.license.strip()}")
    if args.source_url:
        parts.append(f"source={args.source_url.strip()}")
    return "|".join(parts)


def to_blocks(triples: List[Dict[str, str]], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "india_first_blocks.txt"
    body = "".join(
        f"Context: {t['context']}\nCue: {t['communication_cue']}\nResponse: {t['calm_response']}\n---\n"
        for t in triples
    )
    out_path.write_text(body, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Import an AIKosh/IndiaAI dataset into the local vector store")
    parser.add_argument("--data", nargs="+", required=True, help="Downloaded dataset file(s) or a directory")
    parser.add_argument("--to", choices=("vector", "blocks"), default="vector")
    parser.add_argument("--out", default="data/india_first", help="Output directory for --to blocks")
    parser.add_argument("--slug", default="dataset", help="Short AIKosh dataset slug for provenance")
    parser.add_argument("--license", default="", help="Licence from the AIKosh listing, e.g. 'CC BY 4.0'")
    parser.add_argument("--source-url", default="", help="AIKosh dataset page URL")
    parser.add_argument("--cue-col", default="", help="Override the cue/phrase column")
    parser.add_argument("--context-col", default="", help="Override the context/meaning column")
    parser.add_argument("--response-col", default="", help="Override the response column")
    parser.add_argument("--language-col", default="", help="Column holding a language tag")
    parser.add_argument("--language", default="", help="Fallback language tag for records")
    parser.add_argument("--child-id", default="", help="Attach records to one child (blank = shared)")
    parser.add_argument("--limit", type=int, default=0, help="Only import the first N valid rows (0 = all)")
    parser.add_argument("--dry-run", action="store_true", help="Show the conversion without writing anything")
    args = parser.parse_args()

    files = collect_files(args.data)
    if not files:
        parser.error("No .csv/.tsv/.json/.jsonl files found in --data")
    rows: List[Dict[str, Any]] = []
    for path in files:
        rows.extend(read_rows(path))
    triples = [t for t in (to_triple(row, args) for row in rows)
               if t["communication_cue"] and t["calm_response"]]
    if args.limit > 0:
        triples = triples[:args.limit]
    origin = provenance(args)
    print(f"Read {len(rows)} rows from {len(files)} file(s); {len(triples)} usable cue/response pairs")
    print(f"Provenance tag: {origin}")
    if triples:
        print("Sample:", json.dumps(triples[0], ensure_ascii=False))
    if not triples:
        parser.error("No usable rows. Try --cue-col / --response-col overrides, or --dry-run to inspect.")
    if args.dry_run:
        print("Dry run — nothing written.")
        return

    if args.to == "blocks":
        path = to_blocks(triples, Path(args.out).resolve())
        print(f"Wrote {len(triples)} labelled blocks to {path}")
        print(f"Next: python ingest_transcripts.py --text {path} --no-llm --language {args.language or 'en'}")
        return

    import memory
    import vector_store as vs
    vs.init()
    added = skipped = 0
    for triple in triples:
        result = memory.add_ingested({
            "context": triple["context"],
            "communication_cue": triple["communication_cue"],
            "calm_response": triple["calm_response"],
            "triggers": [],
            "kind": "pattern",
            "source_type": "transcript",
            "language": triple["language"],
            "child_id": args.child_id,
            "origin": origin,
        })
        added += int(bool(result["created"]))
        skipped += int(not result["created"])
    print(f"Indexed +{added} records, {skipped} duplicates (source_type=transcript, origin={origin})")
    print(f"Vector store now: {vs.count()} records {vs.stats()['by_source_type']}")
    print("Next: python export_training_data.py --out data/exports/indic_mix.jsonl --style chat")


if __name__ == "__main__":
    main()
