"""Auto-ingestion pipeline: YouTube transcripts or raw text -> vector store.

The only component that may reach the internet (YouTube). It is a manual CLI,
never imported by the Flask app; the running app stays 100% offline.

Usage:
    python ingest_transcripts.py --text notes/caregiver_notes.txt
    python ingest_transcripts.py --dir notes/
    python ingest_transcripts.py --youtube https://www.youtube.com/watch?v=VIDEO_ID
    python ingest_transcripts.py --youtube VIDEO_ID --language ta --no-llm

Triple extraction uses the local Qwen model when available, and falls back to
an offline labelled-block parser. Text format for that fallback:

    Context: the fan was switched off
    Cue: Fan off, spider coming
    Response: I heard you. No spider, only fan. Let's put the light on.
    ---

Each triple is inserted into the SAME FAISS store as seeds and corrections,
tagged ``source_type: "transcript"``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List

import llm_client
import memory
import vector_store as vs

TEXT_SUFFIXES = (".txt", ".md", ".srt", ".vtt", ".jsonl")
YOUTUBE_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")


def youtube_transcript(video_id: str) -> str:
    """Fetch transcript text via youtube-transcript-api (manual CLI only)."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise RuntimeError("Install the optional dependency: pip install youtube-transcript-api") from exc
    if hasattr(YouTubeTranscriptApi, "fetch"):
        fetched = YouTubeTranscriptApi().fetch(video_id)
        snippets = [(s.text, getattr(s, "start", 0.0)) for s in fetched]
    else:  # older versions
        snippets = [(s["text"], s.get("start", 0.0)) for s in YouTubeTranscriptApi.get_transcript(video_id)]
    snippets.sort(key=lambda item: item[1])
    return "\n".join(text.strip() for text, _ in snippets if text.strip())


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def chunk(text: str, max_chars: int = 12000) -> List[str]:
    """Split long transcripts into model-sized chunks at sentence boundaries."""
    text = re.sub(r"\r", "", text)
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?।])\s+|\n+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) > max_chars and current:
            chunks.append(current)
            current = ""
        current += (sentence or "") + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks


def ingest(text: str, origin: str, language: str = "", child_id: str = "",
           engine: str = "ollama", use_llm: bool = True) -> Dict[str, Any]:
    triples: List[Dict[str, str]] = []
    for piece in chunk(text):
        triples.extend(llm_client.extract_triples(piece, engine=engine, use_llm=use_llm))
    added, skipped = 0, 0
    for triple in triples:
        result = memory.add_ingested({
            **triple,
            "kind": "pattern",
            "source_type": "transcript",
            "origin": origin,
            "language": language,
            "child_id": child_id,
            "triggers": [],
        })
        added += int(bool(result["created"]))
        skipped += int(not result["created"])
    return {"origin": origin, "triples": len(triples), "added": added, "skipped": skipped}


def collect_files(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in TEXT_SUFFIXES))
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest transcripts into the local FAISS vector store")
    parser.add_argument("--text", nargs="+", default=[], help="Text files or directories of transcripts")
    parser.add_argument("--dir", action="append", default=[], help="Additional directory of raw text files")
    parser.add_argument("--youtube", action="append", default=[], help="YouTube URL or 11-character video id")
    parser.add_argument("--language", default="", help="Language tag stored on the transcript records")
    parser.add_argument("--child-id", default="", help="Attach records to one child (blank = shared)")
    parser.add_argument("--engine", default="ollama", choices=("ollama", "lmstudio"), help="Local LLM for extraction")
    parser.add_argument("--no-llm", action="store_true", help="Use only the offline labelled-block parser")
    args = parser.parse_args()

    vs.init()
    sources: List[tuple] = [(read_text(path), str(path)) for path in collect_files(args.text + args.dir)]
    for value in args.youtube:
        match = YOUTUBE_ID.search(value)
        video_id = match.group(1) if match else value.strip()
        sources.append((youtube_transcript(video_id), f"youtube:{video_id}"))
    if not sources:
        parser.error("Provide --text/--dir or --youtube")

    total = {"added": 0, "skipped": 0, "triples": 0}
    for text, origin in sources:
        result = ingest(text, origin, args.language, args.child_id, args.engine, not args.no_llm)
        print(f"{origin}: {result['triples']} triples, +{result['added']} indexed, {result['skipped']} duplicates")
        for key in total:
            total[key] += result[key]
    print(f"Vector store now: {vs.count()} records {vs.stats()['by_source_type']}")


if __name__ == "__main__":
    main()
