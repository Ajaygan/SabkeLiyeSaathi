"""The single local storage layer: one FAISS vector index + its SQLite metadata.

Everything persistent lives in ``data/vector_store/`` and is reached only
through this module:

  memory.sqlite3  canonical records, embeddings, settings and child profiles
  index.faiss     FAISS cosine-similarity index (derived from the SQLite rows,
                  rewritten on each mutation and rebuilt on startup)

SQLite is the store's internal metadata engine (the same role ChromaDB's sqlite
plays); the Flask app never opens a runtime JSON file. FAISS does the vector
search; no external model, network call or cloud service is involved.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import faiss
import numpy as np

import embeddings

BASE_DIR = Path(__file__).resolve().parent
STORE_DIR = Path(os.environ.get("SLS_VECTOR_DIR", str(BASE_DIR / "data" / "vector_store"))).resolve()
DB_PATH = STORE_DIR / "memory.sqlite3"
INDEX_PATH = STORE_DIR / "index.faiss"

SOURCE_TYPES = ("caregiver_verified", "transcript", "seed")
KINDS = ("pattern", "trigger", "comfort")

_LOCK = threading.RLock()
_CONN: Optional[sqlite3.Connection] = None
_INDEX: Optional[faiss.IndexFlatIP] = None
_INDEX_IDS: List[str] = []
_REVISION: int = -1
REVISION_KEY = "records_revision"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    global _CONN
    if _CONN is None:
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        _CONN = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _CONN.row_factory = sqlite3.Row
        _CONN.execute("PRAGMA journal_mode=WAL")
        _setup(_CONN)
    return _CONN


def _setup(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS records (
            id                 TEXT PRIMARY KEY,
            context            TEXT NOT NULL DEFAULT '',
            communication_cue  TEXT NOT NULL DEFAULT '',
            calm_response      TEXT NOT NULL DEFAULT '',
            triggers           TEXT NOT NULL DEFAULT '[]',
            source_type        TEXT NOT NULL,
            kind               TEXT NOT NULL DEFAULT 'pattern',
            language           TEXT NOT NULL DEFAULT '',
            child_id           TEXT NOT NULL DEFAULT '',
            origin             TEXT NOT NULL DEFAULT '',
            replaces           TEXT NOT NULL DEFAULT '',
            created_at         TEXT NOT NULL,
            updated_at         TEXT NOT NULL,
            embedding          BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_records_source ON records(source_type);
        CREATE INDEX IF NOT EXISTS idx_records_child ON records(child_id);
        CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS profiles (
            id TEXT PRIMARY KEY, name TEXT NOT NULL DEFAULT '', nickname TEXT NOT NULL DEFAULT '',
            age TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL, position INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    conn.commit()


def _rows() -> List[sqlite3.Row]:
    return _connect().execute("SELECT * FROM records ORDER BY created_at, id").fetchall()


def _row_to_record(row: sqlite3.Row, include_vector: bool = False) -> Dict[str, Any]:
    record = {
        "id": row["id"],
        "context": row["context"],
        "communication_cue": row["communication_cue"],
        "calm_response": row["calm_response"],
        "triggers": json.loads(row["triggers"] or "[]"),
        "source_type": row["source_type"],
        "kind": row["kind"],
        "language": row["language"],
        "child_id": row["child_id"],
        "origin": row["origin"],
        "replaces": row["replaces"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if include_vector:
        record["embedding"] = np.frombuffer(row["embedding"], dtype=np.float32).copy()
    return record


def _revision() -> int:
    return int(get_state(REVISION_KEY, "0"))


def _bump_revision() -> None:
    set_state(REVISION_KEY, str(_revision() + 1))


def _ensure_fresh() -> None:
    """Pick up writes made by CLI helpers in another process."""
    if _INDEX is None or _revision() != _REVISION:
        _rebuild_index()


def _rebuild_index() -> None:
    """Rebuild FAISS from the canonical SQLite rows; one source of truth."""
    global _INDEX, _INDEX_IDS, _REVISION
    with _LOCK:
        rows = _rows()
        index = faiss.IndexFlatIP(embeddings.DIM)
        ids: List[str] = []
        if rows:
            vectors = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            faiss.normalize_L2(vectors)
            index.add(vectors)
            ids = [r["id"] for r in rows]
        _INDEX, _INDEX_IDS, _REVISION = index, ids, _revision()
        faiss.write_index(index, str(INDEX_PATH))


def init() -> None:
    with _LOCK:
        _connect()
        _rebuild_index()


def _ready() -> faiss.IndexFlatIP:
    if _INDEX is None:
        init()
    return _INDEX


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #

def new_id(prefix: str = "mem") -> str:
    return f"{prefix}-{secrets.token_hex(6)}"


def add_record(data: Dict[str, Any], record_id: Optional[str] = None) -> Dict[str, Any]:
    """Insert one behavioral pattern and immediately index its vector."""
    source_type = str(data.get("source_type", "seed"))
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"source_type must be one of {SOURCE_TYPES}")
    kind = str(data.get("kind", "pattern"))
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")

    record = {
        "id": record_id or new_id("seed" if source_type == "seed" else source_type),
        "context": str(data.get("context", "") or "").strip(),
        "communication_cue": str(data.get("communication_cue", "") or "").strip(),
        "calm_response": str(data.get("calm_response", "") or "").strip(),
        "triggers": data.get("triggers") or [],
        "source_type": source_type,
        "kind": kind,
        "language": str(data.get("language", "") or ""),
        "child_id": str(data.get("child_id", "") or ""),
        "origin": str(data.get("origin", "") or ""),
        "replaces": str(data.get("replaces", "") or ""),
        "created_at": _now(),
        "updated_at": _now(),
    }
    if not record["communication_cue"]:
        raise ValueError("communication_cue is required")
    vector = embeddings.embed_record(record).astype(np.float32)
    with _LOCK:
        conn = _connect()
        conn.execute(
            """INSERT INTO records (id, context, communication_cue, calm_response, triggers,
                   source_type, kind, language, child_id, origin, replaces,
                   created_at, updated_at, embedding)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["id"], record["context"], record["communication_cue"], record["calm_response"],
                json.dumps(record["triggers"], ensure_ascii=False), record["source_type"], record["kind"],
                record["language"], record["child_id"], record["origin"], record["replaces"],
                record["created_at"], record["updated_at"], vector.tobytes(),
            ),
        )
        conn.commit()
        _bump_revision()
        _rebuild_index()
    return record


def update_record(record_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    with _LOCK:
        row = _connect().execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        current = _row_to_record(row)
        for field in ("context", "communication_cue", "calm_response", "triggers", "language", "child_id", "origin"):
            if field in patch:
                current[field] = patch[field]
        if not str(current["communication_cue"]).strip():
            raise ValueError("communication_cue is required")
        vector = embeddings.embed_record(current).astype(np.float32)
        current["updated_at"] = _now()
        _connect().execute(
            """UPDATE records SET context=?, communication_cue=?, calm_response=?, triggers=?,
                   language=?, child_id=?, origin=?, updated_at=?, embedding=? WHERE id=?""",
            (
                current["context"], current["communication_cue"], current["calm_response"],
                json.dumps(current["triggers"], ensure_ascii=False), current["language"], current["child_id"],
                current["origin"], current["updated_at"], vector.tobytes(), record_id,
            ),
        )
        _connect().commit()
        _bump_revision()
        _rebuild_index()
    return current


def delete_record(record_id: str) -> bool:
    with _LOCK:
        conn = _connect()
        cursor = conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
        conn.commit()
        if cursor.rowcount:
            _bump_revision()
            _rebuild_index()
            return True
    return False


def get_record(record_id: str) -> Optional[Dict[str, Any]]:
    row = _connect().execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    return _row_to_record(row) if row else None


def all_records() -> List[Dict[str, Any]]:
    return [_row_to_record(row) for row in _rows()]


def find_duplicate(cue: str, calm_response: str = "", child_id: str = "", source_type: str = "") -> Optional[Dict[str, Any]]:
    """Idempotency helper for seed/transcript/feedback importers."""
    target_cue = embeddings.normalise_cue(cue)
    target_response = embeddings.normalise_cue(calm_response)
    for record in all_records():
        if source_type and record["source_type"] != source_type:
            continue
        if child_id and record["child_id"] not in ("", child_id):
            continue
        if embeddings.normalise_cue(record["communication_cue"]) != target_cue:
            continue
        if not calm_response or embeddings.normalise_cue(record["calm_response"]) == target_response:
            return record
    return None


def clear_records() -> None:
    """Remove every vector record (used by the one-time importer's --reset)."""
    with _LOCK:
        conn = _connect()
        conn.execute("DELETE FROM records")
        conn.commit()
        _bump_revision()
        _rebuild_index()


def count(source_type: Optional[str] = None) -> int:
    conn = _connect()
    if source_type:
        return int(conn.execute("SELECT COUNT(*) FROM records WHERE source_type = ?", (source_type,)).fetchone()[0])
    return int(conn.execute("SELECT COUNT(*) FROM records").fetchone()[0])


def stats() -> Dict[str, Any]:
    conn = _connect()
    sources = {row["source_type"]: row["n"] for row in conn.execute(
        "SELECT source_type, COUNT(*) AS n FROM records GROUP BY source_type"
    )}
    kinds = {row["kind"]: row["n"] for row in conn.execute(
        "SELECT kind, COUNT(*) AS n FROM records GROUP BY kind"
    )}
    return {
        "total": sum(sources.values()),
        "by_source_type": {key: sources.get(key, 0) for key in SOURCE_TYPES},
        "by_kind": kinds,
        "dimensions": embeddings.DIM,
        "index": "FAISS IndexFlatIP (cosine)",
        "store": str(STORE_DIR.relative_to(BASE_DIR)) if STORE_DIR.is_relative_to(BASE_DIR) else str(STORE_DIR),
    }


def search(query: str, top_k: int = 12, kinds: Optional[Iterable[str]] = None,
           child_id: Optional[str] = None, source_types: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Cosine similarity search; returns [{record, similarity}] (no weighting)."""
    _ensure_fresh()
    index = _ready()
    with _LOCK:
        total = index.ntotal
        if total == 0:
            return []
        vector = embeddings.embed(query).reshape(1, embeddings.DIM).astype(np.float32)
        faiss.normalize_L2(vector)
        limit = min(total, max(top_k * 4, 24))
        scores, positions = index.search(vector, limit)
        ids = list(_INDEX_IDS)
        by_id = {row["id"]: _row_to_record(row) for row in _rows()}
        kind_set = set(kinds) if kinds else None
        source_set = set(source_types) if source_types else None
        results: List[Dict[str, Any]] = []
        for score, pos in zip(scores[0], positions[0]):
            if pos < 0 or pos >= len(ids):
                continue
            record = by_id.get(ids[pos])
            if record is None:
                continue
            if kind_set and record["kind"] not in kind_set:
                continue
            if source_set and record["source_type"] not in source_set:
                continue
            if child_id is not None and record["child_id"] not in ("", child_id):
                continue
            results.append({"record": record, "similarity": max(0.0, min(1.0, float(score)))})
        results.sort(key=lambda item: (item["similarity"], item["record"]["source_type"]), reverse=True)
        return results[:top_k]


# --------------------------------------------------------------------------- #
# Settings state & child profiles (same database, no JSON files)
# --------------------------------------------------------------------------- #

def get_state(key: str, default: Any = None) -> Any:
    row = _connect().execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_state(key: str, value: Any) -> None:
    with _LOCK:
        conn = _connect()
        conn.execute("INSERT INTO state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (key, str(value)))
        conn.commit()


def list_profiles() -> List[Dict[str, Any]]:
    return [dict(row) for row in _connect().execute(
        "SELECT id, name, nickname, age, notes, created_at FROM profiles ORDER BY position, created_at"
    )]


def get_profile(profile_id: str) -> Optional[Dict[str, Any]]:
    row = _connect().execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    return dict(row) if row else None


def add_profile(profile_id: str, name: str, nickname: str = "", age: Any = "", notes: str = "") -> Dict[str, Any]:
    with _LOCK:
        conn = _connect()
        position = int(conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0])
        conn.execute(
            "INSERT OR IGNORE INTO profiles (id, name, nickname, age, notes, created_at, position) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (profile_id, name, nickname, str(age), notes, _now(), position),
        )
        conn.commit()
    return get_profile(profile_id)


def update_profile(profile_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    with _LOCK:
        conn = _connect()
        current = get_profile(profile_id)
        if current is None:
            return None
        merged = {**current, **{k: str(v) for k, v in patch.items() if k in ("name", "nickname", "age", "notes")}}
        conn.execute("UPDATE profiles SET name=?, nickname=?, age=?, notes=? WHERE id=?",
                     (merged["name"], merged["nickname"], merged["age"], merged["notes"], profile_id))
        conn.commit()
    return get_profile(profile_id)


def delete_profile(profile_id: str) -> bool:
    with _LOCK:
        conn = _connect()
        cursor = conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
        conn.execute("DELETE FROM records WHERE child_id = ?", (profile_id,))
        conn.commit()
        if cursor.rowcount:
            _bump_revision()
            _rebuild_index()
            return True
    return False
