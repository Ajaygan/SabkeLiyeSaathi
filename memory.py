"""Priority-weighted retrieval, confidence scoring and caregiver feedback.

Every query goes through :func:`retrieve`, which reads only the local FAISS
vector store. Ranking:

    rank_score = cosine_similarity * (0.6 + 0.4 * source_priority)
    caregiver_verified (1.0)  >  transcript (0.85)  >  seed (0.65)

The calm response, matched triggers and confidence_score returned to the UI are
all derived from those ranked matches. Corrections are written straight back
into the very same store as ``source_type: caregiver_verified``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import i18n
import vector_store as vs
from embeddings import exact, normalise_cue

SOURCE_PRIORITY: Dict[str, float] = {
    "caregiver_verified": 1.0,
    "transcript": 0.85,
    "seed": 0.65,
}
LOW_CONFIDENCE = 0.60
TOP_K = 8
EXACT_BOOST = 0.35
MIN_SIMILARITY = 0.30
TRIGGER_SIMILARITY = 0.18


def _weight(source_type: str) -> float:
    return 0.6 + 0.4 * SOURCE_PRIORITY.get(source_type, 0.6)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _score_matches(phrase: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scored = []
    for item in candidates:
        record = item["record"]
        similarity = _clamp(item["similarity"] + (EXACT_BOOST if exact(phrase, record["communication_cue"]) else 0.0))
        priority = SOURCE_PRIORITY.get(record["source_type"], 0.6)
        scored.append({
            **record,
            "similarity": round(similarity, 4),
            "source_priority": priority,
            "rank_score": round(_clamp(similarity * _weight(record["source_type"])), 4),
        })
    scored.sort(key=lambda m: (m["rank_score"], m["source_priority"], m["similarity"]), reverse=True)
    return scored


def _confidence(matches: List[Dict[str, Any]], phrase: str) -> float:
    if not matches:
        return 0.0
    top = [m["rank_score"] for m in matches[:3]]
    best = matches[0]
    value = 0.82 * top[0] + 0.12 * (sum(top) / len(top)) + 0.06 * best["source_priority"]
    if exact(best["communication_cue"], phrase):
        value += 0.04
    return round(_clamp(value), 3)


def _triggers(matches: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    seen = set()
    for match in matches:
        if match["kind"] == "trigger":
            candidates = [{"trigger": match["communication_cue"], "strategy": match["calm_response"]}]
        else:
            candidates = match.get("triggers") or []
        for entry in candidates:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("trigger", "")).strip()
            if not name:
                continue
            key = normalise_cue(name)
            if key in seen:
                continue
            seen.add(key)
            out.append({"trigger": name, "strategy": str(entry.get("strategy", "")).strip()})
            if len(out) >= 4:
                return out
    return out


def fallback_calm_response(phrase: str, language: str) -> str:
    """Localised, literal sentence used only when the store has no match."""
    return "".join([
        i18n.t(language, "backend.calm_heard", phrase=phrase),
        i18n.t(language, "backend.calm_here"),
        i18n.t(language, "backend.calm_together"),
    ])


def retrieve(phrase: str, contexts: Iterable[str] = (), child_id: Optional[str] = None,
             language: str = "en", top_k: int = TOP_K) -> Dict[str, Any]:
    """Retrieve top matches and decide what the caregiver sees."""
    context_list = [str(c) for c in contexts if c]
    query = " ".join([phrase] + context_list)
    candidates = vs.search(query, top_k=max(top_k * 3, 24), child_id=child_id)
    scored = [m for m in _score_matches(phrase, candidates) if m["similarity"] >= MIN_SIMILARITY]
    matches = scored[:top_k]
    confidence_score = _confidence(matches, phrase)

    best = next((m for m in matches if m["kind"] == "pattern" and m["calm_response"]), None)
    if best is None:
        best = matches[0] if matches else None

    calm_response = best["calm_response"] if best and best["calm_response"] else fallback_calm_response(phrase, language)
    meaning = best["context"] if best and best["context"] else ""
    # Sensory triggers use a slightly softer floor so a relevant strategy is
    # still surfaced for a partially matching phrase.
    trigger_hits = [
        m for m in _score_matches(phrase, vs.search(query, top_k=12, kinds=["trigger"], child_id=child_id))
        if m["similarity"] >= TRIGGER_SIMILARITY
    ]
    triggers = _triggers(matches + trigger_hits)

    return {
        "query": phrase,
        "calm_response": calm_response,
        "meaning": meaning,
        "matched_triggers": triggers,
        "confidence_score": confidence_score,
        "source_type": best["source_type"] if best else "",
        "source_priority": best["source_priority"] if best else 0.0,
        "profile_match": best["communication_cue"] if best and exact(phrase, best["communication_cue"]) else "",
        "verification_required": confidence_score < LOW_CONFIDENCE,
        "low_confidence_threshold": LOW_CONFIDENCE,
        "matches": [public_match(m) for m in matches],
    }


def public_match(match: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": match["id"], "context": match["context"],
        "communication_cue": match["communication_cue"], "calm_response": match["calm_response"],
        "source_type": match["source_type"], "kind": match["kind"],
        "similarity": match["similarity"], "rank_score": match["rank_score"],
        "source_priority": match["source_priority"],
    }


def add_verified(cue: str, calm_response: str, context: str = "",
                 triggers: Optional[List[Dict[str, str]]] = None, language: str = "",
                 child_id: str = "", replaces: str = "", origin: str = "caregiver_feedback") -> Dict[str, Any]:
    """Save a caregiver's correction directly into the vector store."""
    cue, response = str(cue).strip(), str(calm_response).strip()
    if not cue or not response:
        raise ValueError("A communication cue and a calm response are required.")
    existing = vs.find_duplicate(cue, response, child_id=child_id, source_type="caregiver_verified")
    if existing:
        return {"record": existing, "created": False}
    record = vs.add_record({
        "context": str(context).strip(),
        "communication_cue": cue,
        "calm_response": response,
        "triggers": triggers or [],
        "source_type": "caregiver_verified",
        "kind": "pattern",
        "language": language,
        "child_id": child_id,
        "origin": origin,
        "replaces": replaces,
    }, record_id=vs.new_id("verified"))
    return {"record": record, "created": True}


def add_ingested(record: Dict[str, Any]) -> Dict[str, Any]:
    """Idempotent insert used by seed/transcript importers (record dict in)."""
    cue = str(record.get("communication_cue", "")).strip()
    response = str(record.get("calm_response", "")).strip()
    source_type = record.get("source_type", "transcript")
    child_id = str(record.get("child_id", "") or "")
    if vs.find_duplicate(cue, response, child_id=child_id, source_type=source_type):
        return {"record": None, "created": False}
    inserted = vs.add_record(record, record_id=vs.new_id(source_type))
    return {"record": inserted, "created": True}


def notebook_view(child_id: str) -> Dict[str, Any]:
    """Read-only projection of vector records into the familiar notebook shape."""
    view: Dict[str, List[Dict[str, Any]]] = {"dictionary": [], "triggers": [], "comforts": []}
    for record in vs.all_records():
        if record["child_id"] not in ("", child_id):
            continue
        if record["kind"] == "pattern":
            view["dictionary"].append({
                "id": record["id"], "phrase": record["communication_cue"],
                "meaning": record["context"], "calm_response": record["calm_response"],
                "source_type": record["source_type"],
                "triggers": record["triggers"],
            })
        elif record["kind"] == "trigger":
            view["triggers"].append({
                "id": record["id"], "trigger": record["communication_cue"],
                "strategy": record["calm_response"], "source_type": record["source_type"],
            })
        elif record["kind"] == "comfort":
            view["comforts"].append({
                "id": record["id"], "item": record["communication_cue"],
                "kind": record["context"] or "Object", "source_type": record["source_type"],
            })
    return view


def comforts(child_id: str) -> List[Dict[str, str]]:
    return notebook_view(child_id)["comforts"]


def triggers(child_id: str) -> List[Dict[str, str]]:
    return notebook_view(child_id)["triggers"]


def grounding_text(matches: List[Dict[str, Any]], limit: int = 6) -> str:
    """Compact context for the local Qwen prompt, built only from stored records."""
    lines = []
    for match in matches[:limit]:
        if match.get("calm_response"):
            lines.append(f'- "{match["communication_cue"]}" => {match["calm_response"]} [{match["source_type"]}]')
    return "\n".join(lines)


def stats() -> Dict[str, Any]:
    return vs.stats()
