"""SabkeLiyeSaathi — Offline Communication Co-Pilot for Autism & Down Syndrome.

A 100% local Flask app. One storage layer for all behavioral patterns:

    vector_store.py       FAISS index + SQLite metadata (single source of truth)
    embeddings.py         offline deterministic embeddings
    memory.py             priority-weighted retrieval, confidence, feedback
    llm_client.py         local Qwen (Ollama / LM Studio) + transcript extraction
    profiles.py           settings & child metadata in the same store DB
    i18n.py               13-language registry and translated strings
    safety.py             deterministic caregiver-safe wording guardrail
    app.py                HTTP API and story-card composition

CLI-only helpers (never imported for runtime reads):
    seed_from_json.py, ingest_transcripts.py, india_first.py,
    export_training_data.py, training/train_lora.py, training/evaluate.py
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, render_template, request

import i18n
import llm_client
import memory
import profiles as store
import safety
import vector_store as vs
from llm_client import clean_str

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["JSON_AS_ASCII"] = False


# --------------------------------------------------------------------------- #
# Request helpers
# --------------------------------------------------------------------------- #

def get_engine(payload: Optional[Dict[str, Any]] = None) -> str:
    raw = ""
    if payload and isinstance(payload, dict):
        raw = str(payload.get("engine", ""))
    if not raw:
        raw = request.headers.get("X-Engine", "")
    if not raw:
        raw = request.args.get("engine", "")
    return "lmstudio" if raw.strip().lower().replace("_", "-") in ("lmstudio", "lm-studio") else "ollama"


def get_language(payload: Optional[Dict[str, Any]] = None) -> str:
    raw = ""
    if payload and isinstance(payload, dict):
        raw = str(payload.get("language", ""))
    if not raw:
        raw = request.headers.get("X-Language", "")
    if not raw:
        raw = request.args.get("language", "")
    if not raw:
        raw = store.load_settings()["language"]
    return i18n.normalize_language(raw)


def t(key: str, language: str, **variables: Any) -> str:
    return i18n.t(language, key, **variables)


def confidence_label(score: float) -> str:
    if score >= 0.80:
        return "HIGH"
    if score >= 0.60:
        return "MEDIUM"
    return "UNSURE"


def context_list(payload: Dict[str, Any]) -> List[str]:
    raw = payload.get("context", [])
    if isinstance(raw, list):
        return [clean_str(c, 60) for c in raw if clean_str(c, 60)]
    return [clean_str(raw, 60)] if clean_str(raw, 60) else []


def profile_response(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the notebook view entirely from vector-store records."""
    child_id = store.active_id()
    return {
        **profile,
        **memory.notebook_view(child_id),
        "meta": {"id": child_id, "store": "faiss", "file": store.path_label(), "records": vs.count()},
    }


# --------------------------------------------------------------------------- #
# Localised story-card composition (behavioural content comes from the store)
# --------------------------------------------------------------------------- #

def template_story(change: str, comforts: List[Dict[str, str]], triggers: List[Dict[str, str]],
                   language: str, name: str) -> Dict[str, Any]:
    comfort_strings = [c.get("item", "") for c in comforts if c.get("item")]
    objects = [c.get("item", "") for c in comforts if c.get("kind", "").lower() != "routine"] or comfort_strings
    routines = [c.get("item", "") for c in comforts if c.get("kind", "").lower() == "routine"] or comfort_strings
    object_text = objects[0] if objects else t("backend.story_cue_object", language)
    routine_text = " and ".join(routines[:2]) if routines else t("backend.story_cue_routine", language)
    strategy = triggers[0].get("strategy", "") if triggers else ""
    labels = i18n.story_labels(language)
    cues = [t(f"backend.story_c{i}", language) for i in range(1, 5)]
    texts = [
        t("backend.story_s1", language, change=change),
        t("backend.story_s2", language, name=name, object=object_text),
        t("backend.story_s3", language, object=object_text, strategy=strategy),
        t("backend.story_s4", language, routine=routine_text),
    ]
    return {
        "title": t("backend.story_title", language),
        "steps": [{"label": labels[i], "text": texts[i], "visual_cue": cues[i]} for i in range(4)],
        "calm_tip": t("backend.story_tip", language),
    }


# --------------------------------------------------------------------------- #
# Shell, settings, locales, profiles
# --------------------------------------------------------------------------- #

@app.route("/")
def index():
    return render_template("index.html")


def settings_envelope() -> Dict[str, Any]:
    return dict(store.load_settings(), languages=i18n.LANGUAGES,
                default_language=i18n.DEFAULT_LANGUAGE, profiles=store.list_profiles(),
                memory=memory.stats())


@app.route("/api/settings", methods=["GET", "PUT"])
def api_settings():
    if request.method == "GET":
        return jsonify(settings_envelope())
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Settings must be a JSON object."}), 400
    wanted = payload.get("active_profile_id")
    if wanted:
        store.set_active_profile(clean_str(wanted, 64))
    store.save_settings(payload)
    return jsonify(settings_envelope())


@app.route("/api/i18n")
def api_i18n():
    language = get_language()
    return jsonify({
        "language": language, "default_language": i18n.DEFAULT_LANGUAGE,
        "languages": i18n.LANGUAGES,
        "strings": dict(i18n.load_strings(i18n.DEFAULT_LANGUAGE), **i18n.load_strings(language)),
    })


@app.route("/api/memory")
def api_memory():
    """Store health: counts, priority order and confidence threshold."""
    return jsonify({**memory.stats(), "priority": memory.SOURCE_PRIORITY,
                    "priority_order": list(memory.SOURCE_PRIORITY),
                    "low_confidence_threshold": memory.LOW_CONFIDENCE})


@app.route("/api/profiles", methods=["GET", "POST"])
def api_profiles():
    if request.method == "GET":
        return jsonify(dict(store.list_profiles(), care_mode=store.load_settings()["care_mode"]))
    payload = request.get_json(silent=True) or {}
    name = clean_str(payload.get("name"), 120)
    if not name:
        return jsonify({"error": "A child's name is required."}), 400
    entry, _ = store.create_profile(name, clean_str(payload.get("nickname"), 120), clean_str(payload.get("age"), 20))
    return jsonify(dict(store.list_profiles(), created=entry["id"])), 201


@app.route("/api/profiles/active", methods=["PUT"])
def api_active_profile():
    payload = request.get_json(silent=True) or {}
    profile_id = clean_str(payload.get("active_id") or payload.get("id"), 64)
    registry = store.list_profiles()
    if profile_id not in {e["id"] for e in registry["profiles"]}:
        return jsonify({"error": "Profile not found."}), 404
    return jsonify(store.set_active_profile(profile_id))


@app.route("/api/profiles/<profile_id>", methods=["DELETE"])
def api_delete_profile(profile_id: str):
    try:
        return jsonify(store.delete_profile(clean_str(profile_id, 64)))
    except ValueError:
        return jsonify({"error": "KEEP_LAST_PROFILE"}), 400
    except KeyError:
        return jsonify({"error": "Profile not found."}), 404


@app.route("/api/status")
def api_status():
    engine = get_engine()
    info = llm_client.status_for_engine(engine)
    if request.args.get("probe", "").strip().lower() in ("1", "true", "yes", "on"):
        info["probe"] = llm_client.probe_model(engine)
    return jsonify(info)


# --------------------------------------------------------------------------- #
# Decode: vector retrieval + priority-weighted confidence
# --------------------------------------------------------------------------- #

def qwen_interpretation(phrase: str, contexts: List[str], matches: List[Dict[str, Any]],
                        language: str, name: str, engine: str):
    """Optional explanation only. Never a stored behavioral pattern."""
    grounding = memory.grounding_text(matches)
    if not grounding:
        return "", ""
    system_prompt = (
        "You are a warm, neurodiversity-affirming communication co-pilot. "
        f"The child is {name}. Interpret repeated phrases as communication, never misbehaviour. "
        "Do not diagnose, do not use idioms, and never invent facts. "
        "Use only the retrieved local memory examples below as grounding. "
        "Reply with ONLY one valid JSON object: "
        '{"meaning": "plain 1-2 short sentences", "reason": "one short line"}\n'
        f"{i18n.language_instruction(language)}\n\n"
        f"RETRIEVED LOCAL MEMORY:\n{grounding}"
    )
    user_prompt = f"Child's phrase: \"{phrase}\"\nContext: {', '.join(contexts) if contexts else 'none given'}"
    raw, error = llm_client.call_llm(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        engine, max_tokens=320,
    )
    parsed = llm_client.extract_json(raw) if raw else None
    if not parsed:
        return "", error or "Local model reply could not be parsed"
    return clean_str(parsed.get("meaning"), 1200), clean_str(parsed.get("reason"), 400)


@app.route("/api/decode", methods=["POST"])
def api_decode():
    payload = request.get_json(silent=True) or {}
    language = get_language(payload)
    phrase = clean_str(payload.get("phrase"), 500)
    if not phrase:
        return jsonify({"error": t("backend.error_phrase", language)}), 400

    engine = get_engine(payload)
    contexts = context_list(payload)
    child_id = store.active_id()
    child = store.load_profile()["child"]
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "the child"

    # Single source of truth: every calm response, trigger and confidence comes
    # from ranked matches in the FAISS vector store.
    result = memory.retrieve(phrase, contexts, child_id=child_id, language=language)
    matches = result["matches"]
    score = result["confidence_score"]

    reason_key = ("backend.reason_exact" if result["profile_match"] else
                  "backend.reason_notebook" if matches else "backend.reason_unknown")
    reason = t(reason_key, language, name=name)
    meaning = result["meaning"]

    qwen_used = False
    qwen_error = None
    screens = []
    meaning_source = "vector" if meaning else "fallback"
    # Only ask Qwen when it can add something: no stored interpretation exists
    # and there are grounded matches to work from. Never override a caregiver's
    # stored meaning, and never burn a slow model call for nothing.
    if result["verification_required"] and matches and not meaning:
        llm_meaning, qwen_error = qwen_interpretation(phrase, contexts, matches, language, name, engine)
        screened = safety.screen(llm_meaning)
        screens.append(screened)
        llm_meaning = screened["accepted"]
        if llm_meaning:
            if not meaning:
                meaning = llm_meaning
                meaning_source = "qwen"
            qwen_used = True
            qwen_error = None

    return jsonify({
        "phrase": phrase,
        "meaning": meaning or t("backend.offline_meaning", language, name=name),
        "confidence": confidence_label(score),
        "reason": reason,
        "meaning_source": meaning_source,
        "calm_response": result["calm_response"],
        "matched_triggers": result["matched_triggers"],
        "profile_match": result["profile_match"],
        "confidence_score": score,
        "source_type": result["source_type"],
        "source_priority": result["source_priority"],
        "verification_required": result["verification_required"],
        "low_confidence_threshold": result["low_confidence_threshold"],
        "matches": matches,
        "source": "vector+qwen" if qwen_used else "vector",
        "engine": engine,
        "language": language,
        "offline_fallback": not qwen_used,
        "model_error": qwen_error if not qwen_used and qwen_error else None,
        "safety": safety.merge(screens),
    })


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    """Save a caregiver-verified correction straight into the vector store."""
    payload = request.get_json(silent=True) or {}
    language = get_language(payload)
    cue = clean_str(payload.get("communication_cue") or payload.get("cue") or payload.get("phrase"), 300)
    response = clean_str(payload.get("calm_response") or payload.get("response"), 1200)
    if not cue or not response:
        return jsonify({"error": t("backend.error_phrase", language)}), 400
    triggers = payload.get("matched_triggers")
    clean_triggers = [
        {"trigger": clean_str(e.get("trigger"), 300), "strategy": clean_str(e.get("strategy"), 800)}
        for e in triggers if isinstance(e, dict) and e.get("trigger")
    ] if isinstance(triggers, list) else []
    try:
        result = memory.add_verified(
            cue=cue, calm_response=response,
            context=clean_str(payload.get("context"), 1200),
            triggers=clean_triggers, language=language,
            child_id=clean_str(payload.get("child_id"), 64) or store.active_id(),
            replaces=clean_str(payload.get("replaces") or payload.get("match_id"), 64),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    updated = memory.retrieve(cue, child_id=store.active_id(), language=language)
    return jsonify({
        "ok": True, "created": result["created"], "record": result["record"],
        "confidence_score": updated["confidence_score"],
        "source_type": "caregiver_verified",
        "memory": memory.stats(),
    }), (201 if result["created"] else 200)


# --------------------------------------------------------------------------- #
# Story cards
# --------------------------------------------------------------------------- #

@app.route("/api/story", methods=["POST"])
def api_story():
    payload = request.get_json(silent=True) or {}
    language = get_language(payload)
    change = clean_str(payload.get("change"), 600)
    if not change:
        return jsonify({"error": t("backend.error_change", language)}), 400

    engine = get_engine(payload)
    child_id = store.active_id()
    child = store.load_profile()["child"]
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "the child"
    comforts = memory.comforts(child_id)
    triggers = memory.triggers(child_id)
    comforts_text = "\n".join(f'- {c.get("item", "")} ({c.get("kind", "Object")})' for c in comforts)
    triggers_text = "\n".join(f'- {entry.get("trigger", "")} => {entry.get("strategy", "")}' for entry in triggers)
    fallback = template_story(change, comforts, triggers, language, name)
    labels = i18n.story_labels(language)

    system_prompt = (
        "You create a gentle, literal 4-step visual story card for an autistic / Down syndrome child "
        f"named {name}, age {child.get('age', '?')}, facing a sudden schedule change. "
        "Use only concrete words, no idioms, no sarcasm, no scare tactics, no clinical jargon. "
        "Personalise the calm step with the child's real comfort items. "
        "Reply with ONLY one valid JSON object, no markdown, no extra text.\n"
        "Required JSON shape:\n"
        '{"title": "short friendly title", "steps": ['
        '{"label": "What changed", "text": "1 short sentence", "visual_cue": "2-4 words"}, '
        '{"label": "What we will do", "text": "1 short sentence", "visual_cue": "2-4 words"}, '
        '{"label": "How to stay calm", "text": "1 short sentence", "visual_cue": "2-4 words"}, '
        '{"label": "What happens next", "text": "1 short sentence", "visual_cue": "2-4 words"}'
        '], "calm_tip": "one practical tip for the caregiver"}\n'
        f"{i18n.language_instruction(language)}\n\n"
        f"CHILD NOTES: {clean_str(child.get('notes'), 500)}\n"
        f"COMFORTING ITEMS & ROUTINES (from local vector memory):\n{comforts_text}\n"
        f"KNOWN TRIGGERS (from local vector memory):\n{triggers_text}"
    )
    result_text, llm_error = llm_client.call_llm(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": f"The change: {change}"}],
        engine, max_tokens=700,
    )
    parsed = llm_client.extract_json(result_text) if result_text else None

    if parsed and isinstance(parsed.get("steps"), list) and parsed["steps"]:
        steps = []
        for idx in range(4):
            raw_step = parsed["steps"][idx] if idx < len(parsed["steps"]) and isinstance(parsed["steps"][idx], dict) else {}
            steps.append({
                "label": clean_str(raw_step.get("label"), 80) or labels[idx],
                "text": clean_str(raw_step.get("text"), 500) or fallback["steps"][idx]["text"],
                "visual_cue": clean_str(raw_step.get("visual_cue"), 60) or fallback["steps"][idx]["visual_cue"],
            })
        story = {"title": clean_str(parsed.get("title"), 120) or fallback["title"],
                 "steps": steps, "calm_tip": clean_str(parsed.get("calm_tip"), 400) or fallback["calm_tip"],
                 "source": "qwen"}
    else:
        story = dict(fallback, source="template")

    safety_report = {"checked": False, "screened": False, "flags": []}
    if story["source"] == "qwen":
        checked = safety.screen_story(story, fallback)
        story = checked["story"]
        safety_report = checked["safety"]

    offline = story["source"] != "qwen"
    model_error = None if not offline else (llm_error or "Local model reply could not be parsed")
    # A failed *reply* is not the same as a missing server. Only say "not
    # detected" when the local server genuinely could not be used.
    fallback_note = "" if not offline else (
        t("ws2.fallback", language) if llm_error else
        "○ " + t("backend.reason_notebook", language, name=name))
    return jsonify({
        "change": change, "language": language, "engine": engine, "child_name": name,
        "comforts": comforts, "offline_fallback": offline,
        "model_error": model_error, "fallback_note": fallback_note,
        "safety": safety_report,
        **story,
    })


# --------------------------------------------------------------------------- #
# Notebook editing — every write goes into the vector store
# --------------------------------------------------------------------------- #

SECTION_TO_KIND = {"dictionary": "pattern", "triggers": "trigger", "comforts": "comfort"}


def _section_payload(section: str, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    child_id = store.active_id()
    common = {"source_type": "caregiver_verified", "child_id": child_id, "origin": "notebook_editor", "language": ""}
    if section == "dictionary":
        phrase = clean_str(item.get("phrase"), 300)
        meaning = clean_str(item.get("meaning"), 1200)
        if not phrase or not meaning:
            return None
        return {**common, "kind": "pattern", "communication_cue": phrase, "context": meaning,
                "calm_response": clean_str(item.get("calm_response"), 1200) or meaning, "triggers": []}
    if section == "triggers":
        trigger = clean_str(item.get("trigger"), 300)
        strategy = clean_str(item.get("strategy"), 1200)
        if not trigger or not strategy:
            return None
        return {**common, "kind": "trigger", "communication_cue": trigger, "context": "Sensory trigger",
                "calm_response": strategy, "triggers": [{"trigger": trigger, "strategy": strategy}]}
    if section == "comforts":
        name = clean_str(item.get("item"), 300)
        if not name:
            return None
        return {**common, "kind": "comfort", "communication_cue": name,
                "context": clean_str(item.get("kind"), 40) or "Object", "calm_response": "", "triggers": []}
    return None


def _update_payload(section: str, item: Dict[str, Any]) -> Dict[str, Any]:
    patch: Dict[str, Any] = {}
    if section == "dictionary":
        if "phrase" in item:
            patch["communication_cue"] = clean_str(item["phrase"], 300)
        if "meaning" in item:
            patch["context"] = clean_str(item["meaning"], 1200)
        if "calm_response" in item:
            patch["calm_response"] = clean_str(item["calm_response"], 1200)
    elif section == "triggers":
        if "trigger" in item:
            patch["communication_cue"] = clean_str(item["trigger"], 300)
            patch["triggers"] = [{"trigger": patch["communication_cue"],
                                  "strategy": clean_str(item.get("strategy"), 1200)}]
        if "strategy" in item:
            patch["calm_response"] = clean_str(item["strategy"], 1200)
    elif section == "comforts":
        if "item" in item:
            patch["communication_cue"] = clean_str(item["item"], 300)
        if "kind" in item:
            patch["context"] = clean_str(item["kind"], 40)
    return patch


@app.route("/api/profile", methods=["GET", "POST", "PUT", "DELETE"])
def api_profile():
    profile = store.load_profile()
    payload = request.get_json(silent=True) or {}

    if request.method == "GET":
        return jsonify(profile_response(profile))

    if request.method == "POST":
        section = clean_str(payload.get("section"), 40)
        if section not in SECTION_TO_KIND:
            return jsonify({"error": "Choose section: dictionary, triggers, or comforts."}), 400
        record = _section_payload(section, payload.get("item") or {})
        if record is None:
            return jsonify({"error": "All fields of the entry are required."}), 400
        vs.add_record(record, record_id=vs.new_id("verified"))
        return jsonify(profile_response(store.load_profile())), 201

    if request.method == "PUT":
        if isinstance(payload.get("child"), dict):
            child = {}
            for field in ("name", "nickname", "age", "notes"):
                if field in payload["child"]:
                    child[field] = clean_str(payload["child"][field], 1000 if field == "notes" else 120)
            vs.update_profile(store.active_id(), child)
            return jsonify(profile_response(store.load_profile()))

        section = clean_str(payload.get("section"), 40)
        record_id = clean_str(payload.get("id"), 64)
        if section not in SECTION_TO_KIND or not record_id or not isinstance(payload.get("item"), dict):
            return jsonify({"error": "Provide 'section', 'id', and 'item' to update."}), 400
        patch = _update_payload(section, payload["item"])
        if not patch:
            return jsonify({"error": "Nothing to update."}), 400
        try:
            updated = vs.update_record(record_id, patch)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if updated is None:
            return jsonify({"error": "Entry not found."}), 404
        return jsonify(profile_response(store.load_profile()))

    section = clean_str(payload.get("section"), 40)
    record_id = clean_str(payload.get("id"), 64)
    if section not in SECTION_TO_KIND or not record_id:
        return jsonify({"error": "Provide 'section' and 'id' to delete."}), 400
    if not vs.delete_record(record_id):
        return jsonify({"error": "Entry not found."}), 404
    return jsonify(profile_response(store.load_profile()))


if __name__ == "__main__":
    from seed_from_json import bootstrap_if_empty

    vs.init()
    bootstrap_if_empty()  # one-time JSON import; all later reads hit the FAISS store
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
