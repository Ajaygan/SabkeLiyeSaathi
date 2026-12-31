"""SabkeLiyeSaathi — Offline Communication Co-Pilot for Autism & Down Syndrome.

A 100% local Flask app that talks only to a local Qwen model served by Ollama
(default) or LM Studio. No cloud APIs, no telemetry, no external assets.

Modules:
    i18n.py      — language registry + translated UI/output strings
    profiles.py  — settings, care mode and per-child JSON notebooks
    app.py       — local LLM client, interpretations, story cards and HTTP API
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import requests
from flask import Flask, jsonify, render_template, request

import i18n
import profiles as store
from profiles import clean_str, ensure_ids, new_id

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
LMSTUDIO_BASE = os.environ.get("LM_STUDIO_HOST", "http://localhost:1234").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

HEALTH_TIMEOUT = 2.0
LLM_TIMEOUT = 120.0

SECTIONS = store.SECTIONS

# Canonical chip keys (localised in the browser via ctx.* strings). The old
# English labels are kept as aliases so saved/external requests still work.
CONTEXT_SYNONYMS = {
    "home": ["home", "amma", "fan", "door", "house", "kitchen", "lamp"],
    "school": ["school", "class", "teacher", "assembly", "bus", "friends"],
    "loud": ["loud", "noise", "beep", "horn", "slam", "sound", "bell", "crowd"],
    "change": ["change", "routine", "surprise", "instead", "sudden", "cancel", "different"],
}
CONTEXT_SYNONYMS.update(
    {
        "At Home": CONTEXT_SYNONYMS["home"],
        "At School": CONTEXT_SYNONYMS["school"],
        "Loud Noise": CONTEXT_SYNONYMS["loud"],
        "Routine Change": CONTEXT_SYNONYMS["change"],
    }
)

STOP_WORDS = {
    "the", "a", "an", "and", "or", "for", "to", "of", "in", "on", "is", "it",
    "with", "at", "off", "go", "my", "we", "you", "he", "she", "they", "this",
    "that", "said", "says", "coming", "then",
}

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
    """Any supported locale from the request, otherwise the saved preference."""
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


def profile_response(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the on-device file path so the UI can point at the live file."""
    return dict(profile, meta={"id": store.active_id(), "file": store.path_label()})


# --------------------------------------------------------------------------- #
# Engine detection & local LLM client
# --------------------------------------------------------------------------- #

def status_for_engine(engine: str) -> Dict[str, Any]:
    """Ping the chosen local server. Always returns a JSON-safe status dict."""
    if engine == "lmstudio":
        endpoint = f"{LMSTUDIO_BASE}/v1/models"
        try:
            resp = requests.get(endpoint, timeout=HEALTH_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            models = [
                clean_str(m.get("id") or m.get("name"), 120)
                for m in data.get("data", [])
                if isinstance(m, dict)
            ]
            models = [m for m in models if m]
            qwen = next((m for m in models if "qwen2.5" in m.lower()), "")
            ready = bool(models)
            model = qwen or (models[0] if models else "")
            return {
                "engine": "lmstudio",
                "ready": ready,
                "status_key": "ready" if ready else "lm_off",
                "model": model,
                "endpoint": LMSTUDIO_BASE,
                "label": "100% OFFLINE • QWEN READY" if ready else "LM STUDIO NOT DETECTED",
                "command": "Load a qwen2.5 model in LM Studio → Developer → Local Server → Start Server",
                "detail": (
                    f"Connected to LM Studio at {LMSTUDIO_BASE} with '{model}' loaded."
                    if ready else
                    f"Could not find a loaded model at {LMSTUDIO_BASE}. Start the local server in LM Studio."
                ),
                "models": models,
            }
        except (requests.RequestException, ValueError):
            return {
                "engine": "lmstudio",
                "ready": False,
                "status_key": "lm_off",
                "model": "",
                "endpoint": LMSTUDIO_BASE,
                "label": "LM STUDIO NOT DETECTED",
                "command": "Load a qwen2.5 model in LM Studio → Developer → Local Server → Start Server",
                "detail": f"No LM Studio server reachable at {LMSTUDIO_BASE}.",
                "models": [],
            }

    endpoint = f"{OLLAMA_BASE}/api/tags"
    try:
        resp = requests.get(endpoint, timeout=HEALTH_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        models = [
            clean_str(m.get("name") or m.get("model"), 120)
            for m in data.get("models", [])
            if isinstance(m, dict)
        ]
        models = [m for m in models if m]
        exact = next((m for m in models if m == OLLAMA_MODEL), "")
        qwen = exact or next((m for m in models if "qwen2.5" in m.lower()), "")
        ready = bool(qwen)
        if ready:
            status_key, label = "ready", "100% OFFLINE • QWEN READY"
            detail = f"Connected to Ollama at {OLLAMA_BASE} with '{qwen}' ready on device."
        elif models:
            status_key, label = "qwen_missing", "QWEN MODEL NOT PULLED"
            detail = f"Ollama is running at {OLLAMA_BASE}, but no qwen2.5 model is available yet."
        else:
            status_key, label = "ollama_off", "OLLAMA NOT DETECTED"
            detail = f"No Ollama server reachable at {OLLAMA_BASE}."
        return {
            "engine": "ollama",
            "ready": ready,
            "status_key": status_key,
            "model": qwen,
            "endpoint": OLLAMA_BASE,
            "label": label,
            "command": f"ollama pull {OLLAMA_MODEL}",
            "detail": detail,
            "models": models,
        }
    except (requests.RequestException, ValueError):
        return {
            "engine": "ollama",
            "ready": False,
            "status_key": "ollama_off",
            "model": "",
            "endpoint": OLLAMA_BASE,
            "label": "OLLAMA NOT DETECTED",
            "command": f"ollama pull {OLLAMA_MODEL}",
            "detail": f"No Ollama server reachable at {OLLAMA_BASE}. Start Ollama, then pull {OLLAMA_MODEL}.",
            "models": [],
        }


def call_llm(messages: List[Dict[str, str]], engine: str, max_tokens: int = 700) -> Tuple[Optional[str], Optional[str]]:
    """Call the local model and return (text, error). Never contacts the internet."""
    try:
        if engine == "lmstudio":
            status = status_for_engine("lmstudio")
            model = status.get("model") or "qwen2.5"
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": max_tokens,
                "stream": False,
            }
            resp = requests.post(
                f"{LMSTUDIO_BASE}/v1/chat/completions",
                json=payload,
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content", "")
            return (clean_str(content, 20000) or None), None

        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": max_tokens},
        }
        resp = requests.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=LLM_TIMEOUT)
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        return (clean_str(content, 20000) or None), None
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        return None, str(exc)


def extract_json(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    """Tolerant JSON extraction: handles markdown fences, prose, trailing commas."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    candidates = [text]
    candidates.extend(m.strip() for m in re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I))

    # Balanced-brace scan respecting quoted strings and escapes.
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(text)):
            ch = text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : end + 1])
                    break

    repaired = []
    for cand in candidates:
        cand = cand.strip()
        repaired.append(cand)
        fixed = re.sub(r",\s*([}\]])", r"\1", cand)
        if fixed != cand:
            repaired.append(fixed)

    for cand in repaired:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            continue

    # Last resort: salvage individual quoted fields from partially valid output.
    salvaged: Dict[str, Any] = {}
    for key in ("meaning", "confidence", "reason", "calm_response", "title", "calm_tip"):
        match = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)"', text)
        if match:
            try:
                salvaged[key] = json.loads('"' + match.group(1) + '"')
            except ValueError:
                salvaged[key] = match.group(1)
    steps = re.findall(r'"text"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if len(steps) >= 4:
        salvaged["steps"] = [{"text": s} for s in steps[:4]]
    return salvaged or None


# --------------------------------------------------------------------------- #
# Script-agnostic matching helpers
# --------------------------------------------------------------------------- #

def tokens(text: str) -> set:
    words = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS}


def normalize_phrase(text: str) -> str:
    return re.sub(r"[^\w]+", " ", text.lower(), flags=re.UNICODE).strip()


def find_dictionary_match(phrase: str, profile: Dict[str, Any]) -> Optional[Dict[str, str]]:
    target = normalize_phrase(phrase)
    if not target:
        return None
    for entry in profile.get("dictionary", []):
        if normalize_phrase(entry.get("phrase", "")) == target:
            return entry
    # Containment match for longer phrases (e.g. with an extra word appended).
    for entry in profile.get("dictionary", []):
        candidate = normalize_phrase(entry.get("phrase", ""))
        if len(candidate) >= 8 and (candidate in target or target in candidate):
            return entry
    return None


def match_triggers(
    phrase: str,
    contexts: List[str],
    profile: Dict[str, Any],
    llm_names: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    synonyms: List[str] = []
    for ctx in contexts:
        synonyms.extend(CONTEXT_SYNONYMS.get(ctx, []))
    haystack = " ".join([phrase] + contexts + synonyms).lower()
    hay_tokens = tokens(haystack)
    matches: List[Dict[str, str]] = []
    seen = set()

    for entry in profile.get("triggers", []):
        name = entry.get("trigger", "")
        norm = name.lower()
        name_tokens = tokens(norm)
        direct = norm in haystack or haystack in norm and len(haystack) >= 6
        overlap = bool(name_tokens & hay_tokens)
        named_by_llm = any(
            normalize_phrase(str(n)) == normalize_phrase(name) or normalize_phrase(name) in normalize_phrase(str(n))
            for n in (llm_names or [])
        )
        if direct or overlap or named_by_llm:
            key = normalize_phrase(name)
            if key not in seen:
                seen.add(key)
                matches.append({"trigger": name, "strategy": entry.get("strategy", "")})
    return matches[:4]


# --------------------------------------------------------------------------- #
# Localised, on-device output templates
# --------------------------------------------------------------------------- #

def template_story(change: str, profile: Dict[str, Any], language: str) -> Dict[str, Any]:
    """Fallback story card, written in whichever of the 13 locales is active."""
    child = profile.get("child", {})
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "the child"
    comfort_items = profile.get("comforts", [])
    comfort_strings = [c.get("item", "") for c in comfort_items if c.get("item")]
    objects = [c.get("item", "") for c in comfort_items if c.get("kind", "").lower() != "routine"] or comfort_strings
    routines = [c.get("item", "") for c in comfort_items if c.get("kind", "").lower() == "routine"] or comfort_strings
    object_text = objects[0] if objects else t("backend.story_cue_object", language)
    routine_text = " and ".join(routines[:2]) if routines else t("backend.story_cue_routine", language)
    strategy = profile.get("triggers", [{}])[0].get("strategy", "") if profile.get("triggers") else ""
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
        "steps": [
            {"label": labels[i], "text": texts[i], "visual_cue": cues[i]}
            for i in range(4)
        ],
        "calm_tip": t("backend.story_tip", language),
    }


def fallback_calm_response(phrase: str, meaning: str, has_match: bool, language: str) -> str:
    short_meaning = re.split(r"(?<=[.!?।])\s+", meaning)[0][:150]
    parts = [t("backend.calm_heard", language, phrase=phrase)]
    parts.append(t("backend.calm_think", language, meaning=short_meaning) if has_match else t("backend.calm_here", language))
    parts.append(t("backend.calm_together", language))
    return "".join(parts)


# --------------------------------------------------------------------------- #
# Routes: shell, settings, locales and child profiles
# --------------------------------------------------------------------------- #

@app.route("/")
def index():
    return render_template("index.html")


def settings_envelope() -> Dict[str, Any]:
    return dict(
        store.load_settings(),
        languages=i18n.LANGUAGES,
        default_language=i18n.DEFAULT_LANGUAGE,
        profiles=store.list_profiles(),
    )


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
    """One call gives the client the language registry and its string bundle."""
    language = get_language()
    return jsonify({
        "language": language,
        "default_language": i18n.DEFAULT_LANGUAGE,
        "languages": i18n.LANGUAGES,
        "strings": dict(i18n.load_strings(i18n.DEFAULT_LANGUAGE), **i18n.load_strings(language)),
    })


@app.route("/api/profiles", methods=["GET", "POST"])
def api_profiles():
    if request.method == "GET":
        return jsonify(dict(store.list_profiles(), care_mode=store.load_settings()["care_mode"]))
    payload = request.get_json(silent=True) or {}
    name = clean_str(payload.get("name"), 120)
    if not name:
        return jsonify({"error": "A child's name is required."}), 400
    entry, _ = store.create_profile(
        name,
        clean_str(payload.get("nickname"), 120),
        clean_str(payload.get("age"), 20),
    )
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


# --------------------------------------------------------------------------- #
# Routes: local engine, decoding and story cards
# --------------------------------------------------------------------------- #

@app.route("/api/status")
def api_status():
    engine = get_engine()
    return jsonify(status_for_engine(engine))


@app.route("/api/decode", methods=["POST"])
def api_decode():
    payload = request.get_json(silent=True) or {}
    language = get_language(payload)
    phrase = clean_str(payload.get("phrase"), 500)
    if not phrase:
        return jsonify({"error": t("backend.error_phrase", language)}), 400

    engine = get_engine(payload)
    raw_context = payload.get("context", [])
    contexts = (
        [clean_str(c, 60) for c in raw_context if clean_str(c, 60)]
        if isinstance(raw_context, list)
        else ([clean_str(raw_context, 60)] if clean_str(raw_context, 60) else [])
    )
    profile = store.load_profile()
    child = profile.get("child", {})
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "the child"
    dict_match = find_dictionary_match(phrase, profile)

    dictionary_text = "\n".join(
        f'- "{e["phrase"]}" => {e["meaning"]}' for e in profile.get("dictionary", [])
    )
    trigger_text = "\n".join(
        f'- {e["trigger"]} => {e["strategy"]}' for e in profile.get("triggers", [])
    )

    system_prompt = (
        "You are a warm, neurodiversity-affirming communication co-pilot for caregivers of an "
        f"autistic / Down syndrome child named {name}, age {child.get('age', '?')}. "
        "You interpret repeated or echolalic phrases as communication, never as misbehaviour. "
        "Do not diagnose, do not use idioms or sarcasm, and never claim certainty you do not have. "
        "Reply with ONLY one valid JSON object, no markdown, no extra text.\n"
        "Required JSON shape:\n"
        '{"meaning": "plain empathetic explanation in 1-2 short sentences", '
        '"confidence": "HIGH|MEDIUM|UNSURE", '
        '"reason": "one short line explaining the confidence", '
        '"calm_response": "a literal, warm sentence the caregiver can say aloud", '
        '"matched_triggers": ["exact trigger names from the profile, or an empty list"]}\n'
        f"{i18n.language_instruction(language)}\n\n"
        f"CHILD NOTES: {clean_str(child.get('notes'), 500)}\n"
        f"PERSONAL PHRASE DICTIONARY:\n{dictionary_text}\n"
        f"SENSORY TRIGGERS & CALM STRATEGIES:\n{trigger_text}"
    )
    user_prompt = (
        f"Child's phrase: \"{phrase}\"\n"
        f"Context chips: {', '.join(contexts) if contexts else 'none given'}\n"
        + (
            f"NOTE: This exact phrase is in the personal dictionary and means: {dict_match['meaning']} "
            "Use it as the grounded meaning and give a matching calm_response."
            if dict_match else
            "Use the dictionary and triggers as clues; if unsure, say UNSURE and suggest a gentle check-in."
        )
    )

    result_text, llm_error = call_llm(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        engine,
        max_tokens=600,
    )
    parsed = extract_json(result_text) if result_text else None
    source = "qwen" if parsed else "fallback"

    llm_meaning = clean_str(parsed.get("meaning"), 1200) if parsed else ""
    llm_response = clean_str(parsed.get("calm_response"), 800) if parsed else ""
    llm_reason = clean_str(parsed.get("reason"), 400) if parsed else ""
    confidence = clean_str(parsed.get("confidence"), 20).upper() if parsed else ""
    if confidence not in ("HIGH", "MEDIUM", "UNSURE"):
        confidence = "UNSURE"
    llm_names = parsed.get("matched_triggers", []) if parsed else []
    if not isinstance(llm_names, list):
        llm_names = []

    if dict_match:
        # The caregiver's own dictionary is the grounded source of truth for exact matches.
        meaning = dict_match["meaning"]
        confidence = "HIGH"
        reason = llm_reason if (source == "qwen" and llm_reason) else t("backend.reason_exact", language, name=name)
    elif source == "qwen" and llm_meaning:
        meaning = llm_meaning
        reason = llm_reason or t("backend.reason_notebook", language, name=name)
    else:
        meaning = t("backend.offline_meaning", language, name=name)
        confidence = "UNSURE"
        reason = t("backend.reason_offline", language)

    short_meaning = re.split(r"(?<=[.!?।])\s+", dict_match["meaning"] if dict_match else meaning)[0][:150]
    if source == "qwen" and llm_response:
        calm_response = llm_response
    else:
        calm_response = fallback_calm_response(phrase, short_meaning, bool(dict_match), language)

    matches = match_triggers(phrase, contexts, profile, llm_names)
    brief_error = None if source == "qwen" else (
        "Local model server unreachable" if llm_error else "Local model reply could not be parsed"
    )
    return jsonify(
        {
            "phrase": phrase,
            "meaning": meaning,
            "confidence": confidence,
            "reason": reason,
            "calm_response": calm_response,
            "matched_triggers": matches,
            "profile_match": dict_match["phrase"] if dict_match else "",
            "source": source,
            "engine": engine,
            "language": language,
            "offline_fallback": source != "qwen",
            "model_error": brief_error,
        }
    )


@app.route("/api/story", methods=["POST"])
def api_story():
    payload = request.get_json(silent=True) or {}
    language = get_language(payload)
    change = clean_str(payload.get("change"), 600)
    if not change:
        return jsonify({"error": t("backend.error_change", language)}), 400

    engine = get_engine(payload)
    profile = store.load_profile()
    child = profile.get("child", {})
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "the child"
    comforts_text = "\n".join(
        f'- {c.get("item", "")} ({c.get("kind", "Comfort")})' for c in profile.get("comforts", [])
    )
    triggers_text = "\n".join(f'- {entry.get("trigger", "")}' for entry in profile.get("triggers", []))

    system_prompt = (
        "You create a gentle, literal 4-step visual story card for an autistic / Down syndrome child "
        f"named {name}, age {child.get('age', '?')}, facing a sudden schedule change. "
        "Use only concrete words, no idioms, no sarcasm, no scare tactics, no clinical jargon. "
        "Personalise the calm step with the child's real comfort items. "
        "Reply with ONLY one valid JSON object, no markdown, no extra text.\n"
        "Required JSON shape:\n"
        '{"title": "short friendly title", '
        '"steps": ['
        '{"label": "What changed", "text": "1 short sentence", "visual_cue": "2-4 words"}, '
        '{"label": "What we will do", "text": "1 short sentence", "visual_cue": "2-4 words"}, '
        '{"label": "How to stay calm", "text": "1 short sentence", "visual_cue": "2-4 words"}, '
        '{"label": "What happens next", "text": "1 short sentence", "visual_cue": "2-4 words"}'
        '], "calm_tip": "one practical tip for the caregiver"}\n'
        f"{i18n.language_instruction(language)}\n\n"
        f"CHILD NOTES: {clean_str(child.get('notes'), 500)}\n"
        f"COMFORTING ITEMS & ROUTINES:\n{comforts_text}\n"
        f"KNOWN TRIGGERS:\n{triggers_text}"
    )
    user_prompt = f"The change: {change}"

    result_text, llm_error = call_llm(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        engine,
        max_tokens=700,
    )
    parsed = extract_json(result_text) if result_text else None
    fallback = template_story(change, profile, language)
    labels = i18n.story_labels(language)

    if parsed and isinstance(parsed.get("steps"), list) and parsed["steps"]:
        steps = []
        for idx in range(4):
            raw_step = parsed["steps"][idx] if idx < len(parsed["steps"]) and isinstance(parsed["steps"][idx], dict) else {}
            steps.append(
                {
                    "label": clean_str(raw_step.get("label"), 80) or labels[idx],
                    "text": clean_str(raw_step.get("text"), 500) or fallback["steps"][idx]["text"],
                    "visual_cue": clean_str(raw_step.get("visual_cue"), 60) or fallback["steps"][idx]["visual_cue"],
                }
            )
        story = {
            "title": clean_str(parsed.get("title"), 120) or fallback["title"],
            "steps": steps,
            "calm_tip": clean_str(parsed.get("calm_tip"), 400) or fallback["calm_tip"],
            "source": "qwen",
        }
    else:
        story = dict(fallback, source="template")

    return jsonify(
        {
            "change": change,
            "language": language,
            "engine": engine,
            "child_name": name,
            "comforts": profile.get("comforts", []),
            "offline_fallback": story["source"] != "qwen",
            "model_error": None if story["source"] == "qwen" else (
                "Local model server unreachable" if llm_error else "Local model reply could not be parsed"
            ),
            **story,
        }
    )


# --------------------------------------------------------------------------- #
# Routes: editing the active child's notebook
# --------------------------------------------------------------------------- #

@app.route("/api/profile", methods=["GET", "POST", "PUT", "DELETE"])
def api_profile():
    profile = store.load_profile()
    payload = request.get_json(silent=True) or {}

    if request.method == "GET":
        return jsonify(profile_response(profile))

    if request.method == "POST":
        # Full replacement (handy for restoring a saved notebook)
        if isinstance(payload.get("profile"), dict):
            incoming = ensure_ids(payload["profile"])
            store.save_profile(incoming)
            return jsonify(profile_response(incoming))

        section = clean_str(payload.get("section"), 40)
        if section not in SECTIONS:
            return jsonify({"error": "Choose section: dictionary, triggers, or comforts."}), 400
        item = payload.get("item")
        if not isinstance(item, dict):
            return jsonify({"error": "An 'item' object is required."}), 400
        fields = SECTIONS[section]
        entry = {field: clean_str(item.get(field), 1000) for field in fields}
        if not all(entry.values()):
            return jsonify({"error": f"Both '{fields[0]}' and '{fields[1]}' are required."}), 400
        entry["id"] = new_id(section)
        profile[section].append(entry)
        store.save_profile(profile)
        return jsonify(profile_response(profile)), 201

    if request.method == "PUT":
        if isinstance(payload.get("child"), dict):
            incoming_child = profile.get("child", {})
            for field in ("name", "nickname", "age", "notes"):
                if field in payload["child"]:
                    incoming_child[field] = (
                        clean_str(payload["child"][field], 1000)
                        if field == "notes"
                        else clean_str(payload["child"][field], 120)
                    )
            profile["child"] = incoming_child
            store.save_profile(profile)
            return jsonify(profile_response(profile))

        section = clean_str(payload.get("section"), 40)
        item_id = clean_str(payload.get("id"), 64)
        item = payload.get("item")
        if section not in SECTIONS or not item_id or not isinstance(item, dict):
            return jsonify({"error": "Provide 'section', 'id', and 'item' to update."}), 400
        fields = SECTIONS[section]
        found = False
        for entry in profile[section]:
            if entry.get("id") == item_id:
                for field in fields:
                    if field in item:
                        entry[field] = clean_str(item[field], 1000)
                if not all(entry.get(field) for field in fields):
                    return jsonify({"error": "Fields cannot be empty."}), 400
                found = True
                break
        if not found:
            return jsonify({"error": "Entry not found."}), 404
        store.save_profile(profile)
        return jsonify(profile_response(profile))

    # DELETE
    section = clean_str(payload.get("section"), 40)
    item_id = clean_str(payload.get("id"), 64)
    if section not in SECTIONS or not item_id:
        return jsonify({"error": "Provide 'section' and 'id' to delete."}), 400
    before = len(profile[section])
    profile[section] = [e for e in profile[section] if e.get("id") != item_id]
    if len(profile[section]) == before:
        return jsonify({"error": "Entry not found."}), 404
    store.save_profile(profile)
    return jsonify(profile_response(profile))


if __name__ == "__main__":
    store.load_profile()  # seed the Aarav notebook + registry on first launch
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
