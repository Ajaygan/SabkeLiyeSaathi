"""SabkeLiyeSaathi — Offline Communication Co-Pilot for Autism & Down Syndrome.

A 100% local Flask app that talks only to a local Qwen model served by Ollama
(default) or LM Studio. No cloud APIs, no telemetry, no external assets.
"""

from __future__ import annotations

import copy
import json
import os
import re
import secrets
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROFILE_PATH = DATA_DIR / "child_profile.json"

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
LMSTUDIO_BASE = os.environ.get("LM_STUDIO_HOST", "http://localhost:1234").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

HEALTH_TIMEOUT = 2.0
LLM_TIMEOUT = 120.0

SECTIONS = {
    "dictionary": ("phrase", "meaning"),
    "triggers": ("trigger", "strategy"),
    "comforts": ("item", "kind"),
}

DEFAULT_PROFILE: Dict[str, Any] = {
    "child": {"name": "Aarav", "nickname": "Aaru", "age": 9, "notes": ""},
    "dictionary": [
        {
            "phrase": "Fan off, spider coming",
            "meaning": "The still fan blades look like spider legs when the fan is off; he feels scared of the shadow and wants light or reassurance.",
        },
        {
            "phrase": "Red car go bye-bye",
            "meaning": "Echoed from a favourite car video; means something he liked left suddenly and he was not ready for goodbye.",
        },
        {
            "phrase": "Amma bus yellow",
            "meaning": "A memory of the yellow school bus with Amma; asks for a bus ride or an outing with mother.",
        },
        {
            "phrase": "Kaathi adichu, door closed",
            "meaning": "Tamil for 'wind blew, door closed'; the slam startled him and he wants the door held gently.",
        },
        {
            "phrase": "Chocolate moon, night night",
            "meaning": "A bedtime rhyme line; means he is tired and wants the night lamp, soft square, and bedtime.",
        },
        {
            "phrase": "One more, then finished",
            "meaning": "Asks for one more turn before an activity ends, plus a predictable countdown and visual timer.",
        },
        {
            "phrase": "Nalla pai, Amma pouch",
            "meaning": "'Good bag, Amma's bag'; asks if we are going out and wants to bring the calm pouch.",
        },
        {
            "phrase": "Machine says beep, ears hurt",
            "meaning": "Names a sudden loud beep that hurts his ears; needs ear defenders, lower volume, or quiet.",
        },
    ],
    "triggers": [
        {
            "trigger": "Sudden loud noise (beeps, bus horn, door slam)",
            "strategy": "Offer ear defenders, lower your voice, move to a quieter spot, and show the 'quiet' card.",
        },
        {
            "trigger": "Abrupt routine change / surprise transition",
            "strategy": "Give a 5-minute warning with the visual timer, show the 4-step story card, and name each step aloud.",
        },
        {
            "trigger": "Ceiling fan switching off / sudden dark shadows",
            "strategy": "Turn on the warm lamp first, say clearly 'No spider, only fan', and let him check safely.",
        },
        {
            "trigger": "Crowded noisy room (assembly, school bus)",
            "strategy": "Move to the edge of the room, offer the soft felt square, breathe together, and allow a quiet break.",
        },
    ],
    "comforts": [
        {"item": "Aaru's calm pouch (ear defenders + soft felt square)", "kind": "Object"},
        {"item": "Yellow bus picture card", "kind": "Object"},
        {"item": "Bedtime song + warm night lamp", "kind": "Routine"},
        {"item": "5-minute countdown with visual timer", "kind": "Routine"},
    ],
}

CONTEXT_SYNONYMS = {
    "At Home": ["home", "amma", "fan", "door", "house", "kitchen", "lamp"],
    "At School": ["school", "class", "teacher", "assembly", "bus", "friends"],
    "Loud Noise": ["loud", "noise", "beep", "horn", "slam", "sound", "bell", "crowd"],
    "Routine Change": ["change", "routine", "surprise", "instead", "sudden", "cancel", "different"],
}

STOP_WORDS = {
    "the", "a", "an", "and", "or", "for", "to", "of", "in", "on", "is", "it",
    "with", "at", "off", "go", "my", "we", "you", "he", "she", "they", "this",
    "that", "said", "says", "coming", "then",
}

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["JSON_AS_ASCII"] = False


# --------------------------------------------------------------------------- #
# Local profile notebook (data/child_profile.json)
# --------------------------------------------------------------------------- #

def clean_str(value: Any, max_len: int = 2000) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:max_len]


def ensure_ids(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantee every dictionary/trigger/comfort entry has a stable id."""
    if not isinstance(profile.get("child"), dict):
        profile["child"] = copy.deepcopy(DEFAULT_PROFILE["child"])
    for section, fields in SECTIONS.items():
        items = profile.get(section)
        if not isinstance(items, list):
            items = []
        cleaned: List[Dict[str, Any]] = []
        for idx, raw in enumerate(items, start=1):
            if not isinstance(raw, dict):
                continue
            entry = {field: clean_str(raw.get(field)) for field in fields}
            entry["id"] = clean_str(raw.get("id"), 64) or f"{section[:3]}-{idx}"
            cleaned.append(entry)
        profile[section] = cleaned
    return profile


def save_profile(profile: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(ensure_ids(profile), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_path = tempfile.mkstemp(dir=str(DATA_DIR), prefix=".profile-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, PROFILE_PATH)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_profile() -> Dict[str, Any]:
    if not PROFILE_PATH.exists():
        seeded = copy.deepcopy(DEFAULT_PROFILE)
        save_profile(seeded)
        return ensure_ids(seeded)
    try:
        with PROFILE_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError("Profile root must be a JSON object")
        return ensure_ids(data)
    except (OSError, ValueError):
        # Never crash the app on a hand-edited broken file; keep a backup.
        try:
            PROFILE_PATH.replace(PROFILE_PATH.with_name("child_profile.json.bak"))
        except OSError:
            pass
        seeded = copy.deepcopy(DEFAULT_PROFILE)
        save_profile(seeded)
        return ensure_ids(seeded)


def new_id(section: str) -> str:
    return f"{section[:3]}-{secrets.token_hex(3)}"


# --------------------------------------------------------------------------- #
# Engine detection & local LLM client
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
    raw = str((payload or {}).get("language", "en")).strip().lower()
    return "ta" if raw in ("ta", "tamil", "ta-in") else "en"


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
            label = "100% OFFLINE • QWEN READY"
            detail = f"Connected to Ollama at {OLLAMA_BASE} with '{qwen}' ready on device."
        elif models:
            label = "QWEN MODEL NOT PULLED"
            detail = f"Ollama is running at {OLLAMA_BASE}, but no qwen2.5 model is available yet."
        else:
            label = "OLLAMA NOT DETECTED"
            detail = f"No Ollama server reachable at {OLLAMA_BASE}."
        return {
            "engine": "ollama",
            "ready": ready,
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
# Matching helpers
# --------------------------------------------------------------------------- #

def tokens(text: str) -> set:
    words = re.findall(r"[\w\u0b80-\u0bff]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS}


def normalize_phrase(text: str) -> str:
    return re.sub(r"[^a-z0-9\u0b80-\u0bff]+", " ", text.lower()).strip()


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


def language_instruction(language: str) -> str:
    if language == "ta":
        return (
            "Write 'meaning', 'reason', 'calm_response', 'title', 'calm_tip' and every story step "
            "in simple, warm Tamil script (தமிழ்). Keep 'confidence' as the English word HIGH, MEDIUM or UNSURE. "
            "Use short, literal sentences with no idioms, sarcasm, or metaphors."
        )
    return (
        "Write all text fields in simple, warm English. Use short, literal sentences with no idioms, "
        "sarcasm, or metaphors. Keep 'confidence' as HIGH, MEDIUM or UNSURE."
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    engine = get_engine()
    return jsonify(status_for_engine(engine))


@app.route("/api/decode", methods=["POST"])
def api_decode():
    payload = request.get_json(silent=True) or {}
    phrase = clean_str(payload.get("phrase"), 500)
    if not phrase:
        return jsonify({"error": "Please enter a phrase to decode."}), 400

    engine = get_engine(payload)
    language = get_language(payload)
    raw_context = payload.get("context", [])
    contexts = (
        [clean_str(c, 60) for c in raw_context if clean_str(c, 60)]
        if isinstance(raw_context, list)
        else ([clean_str(raw_context, 60)] if clean_str(raw_context, 60) else [])
    )
    profile = load_profile()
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
        f"{language_instruction(language)}\n\n"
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
        default_reason = (
            "Exact phrase found in " + name + "'s personal dictionary."
            if language == "en"
            else f"{name} இன் சொல்லகராதியில் இந்த வாக்கியம் உள்ளது."
        )
        reason = llm_reason if (source == "qwen" and llm_reason) else default_reason
    elif source == "qwen" and llm_meaning:
        meaning = llm_meaning
        reason = llm_reason or ("Based on the phrase and " + name + "'s notebook." if language == "en" else f"{name} இன் குறிப்பேட்டின் அடிப்படையில்.")
    else:
        meaning = (
            "The local Qwen model is not running, so I cannot interpret a new phrase yet. "
            "Use the calm response below and check " + name + "'s personal dictionary."
            if language == "en" else
            "உள்ளூர் Qwen மாதிரி இயங்கவில்லை, எனவே புதிய வாக்கியத்தை விளக்க முடியவில்லை. "
            + name + " இன் சொல்லகராதியைப் பார்க்கவும்."
        )
        confidence = "UNSURE"
        reason = (
            "Local model offline — on-device notebook fallback only."
            if language == "en" else "உள்ளூர் மாதிரி இணைக்கப்படவில்லை — குறிப்பேடு மட்டும்."
        )

    # Keep the fallback script short and literal — something a caregiver can say aloud.
    short_meaning = re.split(r"(?<=[.!?])\s+", dict_match["meaning"] if dict_match else meaning)[0][:150]

    if source == "qwen" and llm_response:
        calm_response = llm_response
    elif language == "ta":
        calm_response = (
            f"நான் உங்கள் சொற்களைக் கேட்டேன்: \"{phrase}\". "
            f"நான் நினைப்பது: {short_meaning} "
            "ஒன்றாக அமைதியாக இருப்போம். நான் உங்களுடன் இருக்கிறேன்."
        )
    else:
        calm_response = (
            f"I heard you say \"{phrase}\". "
            + (f"I think you mean: {short_meaning}" if dict_match else "I am here with you.")
            + " Let's go slowly and do this together."
        )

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


STORY_LABELS_EN = ["What changed", "What we will do", "How to stay calm", "What happens next"]
STORY_LABELS_TA = ["என்ன மாறிவிட்டது", "நாம் என்ன செய்வோம்", "எப்படி அமைதியாக இருப்போம்", "அடுத்து என்ன நடக்கும்"]


def template_story(change: str, profile: Dict[str, Any], language: str) -> Dict[str, Any]:
    child = profile.get("child", {})
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "your child"
    comfort_items = profile.get("comforts", [])
    comfort_strings = [c.get("item", "") for c in comfort_items if c.get("item")]
    objects = [c.get("item", "") for c in comfort_items if c.get("kind", "").lower() != "routine"] or comfort_strings
    routines = [c.get("item", "") for c in comfort_items if c.get("kind", "").lower() == "routine"] or comfort_strings
    object_text = objects[0] if objects else "a favourite comfort item"
    routine_text = " and ".join(routines[:2]) if routines else "the usual routine"
    strategy = profile.get("triggers", [{}])[0].get("strategy", "") if profile.get("triggers") else ""

    if language == "ta":
        return {
            "title": "மாற்றத்தைப் பற்றிய சிறு கதை",
            "steps": [
                {"label": STORY_LABELS_TA[0], "text": f"இன்று ஒரு மாற்றம் உள்ளது: {change}. இது எதிர்பாராத மாற்றம்; அது கடினமாக உணரலாம்.", "visual_cue": "புதிய திட்டம்"},
                {"label": STORY_LABELS_TA[1], "text": f"நாம் ஒவ்வொரு படியாகவும் ஒன்றாகச் செய்வோம். {name} கையில் {object_text} எடுத்துக்கொள்ளலாம்.", "visual_cue": "ஒரு படி"},
                {"label": STORY_LABELS_TA[2], "text": f"அமைதியாக இருக்க {object_text} உதவும். {strategy} தேவையெனில் சிறு ஓய்வு எடுத்துக்கொள்வோம்.", "visual_cue": "அமைதி கருவிகள்"},
                {"label": STORY_LABELS_TA[3], "text": f"இதன் பிறகு வழக்கமான நேரத்திற்குத் திரும்புவோம்: {routine_text}. பிறகு ஓய்வு எடுத்துக்கொள்ளலாம்.", "visual_cue": "வழக்கம் திரும்பும்"},
            ],
            "calm_tip": "மாற்றத்திற்கு ஐந்து நிமிடங்கள் முன்கூட்டியே எச்சரித்து, ஒவ்வொரு படியையும் எளிய சொற்களில் சொல்லுங்கள்.",
        }
    return {
        "title": "A Little Story About a Change",
        "steps": [
            {"label": STORY_LABELS_EN[0], "text": f"Today is different: {change}. It is a surprise, and surprises can feel hard.", "visual_cue": "New plan"},
            {"label": STORY_LABELS_EN[1], "text": f"We will take one small step at a time, together. {name} can bring {object_text}.", "visual_cue": "One step"},
            {"label": STORY_LABELS_EN[2], "text": f"To stay calm we can use {object_text}. {strategy} We can ask for a short quiet break.", "visual_cue": "Calm tools"},
            {"label": STORY_LABELS_EN[3], "text": f"After this we go back to what we usually do: {routine_text}. Then we can rest.", "visual_cue": "Back to routine"},
        ],
        "calm_tip": "Give a 5-minute warning before the change and read these four steps aloud in short, literal sentences.",
    }


@app.route("/api/story", methods=["POST"])
def api_story():
    payload = request.get_json(silent=True) or {}
    change = clean_str(payload.get("change"), 600)
    if not change:
        return jsonify({"error": "Please describe the schedule change."}), 400

    engine = get_engine(payload)
    language = get_language(payload)
    profile = load_profile()
    child = profile.get("child", {})
    name = clean_str(child.get("nickname") or child.get("name"), 60) or "the child"
    comforts_text = "\n".join(
        f'- {c.get("item", "")} ({c.get("kind", "Comfort")})' for c in profile.get("comforts", [])
    )
    triggers_text = "\n".join(f'- {t.get("trigger", "")}' for t in profile.get("triggers", []))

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
        f"{language_instruction(language)}\n"
        "If Tamil is requested, translate the four 'label' values into natural simple Tamil too.\n\n"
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
    labels = STORY_LABELS_TA if language == "ta" else STORY_LABELS_EN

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


@app.route("/api/profile", methods=["GET", "POST", "PUT", "DELETE"])
def api_profile():
    profile = load_profile()
    payload = request.get_json(silent=True) or {}

    if request.method == "GET":
        return jsonify(profile)

    if request.method == "POST":
        # Full replacement (handy for restoring a saved notebook)
        if isinstance(payload.get("profile"), dict):
            incoming = ensure_ids(payload["profile"])
            save_profile(incoming)
            return jsonify(incoming)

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
        save_profile(profile)
        return jsonify(profile), 201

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
            save_profile(profile)
            return jsonify(profile)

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
        save_profile(profile)
        return jsonify(profile)

    # DELETE
    section = clean_str(payload.get("section"), 40)
    item_id = clean_str(payload.get("id"), 64)
    if section not in SECTIONS or not item_id:
        return jsonify({"error": "Provide 'section' and 'id' to delete."}), 400
    before = len(profile[section])
    profile[section] = [e for e in profile[section] if e.get("id") != item_id]
    if len(profile[section]) == before:
        return jsonify({"error": "Entry not found."}), 404
    save_profile(profile)
    return jsonify(profile)


if __name__ == "__main__":
    load_profile()  # seed data/child_profile.json on first launch
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
