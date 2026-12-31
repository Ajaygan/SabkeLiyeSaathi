"""On-device settings, child-profile registry and per-child JSON notebooks.

Everything lives under ``data/`` and is written atomically. The seeded Aarav
profile keeps its original home (``data/child_profile.json``); every additional
child gets a separate file under ``data/profiles/``. Adding a language or a
child never requires changes to the Flask routes.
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

import i18n

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROFILES_DIR = DATA_DIR / "profiles"
REGISTRY_PATH = DATA_DIR / "profiles.json"
SETTINGS_PATH = DATA_DIR / "settings.json"
LEGACY_PROFILE_PATH = DATA_DIR / "child_profile.json"

DEFAULT_PROFILE_ID = "aarav"

SECTIONS = {
    "dictionary": ("phrase", "meaning"),
    "triggers": ("trigger", "strategy"),
    "comforts": ("item", "kind"),
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "language": i18n.DEFAULT_LANGUAGE,
    "care_mode": "single",
    "active_profile_id": DEFAULT_PROFILE_ID,
    "engine": "ollama",
    "theme": "light",
    "onboarded": False,
}

SETTINGS_KEYS = frozenset(DEFAULT_SETTINGS)
CARE_MODES = frozenset(("single", "multi"))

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


# --------------------------------------------------------------------------- #
# Small shared helpers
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


def new_id(section: str) -> str:
    return f"{section[:3]}-{secrets.token_hex(3)}"


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return copy.deepcopy(default)
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        # Keep a backup of a hand-edited broken file, then start fresh.
        try:
            path.replace(path.with_name(path.name + ".bak"))
        except OSError:
            pass
        return copy.deepcopy(default)


# --------------------------------------------------------------------------- #
# Settings (language, care mode, first-launch flag)
# --------------------------------------------------------------------------- #

def load_settings() -> Dict[str, Any]:
    raw = _read_json(SETTINGS_PATH, DEFAULT_SETTINGS)
    if not isinstance(raw, dict):
        raw = {}
    settings = dict(DEFAULT_SETTINGS)
    settings.update({k: v for k, v in raw.items() if k in SETTINGS_KEYS})
    settings["language"] = i18n.normalize_language(settings["language"])
    if settings["care_mode"] not in CARE_MODES:
        settings["care_mode"] = "single"
    if settings["engine"] not in ("ollama", "lmstudio"):
        settings["engine"] = "ollama"
    if settings["theme"] not in ("light", "dark"):
        settings["theme"] = "light"
    settings["onboarded"] = bool(settings["onboarded"])
    settings["active_profile_id"] = active_id()
    return settings


def save_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    current = load_settings()
    if isinstance(patch, dict):
        for key in SETTINGS_KEYS:
            if key in patch and key != "active_profile_id":
                current[key] = patch[key]
    current["language"] = i18n.normalize_language(current["language"])
    if current["care_mode"] not in CARE_MODES:
        current["care_mode"] = "single"
    if current["engine"] not in ("ollama", "lmstudio"):
        current["engine"] = "ollama"
    if current["theme"] not in ("light", "dark"):
        current["theme"] = "light"
    current["onboarded"] = bool(current["onboarded"])
    current["active_profile_id"] = active_id()
    _atomic_json(SETTINGS_PATH, current)
    return current


# --------------------------------------------------------------------------- #
# Registry of child profiles
# --------------------------------------------------------------------------- #

def _entry_for(profile_id: str, profile: Dict[str, Any], file_path: Path) -> Dict[str, Any]:
    child = profile.get("child", {})
    return {
        "id": profile_id,
        "name": clean_str(child.get("name"), 120),
        "nickname": clean_str(child.get("nickname"), 120),
        "age": clean_str(child.get("age"), 20),
        "file": file_path.relative_to(BASE_DIR).as_posix(),
    }


def _seed_registry() -> Dict[str, Any]:
    legacy = _read_json(LEGACY_PROFILE_PATH, DEFAULT_PROFILE)
    if not isinstance(legacy, dict):
        legacy = copy.deepcopy(DEFAULT_PROFILE)
    profile = ensure_ids(legacy)
    if not LEGACY_PROFILE_PATH.exists():
        _atomic_json(LEGACY_PROFILE_PATH, profile)
    registry = {
        "active_id": DEFAULT_PROFILE_ID,
        "profiles": [_entry_for(DEFAULT_PROFILE_ID, profile, LEGACY_PROFILE_PATH)],
    }
    _atomic_json(REGISTRY_PATH, registry)
    return registry


def load_registry() -> Dict[str, Any]:
    raw = _read_json(REGISTRY_PATH, None)
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), list) or not raw["profiles"]:
        return _seed_registry()
    entries: List[Dict[str, Any]] = []
    for raw_entry in raw["profiles"]:
        if not isinstance(raw_entry, dict):
            continue
        pid = clean_str(raw_entry.get("id"), 64)
        if not pid:
            continue
        entries.append(
            {
                "id": pid,
                "name": clean_str(raw_entry.get("name"), 120),
                "nickname": clean_str(raw_entry.get("nickname"), 120),
                "age": clean_str(raw_entry.get("age"), 20),
                "file": clean_str(raw_entry.get("file"), 200),
            }
        )
    if not entries:
        return _seed_registry()
    active = clean_str(raw.get("active_id"), 64)
    if active not in {e["id"] for e in entries}:
        active = entries[0]["id"]
    return {"active_id": active, "profiles": entries}


def save_registry(registry: Dict[str, Any]) -> Dict[str, Any]:
    _atomic_json(REGISTRY_PATH, registry)
    return registry


def active_id() -> str:
    return load_registry()["active_id"]


def _find(registry: Dict[str, Any], profile_id: Optional[str]) -> Dict[str, Any]:
    wanted = clean_str(profile_id, 64) or registry["active_id"]
    for entry in registry["profiles"]:
        if entry["id"] == wanted:
            return entry
    return registry["profiles"][0]


def _safe_path(entry: Dict[str, Any]) -> Path:
    candidate = (BASE_DIR / entry["file"]).resolve()
    if DATA_DIR.resolve() not in candidate.parents:
        raise ValueError("Profile file must live inside data/")
    return candidate


def path_label(profile_id: Optional[str] = None) -> str:
    registry = load_registry()
    entry = _find(registry, profile_id)
    try:
        return _safe_path(entry).relative_to(BASE_DIR).as_posix()
    except ValueError:
        return "data/child_profile.json"


def load_profile(profile_id: Optional[str] = None) -> Dict[str, Any]:
    registry = load_registry()
    entry = _find(registry, profile_id)
    path = _safe_path(entry)
    default = copy.deepcopy(DEFAULT_PROFILE if entry["id"] == DEFAULT_PROFILE_ID else {})
    if default:
        default = ensure_ids(default)
    else:
        default = ensure_ids({"child": {}, "dictionary": [], "triggers": [], "comforts": []})
    raw = _read_json(path, default)
    source = raw if isinstance(raw, dict) else default
    profile = ensure_ids(source)
    if source is default or profile != source:
        save_profile(profile, entry["id"])
    return profile


def save_profile(profile: Dict[str, Any], profile_id: Optional[str] = None) -> Dict[str, Any]:
    registry = load_registry()
    entry = _find(registry, profile_id)
    cleaned = ensure_ids(profile)
    _atomic_json(_safe_path(entry), cleaned)
    # Keep the switcher labels in sync with the notebook itself.
    for item in registry["profiles"]:
        if item["id"] == entry["id"]:
            child = cleaned.get("child", {})
            item["name"] = clean_str(child.get("name"), 120)
            item["nickname"] = clean_str(child.get("nickname"), 120)
            item["age"] = clean_str(child.get("age"), 20)
            break
    save_registry(registry)
    return cleaned


def list_profiles() -> Dict[str, Any]:
    registry = load_registry()
    return {"active_id": registry["active_id"], "profiles": registry["profiles"]}


def display_name(entry: Dict[str, Any]) -> str:
    return entry.get("nickname") or entry.get("name") or entry.get("id", "child")


def set_active_profile(profile_id: str) -> Dict[str, Any]:
    registry = load_registry()
    entry = _find(registry, profile_id)
    if entry["id"] != registry["active_id"]:
        registry["active_id"] = entry["id"]
        save_registry(registry)
    settings = load_settings()
    _atomic_json(SETTINGS_PATH, settings)
    return list_profiles()


def create_profile(name: str, nickname: str = "", age: Any = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    registry = load_registry()
    profile_id = f"child-{secrets.token_hex(4)}"
    while any(e["id"] == profile_id for e in registry["profiles"]):
        profile_id = f"child-{secrets.token_hex(4)}"
    path = PROFILES_DIR / f"{profile_id}.json"
    profile = ensure_ids(
        {
            "child": {"name": clean_str(name, 120), "nickname": clean_str(nickname, 120), "age": clean_str(age, 20), "notes": ""},
            "dictionary": [],
            "triggers": [],
            "comforts": [],
        }
    )
    _atomic_json(path, profile)
    entry = _entry_for(profile_id, profile, path)
    registry["profiles"].append(entry)
    registry["active_id"] = profile_id
    save_registry(registry)
    save_settings({})
    return entry, profile


def delete_profile(profile_id: str) -> Dict[str, Any]:
    registry = load_registry()
    entry = _find(registry, profile_id)
    if len(registry["profiles"]) <= 1:
        raise ValueError("KEEP_LAST_PROFILE")
    if entry["id"] not in {e["id"] for e in registry["profiles"]}:
        raise KeyError(profile_id)
    registry["profiles"] = [e for e in registry["profiles"] if e["id"] != entry["id"]]
    if registry["active_id"] == entry["id"]:
        registry["active_id"] = registry["profiles"][0]["id"]
    save_registry(registry)
    if entry["id"] != DEFAULT_PROFILE_ID:
        try:
            _safe_path(entry).unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
    save_settings({})
    return list_profiles()
