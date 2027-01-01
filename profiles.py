"""Settings, care mode and child profiles — all inside the vector store's DB.

No runtime JSON files: :mod:`vector_store` owns the SQLite state and profiles
tables that sit next to the FAISS index in ``data/vector_store/``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import i18n
import vector_store as vs

DEFAULT_PROFILE_ID = "aarav"
SETTINGS_KEYS = ("language", "care_mode", "active_profile_id", "engine", "theme", "onboarded", "text_scale")
TEXT_SCALES = ("normal", "large", "larger")
CARE_MODES = frozenset(("single", "multi"))
SECTIONS = {"dictionary": ("phrase", "meaning"), "triggers": ("trigger", "strategy"), "comforts": ("item", "kind")}

DEFAULTS: Dict[str, Any] = {
    "language": i18n.DEFAULT_LANGUAGE,
    "care_mode": "single",
    "active_profile_id": DEFAULT_PROFILE_ID,
    "engine": "ollama",
    "theme": "light",
    "onboarded": False,
    "text_scale": "normal",
}

STATE_PREFIX = "settings."


def clean_str(value: Any, max_len: int = 2000) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:max_len]


def ensure_ids(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Compatibility helper for API payloads that used list-shaped notebooks."""
    return profile


def new_id(section: str) -> str:
    return vs.new_id(section[:3])


def _read(key: str) -> Any:
    return vs.get_state(STATE_PREFIX + key, DEFAULTS[key])


def _validate(settings: Dict[str, Any]) -> Dict[str, Any]:
    settings["language"] = i18n.normalize_language(settings["language"])
    if settings["care_mode"] not in CARE_MODES:
        settings["care_mode"] = "single"
    if settings["engine"] not in ("ollama", "lmstudio"):
        settings["engine"] = "ollama"
    if settings["theme"] not in ("light", "dark"):
        settings["theme"] = "light"
    settings["onboarded"] = str(settings["onboarded"]).lower() in ("true", "1", "yes")
    if settings["text_scale"] not in TEXT_SCALES:
        settings["text_scale"] = "normal"
    settings["active_profile_id"] = active_id()
    return settings


def load_settings() -> Dict[str, Any]:
    return _validate({key: _read(key) for key in SETTINGS_KEYS})


def save_settings(patch: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(patch, dict):
        for key in SETTINGS_KEYS:
            if key in patch and key != "active_profile_id":
                value = patch[key]
                vs.set_state(STATE_PREFIX + key, "true" if value is True else ("false" if value is False else str(value)))
    return load_settings()


# --------------------------------------------------------------------------- #
# Child profiles (metadata rows in the same store)
# --------------------------------------------------------------------------- #

def _entry(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"], "name": row["name"], "nickname": row["nickname"], "age": row["age"],
        "file": path_label(),
    }


def _seed_profile() -> None:
    vs.add_profile(DEFAULT_PROFILE_ID, "Aarav", "Aaru", "9", "")
    vs.set_state("active_profile_id", DEFAULT_PROFILE_ID)


def load_registry() -> Dict[str, Any]:
    entries = [_entry(row) for row in vs.list_profiles()]
    if not entries:
        _seed_profile()
        entries = [_entry(row) for row in vs.list_profiles()]
    active = clean_str(vs.get_state("active_profile_id", ""), 64)
    if active not in {e["id"] for e in entries}:
        active = entries[0]["id"]
        vs.set_state("active_profile_id", active)
    return {"active_id": active, "profiles": entries}


def active_id() -> str:
    return load_registry()["active_id"]


def path_label(profile_id: Optional[str] = None) -> str:
    """The one on-device store label shown in the UI."""
    return vs.stats()["store"]


def display_name(entry: Dict[str, Any]) -> str:
    return entry.get("nickname") or entry.get("name") or entry.get("id", "child")


def list_profiles() -> Dict[str, Any]:
    registry = load_registry()
    return {"active_id": registry["active_id"], "profiles": registry["profiles"]}


def load_profile(profile_id: Optional[str] = None) -> Dict[str, Any]:
    """Child metadata from the store; behavioral records come from memory.notebook_view."""
    registry = load_registry()
    wanted = clean_str(profile_id, 64) or registry["active_id"]
    row = vs.get_profile(wanted) or vs.get_profile(registry["active_id"])
    if row is None:
        return {"child": {"name": "", "nickname": "", "age": "", "notes": ""}}
    return {"child": {"name": row["name"], "nickname": row["nickname"], "age": row["age"], "notes": row["notes"]}}


def save_profile(profile: Dict[str, Any], profile_id: Optional[str] = None) -> Dict[str, Any]:
    child = (profile or {}).get("child", {})
    vs.update_profile(profile_id or active_id(), {
        "name": clean_str(child.get("name"), 120),
        "nickname": clean_str(child.get("nickname"), 120),
        "age": clean_str(child.get("age"), 20),
        "notes": clean_str(child.get("notes"), 1000),
    })
    return load_profile(profile_id)


def set_active_profile(profile_id: str) -> Dict[str, Any]:
    registry = load_registry()
    if profile_id in {e["id"] for e in registry["profiles"]}:
        vs.set_state("active_profile_id", profile_id)
    return list_profiles()


def create_profile(name: str, nickname: str = "", age: Any = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    profile_id = vs.new_id("child")
    vs.add_profile(profile_id, clean_str(name, 120), clean_str(nickname, 120), clean_str(age, 20))
    vs.set_state("active_profile_id", profile_id)
    entry = next(e for e in list_profiles()["profiles"] if e["id"] == profile_id)
    return entry, load_profile(profile_id)


def delete_profile(profile_id: str) -> Dict[str, Any]:
    if len(vs.list_profiles()) <= 1:
        raise ValueError("KEEP_LAST_PROFILE")
    if vs.get_profile(profile_id) is None:
        raise KeyError(profile_id)
    vs.delete_profile(profile_id)
    return list_profiles()
