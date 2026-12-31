"""Scalable on-device i18n registry shared by the Flask backend and frontend.

Adding a regional Indian language requires only two local files:
  1. an entry in static/locales/languages.json
  2. a static/locales/<code>.json file with translated UI + output strings

Any key missing from a locale automatically falls back to English, so partial
translations never break the interface.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

LOCALES_DIR = Path(__file__).resolve().parent / "static" / "locales"
LANGUAGES: List[Dict[str, str]] = json.loads(
    (LOCALES_DIR / "languages.json").read_text(encoding="utf-8")
)
LANGUAGE_BY_CODE: Dict[str, Dict[str, str]] = {lang["code"]: lang for lang in LANGUAGES}
DEFAULT_LANGUAGE = "en"

_STRING_CACHE: Dict[str, Dict[str, str]] = {}


def load_strings(code: str) -> Dict[str, str]:
    """Load a locale JSON file (cached, with English fallback)."""
    if code in _STRING_CACHE:
        return _STRING_CACHE[code]
    path = LOCALES_DIR / f"{code}.json"
    if not path.exists():
        return load_strings(DEFAULT_LANGUAGE)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        strings = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        strings = {}
    _STRING_CACHE[code] = strings
    return strings


def normalize_language(raw: Any) -> str:
    """Resolve a code, language name or native name to a supported locale code."""
    if raw is None:
        return DEFAULT_LANGUAGE
    value = str(raw).strip().lower()
    if not value:
        return DEFAULT_LANGUAGE
    if value in LANGUAGE_BY_CODE:
        return value
    base = value.split("-")[0].split("_")[0]
    if base in LANGUAGE_BY_CODE:
        return base
    for code, meta in LANGUAGE_BY_CODE.items():
        if value in (meta.get("english", "").lower(), meta.get("native", "").lower()):
            return code
    return DEFAULT_LANGUAGE


def t(language: str, key: str, **variables: Any) -> str:
    """Translate a key into the requested language, falling back to English."""
    code = normalize_language(language)
    strings = load_strings(code)
    template = strings.get(key)
    if template is None:
        template = load_strings(DEFAULT_LANGUAGE).get(key, "")
    if not variables:
        return template
    try:
        return template.format(**variables)
    except (KeyError, ValueError, IndexError):
        return template


def language_instruction(language: str) -> str:
    """Prompt instruction telling Qwen which language/script to write in."""
    code = normalize_language(language)
    if code == "en":
        return (
            "Write all text fields in simple, warm English. Use short, literal sentences with "
            "no idioms, sarcasm, or metaphors. Keep 'confidence' as HIGH, MEDIUM or UNSURE."
        )
    meta = LANGUAGE_BY_CODE[code]
    return (
        f"Write 'meaning', 'reason', 'calm_response', 'title', 'calm_tip', all four story "
        f"step labels, step texts and visual cues in simple, warm {meta['english']} "
        f"({meta['native']}) using the {meta['script']} script. "
        "Keep 'confidence' as the English word HIGH, MEDIUM or UNSURE. "
        "Use short, literal sentences with no idioms, sarcasm, or metaphors."
    )


def story_labels(language: str) -> List[str]:
    code = normalize_language(language)
    return [t(code, f"backend.label_{i}") for i in range(1, 5)]
