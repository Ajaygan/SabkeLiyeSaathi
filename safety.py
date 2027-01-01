"""Caregiver-safe wording guardrail for local LLM output (no cloud, no model).

The vector store is the single source of truth for behavioral patterns. On the
few paths where the local Qwen model *adds* wording (low-confidence meaning,
4-step story cards), this module screens that text before it reaches a caregiver.

It is a transparent, deterministic heuristic — not a medical safety guarantee.
When a clinical, diagnostic or behaviour-shaming term appears, the offending
text is dropped and the store-derived / template wording is shown instead. The
API reports the flags so the UI can say what happened (responsible-AI pillar:
transparency + safety).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Tuple

# (flag, terms) — Latin-script terms plus a small set of common Indic terms.
FLAG_TERMS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("clinical", (
        "diagnos", "disorder", "symptom", "syndrome", "treatment", "therapy",
        "medication", "prescri", "dosage", "dose of", " cure", "cured",
        "clinician", "psychiatr", " autistic", "adhd", "mental illness",
        "रोग", "बीमार", "इलाज", "दवा", "நோய்", "மருந்து", "রোগ",
        "ওষুধ", "ఔషధ", "జబ్బు", "ರೋಗ", "ಔಷಧ", "രോഗ", "ഔഷധ",
        "રોગ", "દવા", "ରୋଗ", "ଔଷଧ", "ਬਿਮਾਰ", "ਦਵਾਈ", "بیماری", "دوا",
    )),
    ("judgemental", (
        "naughty", "misbehav", "tantrum", "bad behaviour", "bad behavior",
        "refuses to", "must stop", "should stop", "is wrong", "won't listen",
        "manipulat", "attention seeking", "suffers from", "normal child",
        "शरारती", "அடம்", "অবাধ্য", "ಅವಿಧೇಯ", "അനുസരണ",
    )),
)


def flags_for(text: str) -> List[str]:
    """Return sorted flag names found in ``text`` (case-insensitive)."""
    lowered = str(text or "").lower()
    return sorted({name for name, terms in FLAG_TERMS if any(term in lowered for term in terms)})


def screen(text: str) -> Dict[str, Any]:
    """Screen one piece of LLM wording. ``accepted`` text is safe to display."""
    flags = flags_for(text)
    return {"accepted": "" if flags else str(text or ""), "flags": flags,
            "screened": bool(flags), "checked": True}


def screen_story(story: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    """Replace any unsafe LLM story field with its vector-store/template equivalent."""
    flags: set = set()
    checked = False
    for key in ("title", "calm_tip"):
        result = screen(story.get(key, ""))
        checked = True
        if result["screened"]:
            flags.update(result["flags"])
            story[key] = fallback.get(key, "")
    steps = story.get("steps") or []
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        fallback_step = (fallback.get("steps") or [{}] * 4)[min(idx, 3)] if fallback.get("steps") else {}
        for key in ("label", "text", "visual_cue"):
            result = screen(step.get(key, ""))
            checked = True
            if result["screened"]:
                flags.update(result["flags"])
                step[key] = fallback_step.get(key, step.get(key, ""))
    return {"story": story, "safety": {"checked": checked, "screened": bool(flags),
                                       "flags": sorted(flags)}}


def merge(screens: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine several screen results into one API-level safety object."""
    items = list(screens)
    return {"checked": any(s.get("checked") for s in items),
            "screened": any(s.get("screened") for s in items),
            "flags": sorted({flag for s in items for flag in s.get("flags", [])})}


def short(text: str, limit: int = 500) -> str:
    """Whitespace-normalising helper shared with story/decode endpoints."""
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]
