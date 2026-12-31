"""Local-only Qwen client (Ollama / LM Studio) and transcript triple extractor.

Used by the Flask app, by ``ingest_transcripts.py`` and nowhere else. No cloud
API, no telemetry; both endpoints are localhost.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import requests

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
LMSTUDIO_BASE = os.environ.get("LM_STUDIO_HOST", "http://localhost:1234").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

HEALTH_TIMEOUT = 2.0
LLM_TIMEOUT = 120.0


def clean_str(value: Any, max_len: int = 2000) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:max_len]


def status_for_engine(engine: str) -> Dict[str, Any]:
    """Ping the chosen local server. Always returns a JSON-safe status dict."""
    if engine == "lmstudio":
        try:
            resp = requests.get(f"{LMSTUDIO_BASE}/v1/models", timeout=HEALTH_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            models = [clean_str(m.get("id") or m.get("name"), 120) for m in data.get("data", []) if isinstance(m, dict)]
            models = [m for m in models if m]
            qwen = next((m for m in models if "qwen2.5" in m.lower()), "")
            ready = bool(models)
            model = qwen or (models[0] if models else "")
            return {
                "engine": "lmstudio", "ready": ready, "status_key": "ready" if ready else "lm_off",
                "model": model, "endpoint": LMSTUDIO_BASE,
                "label": "100% OFFLINE • QWEN READY" if ready else "LM STUDIO NOT DETECTED",
                "command": "Load a qwen2.5 model in LM Studio → Developer → Local Server → Start Server",
                "detail": f"Connected to LM Studio at {LMSTUDIO_BASE} with '{model}' loaded."
                if ready else f"Could not find a loaded model at {LMSTUDIO_BASE}. Start the local server in LM Studio.",
                "models": models,
            }
        except (requests.RequestException, ValueError):
            return {
                "engine": "lmstudio", "ready": False, "status_key": "lm_off", "model": "",
                "endpoint": LMSTUDIO_BASE, "label": "LM STUDIO NOT DETECTED",
                "command": "Load a qwen2.5 model in LM Studio → Developer → Local Server → Start Server",
                "detail": f"No LM Studio server reachable at {LMSTUDIO_BASE}.", "models": [],
            }

    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=HEALTH_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        models = [clean_str(m.get("name") or m.get("model"), 120) for m in data.get("models", []) if isinstance(m, dict)]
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
            "engine": "ollama", "ready": ready, "status_key": status_key, "model": qwen,
            "endpoint": OLLAMA_BASE, "label": label, "command": f"ollama pull {OLLAMA_MODEL}",
            "detail": detail, "models": models,
        }
    except (requests.RequestException, ValueError):
        return {
            "engine": "ollama", "ready": False, "status_key": "ollama_off", "model": "",
            "endpoint": OLLAMA_BASE, "label": "OLLAMA NOT DETECTED", "command": f"ollama pull {OLLAMA_MODEL}",
            "detail": f"No Ollama server reachable at {OLLAMA_BASE}. Start Ollama, then pull {OLLAMA_MODEL}.",
            "models": [],
        }


def call_llm(messages: List[Dict[str, str]], engine: str = "ollama",
             max_tokens: int = 700) -> Tuple[Optional[str], Optional[str]]:
    """Call the local model and return (text, error)."""
    try:
        if engine == "lmstudio":
            model = status_for_engine("lmstudio").get("model") or "qwen2.5"
            resp = requests.post(
                f"{LMSTUDIO_BASE}/v1/chat/completions",
                json={"model": model, "messages": messages, "temperature": 0.2,
                      "max_tokens": max_tokens, "stream": False},
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content", "")
            return (clean_str(content, 20000) or None), None
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False, "format": "json",
                  "options": {"temperature": 0.2, "num_predict": max_tokens}},
            timeout=LLM_TIMEOUT,
        )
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
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth, in_string, escaped = 0, False, False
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
    return None


TRIPLE_SYSTEM = (
    "You extract caregiver communication patterns from transcripts. "
    "Find moments where an autistic or Down syndrome child communicates with a repeated phrase, "
    "echolalia, gesture or behaviour, and where a caregiver responds calmly. "
    "Reply with ONLY one valid JSON object, no markdown: "
    '{"triples": [{"context": "what was happening", '
    '"communication_cue": "the child\'s exact phrase or cue", '
    '"calm_response": "the literal, warm response the caregiver can say aloud"}]}. '
    "Use short, literal sentences. Do not diagnose or invent clinical claims. "
    "Return an empty list if no clear pattern exists."
)


def _heuristic_triples(text: str) -> List[Dict[str, str]]:
    """Offline fallback parser for labelled text blocks (no model needed)."""
    labels = {
        "context": ("context:", "situation:", " situation: "),
        "communication_cue": ("cue:", "communication cue:", "phrase:", "child:"),
        "calm_response": ("response:", "calm response:", "caregiver:", "parent:"),
    }
    blocks = re.split(r"\n\s*(?:---+|\*\*\*+)\s*\n|\n\s*\n", text)
    triples: List[Dict[str, str]] = []
    for block in blocks:
        current: Dict[str, str] = {}
        for line in block.splitlines():
            low = line.strip().lower()
            for field, prefixes in labels.items():
                if low.startswith(prefixes):
                    current[field] = line.split(":", 1)[1].strip()
                    break
        if all(current.get(key) for key in labels):
            triples.append(current)
    return triples


def extract_triples(text: str, engine: str = "ollama", use_llm: bool = True) -> List[Dict[str, str]]:
    """Extract {context, communication_cue, calm_response} triples from raw text."""
    cleaned = []
    if use_llm:
        raw, _ = call_llm(
            [{"role": "system", "content": TRIPLE_SYSTEM},
             {"role": "user", "content": text[:16000]}],
            engine, max_tokens=1200,
        )
        parsed = extract_json(raw)
        if parsed and isinstance(parsed.get("triples"), list):
            cleaned = [
                {
                    "context": clean_str(t.get("context"), 800),
                    "communication_cue": clean_str(t.get("communication_cue"), 300),
                    "calm_response": clean_str(t.get("calm_response"), 800),
                }
                for t in parsed["triples"]
                if isinstance(t, dict) and t.get("communication_cue") and t.get("calm_response")
            ]
    if not cleaned:
        cleaned = _heuristic_triples(text)
    return cleaned
