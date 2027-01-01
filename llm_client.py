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
PROBE_TIMEOUT = 20.0
# Qwen3-style reasoning models may emit <think> sections before the answer.
THINK_TAG = re.compile(r"<think>.*?</think>", flags=re.S | re.I)
RETRY_STATUS = (400, 404, 422, 503)


def error_detail(resp: Any) -> str:
    """Human-readable reason from an OpenAI-compatible error body."""
    try:
        data = resp.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            msg = clean_str(err.get("message") or err.get("code"), 400)
        else:
            msg = clean_str(err or (data.get("message") if isinstance(data, dict) else ""), 400)
        if msg:
            return msg
    except (ValueError, AttributeError, TypeError):
        pass
    return clean_str(getattr(resp, "reason", ""), 200) or f"HTTP {getattr(resp, 'status_code', '?')}"


def network_error(exc: Exception, endpoint: str) -> str:
    """Short, actionable message instead of a requests traceback."""
    if isinstance(exc, requests.Timeout):
        return f"Local model timed out at {endpoint}. Check that the model is loaded."
    if isinstance(exc, requests.ConnectionError):
        return f"Local model server unreachable at {endpoint}. Start its local server first."
    return f"Local model request failed at {endpoint}: {clean_str(str(exc), 200)}"


def chat_content(data: Any) -> str:
    """Extract text from chat/completion payloads of several local servers."""
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    first = choices[0]
    message = first.get("message") or first.get("delta") or {}
    if not isinstance(message, dict):
        message = {}
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(clean_str(part.get("text"), 20000)
                           for part in content if isinstance(part, dict) and part.get("text"))
    if not content:
        content = first.get("text") or ""
    text = THINK_TAG.sub("", clean_str(content, 20000)).strip()
    return text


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
            entries = [m for m in data.get("data", []) if isinstance(m, dict)]
            models = [clean_str(m.get("id") or m.get("name"), 120) for m in entries]
            models = [m for m in models if m]
            loaded = [clean_str(m.get("id") or m.get("name"), 120) for m in entries
                      if str(m.get("state", "")).lower() == "loaded" or m.get("loaded") is True]
            loaded = [m for m in loaded if m]
            qwen_loaded = next((m for m in loaded if "qwen2.5" in m.lower()), "")
            qwen = qwen_loaded or next((m for m in models if "qwen2.5" in m.lower()), "")
            ready = bool(models)
            model = qwen or (loaded[0] if loaded else (models[0] if models else ""))
            return {
                "engine": "lmstudio", "ready": ready, "status_key": "ready" if ready else "lm_off",
                "model": model, "endpoint": LMSTUDIO_BASE,
                "label": "100% OFFLINE • QWEN READY" if ready else "LM STUDIO NOT DETECTED",
                "command": "Load a qwen2.5 model in LM Studio → Developer → Local Server → Start Server",
                "detail": (
                    f"Connected to LM Studio at {LMSTUDIO_BASE}; '{model}' is loaded and ready."
                    if model and model in loaded else
                    f"Connected to LM Studio at {LMSTUDIO_BASE}; '{model}' is listed but may not be loaded. "
                    "Load a qwen2.5 model in LM Studio, then press Check Now to test generation."
                ) if ready else f"Could not find a loaded model at {LMSTUDIO_BASE}. Start the local server in LM Studio.",
                "models": models, "loaded_models": loaded,
            }
        except (requests.RequestException, ValueError):
            return {
                "engine": "lmstudio", "ready": False, "status_key": "lm_off", "model": "",
                "endpoint": LMSTUDIO_BASE, "label": "LM STUDIO NOT DETECTED",
                "command": "Load a qwen2.5 model in LM Studio → Developer → Local Server → Start Server",
                "detail": f"No LM Studio server reachable at {LMSTUDIO_BASE}.", "models": [],
                "loaded_models": [],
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


def lmstudio_candidates() -> List[str]:
    """Prefer a loaded Qwen, then any loaded model, then the rest of the list."""
    info = status_for_engine("lmstudio")
    candidates: List[str] = []
    for name in [info.get("model", ""), *info.get("loaded_models", []), *info.get("models", [])]:
        if name and name not in candidates:
            candidates.append(name)
    return candidates or ["qwen2.5"]


def call_llm(messages: List[Dict[str, str]], engine: str = "ollama",
             max_tokens: int = 700) -> Tuple[Optional[str], Optional[str]]:
    """Call the local model and return (text, specific error)."""
    if engine == "lmstudio":
        candidates = lmstudio_candidates()
        for index, model in enumerate(candidates):
            try:
                resp = requests.post(
                    f"{LMSTUDIO_BASE}/v1/chat/completions",
                    json={"model": model, "messages": messages, "temperature": 0.2,
                          "max_tokens": max_tokens, "stream": False},
                    timeout=LLM_TIMEOUT,
                )
            except requests.RequestException as exc:
                # Connection-level failure: trying other model ids is pointless.
                return None, network_error(exc, LMSTUDIO_BASE)
            if resp.status_code >= 400:
                reason = error_detail(resp)
                detail = f"{model}: {reason}" if len(candidates) > 1 else reason
                if resp.status_code in RETRY_STATUS and index < len(candidates) - 1:
                    continue
                return None, detail
            try:
                content = chat_content(resp.json())
            except ValueError:
                content = ""
            if not content:
                if index < len(candidates) - 1:
                    continue
                return None, "Local model returned an empty reply"
            return content, None
        return None, "No local model responded"

    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False, "format": "json",
                  "options": {"temperature": 0.2, "num_predict": max_tokens}},
            timeout=LLM_TIMEOUT,
        )
    except requests.RequestException as exc:
        return None, network_error(exc, OLLAMA_BASE)
    if resp.status_code >= 400:
        return None, error_detail(resp)
    try:
        payload = resp.json()
    except ValueError:
        return None, "Ollama reply was not valid JSON"
    message = payload.get("message") if isinstance(payload, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    text = THINK_TAG.sub("", clean_str(content, 20000)).strip()
    return (text or None), (None if text else "Local model returned an empty reply")


def probe_model(engine: str = "ollama") -> Dict[str, Any]:
    """One tiny generation to tell 'server reachable' from 'model actually works'."""
    info = status_for_engine(engine)
    endpoint = info.get("endpoint", "")
    model = info.get("model", "")
    if not info.get("ready"):
        return {"ok": False, "model": "", "endpoint": endpoint, "detail": info.get("detail", "")}
    messages = [{"role": "user", "content": "Reply with exactly: OK"}]
    try:
        if engine == "lmstudio":
            resp = requests.post(
                f"{LMSTUDIO_BASE}/v1/chat/completions",
                json={"model": model, "messages": messages, "temperature": 0,
                      "max_tokens": 8, "stream": False},
                timeout=PROBE_TIMEOUT,
            )
            if resp.status_code >= 400:
                return {"ok": False, "model": model, "endpoint": endpoint,
                        "detail": f"Generation check failed for '{model}': {error_detail(resp)}"}
            text = chat_content(resp.json())
        else:
            resp = requests.post(
                f"{OLLAMA_BASE}/api/chat",
                json={"model": model, "messages": messages, "stream": False,
                      "options": {"num_predict": 8, "temperature": 0}},
                timeout=PROBE_TIMEOUT,
            )
            if resp.status_code >= 400:
                return {"ok": False, "model": model, "endpoint": endpoint,
                        "detail": f"Generation check failed for '{model}': {error_detail(resp)}"}
            text = clean_str(resp.json().get("message", {}).get("content"), 100)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        reason = network_error(exc, endpoint) if isinstance(exc, requests.RequestException) else clean_str(str(exc), 300)
        return {"ok": False, "model": model, "endpoint": endpoint,
                "detail": f"Generation check failed for '{model}': {reason}"}
    return {"ok": bool(text), "model": model, "endpoint": endpoint,
            "detail": f"Generation works with '{model}' on this device."
            if text else f"'{model}' replied with an empty generation. Check that the model is loaded."}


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
