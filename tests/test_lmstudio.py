"""Sandboxed LM Studio integration tests.

A tiny in-process OpenAI-compatible server stands in for LM Studio. Nothing
here needs a GPU, a real model, Ollama, or network access: it reproduces the
ways a *connected* local model can still fail, so the app can report the truth
instead of saying "Qwen not detected".
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SLS_VECTOR_DIR"] = tempfile.mkdtemp(prefix="sls-lmstudio-tests-")

import app as flask_app  # noqa: E402
import llm_client  # noqa: E402
import profiles as store  # noqa: E402
import seed_from_json  # noqa: E402
import vector_store as vs  # noqa: E402

STORY_JSON = json.dumps({
    "title": "A small change today",
    "steps": [
        {"label": "What changed", "text": "The bus is late today.", "visual_cue": "Bus clock"},
        {"label": "What we will do", "text": "We will wait with the blue cup.", "visual_cue": "Blue cup"},
        {"label": "How to stay calm", "text": "Hold the blue cup and breathe.", "visual_cue": "Slow breath"},
        {"label": "What happens next", "text": "Then we go home.", "visual_cue": "Home"},
    ],
    "calm_tip": "Keep the blue cup nearby.",
})

MEANING_JSON = json.dumps({"meaning": "The child is asking for the fan to be switched off.", "reason": "Repeated phrase"})


def grounded_but_uninterpreted():
    """A low-confidence match with no stored meaning: the case Qwen can help."""
    return {
        "matches": [{"id": "p1", "context": "", "communication_cue": "Fan off",
                     "calm_response": "The fan is off now.", "source_type": "seed",
                     "kind": "pattern", "similarity": 0.4, "rank_score": 0.4,
                     "source_priority": 0.65}],
        "confidence_score": 0.389, "profile_match": "", "meaning": "",
        "calm_response": "The fan is off now.", "matched_triggers": [],
        "source_type": "seed", "source_priority": 0.65,
        "verification_required": True, "low_confidence_threshold": 0.6,
    }


class FakeLMStudio:
    """Configurable /v1/models + /v1/chat/completions server."""

    def __init__(self, models=None, chatter=None):
        self.models = models if models is not None else [
            {"id": "text-embedding-nomic", "object": "model"},
            {"id": "qwen2.5-7b-instruct", "object": "model", "state": "loaded"},
            {"id": "qwen2.5-1.5b-instruct", "object": "model", "state": "not-loaded"},
        ]
        self.chatter = chatter or (lambda body, server: self._reply(STORY_JSON))
        self.calls = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.startswith("/v1/models"):
                    return self._send(200, {"data": outer.models})
                self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.calls.append(body)
                if self.path.startswith("/v1/chat/completions"):
                    status, payload = outer.chatter(body, outer)
                    return self._send(status, payload)
                self._send(404, {"error": {"message": "not found"}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @staticmethod
    def _reply(content, **extra):
        return 200, {"choices": [{"message": {"role": "assistant", "content": content}}], **extra}

    @property
    def base(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)


class LMStudioTests(unittest.TestCase):
    def setUp(self):
        vs.init()
        conn = vs._connect()
        conn.execute("DELETE FROM records")
        conn.execute("DELETE FROM state")
        conn.execute("DELETE FROM profiles")
        conn.commit()
        vs._rebuild_index()
        seed_from_json.bootstrap_if_empty()
        store.save_settings({"language": "en", "care_mode": "single", "engine": "lmstudio",
                             "theme": "light", "onboarded": True, "text_scale": "normal"})
        self.original_base = llm_client.LMSTUDIO_BASE
        self.client = flask_app.app.test_client()

    def tearDown(self):
        llm_client.LMSTUDIO_BASE = self.original_base
        if getattr(self, "server", None):
            self.server.close()

    def start(self, models=None, chatter=None):
        self.server = FakeLMStudio(models, chatter)
        llm_client.LMSTUDIO_BASE = self.server.base
        return self.server

    def hdr(self):
        return {"X-Engine": "lmstudio", "X-Language": "en"}

    # ------------------------------------------------------------- status
    def test_01_status_prefers_loaded_qwen_and_lists_models(self):
        self.start()
        info = self.client.get("/api/status?engine=lmstudio").get_json()
        self.assertTrue(info["ready"])
        self.assertEqual(info["model"], "qwen2.5-7b-instruct")
        self.assertEqual(info["engine"], "lmstudio")
        self.assertIn("text-embedding-nomic", info["models"])

    def test_02_probe_reports_real_generation_health(self):
        def chatter(body, server):
            if body.get("max_tokens", 999) <= 16:
                return server._reply("OK")
            return server._reply(STORY_JSON)
        self.start(chatter=chatter)
        info = self.client.get("/api/status?engine=lmstudio&probe=1").get_json()
        self.assertTrue(info["probe"]["ok"], info["probe"])
        self.assertIn("qwen2.5-7b-instruct", info["probe"]["detail"])

    def test_03_probe_surfaces_chat_failure_when_models_endpoint_is_green(self):
        def chatter(body, server):
            if body.get("max_tokens", 999) <= 16:
                return 400, {"error": {"message": "Model 'qwen2.5-7b-instruct' is not loaded"}}
            return server._reply(STORY_JSON)
        self.start(chatter=chatter)
        info = self.client.get("/api/status?engine=lmstudio&probe=1").get_json()
        self.assertTrue(info["ready"], "header stamp can be green while chat fails")
        self.assertFalse(info["probe"]["ok"])
        self.assertIn("not loaded", info["probe"]["detail"].lower())

    # ------------------------------------------------------------- story
    def test_04_story_uses_qwen_when_connected(self):
        self.start()
        data = self.client.post("/api/story", json={"change": "Bus is late"}, headers=self.hdr()).get_json()
        self.assertEqual(data["source"], "qwen")
        self.assertFalse(data["offline_fallback"])
        self.assertIsNone(data["model_error"])
        self.assertEqual(data["title"], "A small change today")
        self.assertTrue(data["safety"]["checked"])

    def test_05_wrong_model_id_retries_another_candidate(self):
        def chatter(body, server):
            if body["model"] != "qwen2.5-1.5b-instruct":
                return 400, {"error": {"message": f"Model '{body['model']}' not found"}}
            return server._reply(STORY_JSON)
        self.start(chatter=chatter)
        data = self.client.post("/api/story", json={"change": "Bus is late"}, headers=self.hdr()).get_json()
        self.assertEqual(data["source"], "qwen")
        self.assertEqual([c["model"] for c in self.server.calls][-1], "qwen2.5-1.5b-instruct")

    def test_06_content_parts_and_thinking_tags_are_parsed(self):
        def chatter(body, server):
            if body.get("max_tokens", 999) <= 16:
                return server._reply("OK")
            return 200, {"choices": [{"message": {
                "content": [{"type": "text", "text": "<think>hmm {not json}</think>```json\n" + STORY_JSON + "\n```"}]}}]}
        self.start(chatter=chatter)
        data = self.client.post("/api/story", json={"change": "Bus is late"}, headers=self.hdr()).get_json()
        self.assertEqual(data["source"], "qwen")

    def test_07_template_fallback_note_distinguishes_unreachable_from_bad_reply(self):
        def chatter(body, server):
            return 500, {"error": {"message": "CUDA out of memory"}}
        self.start(chatter=chatter)
        data = self.client.post("/api/story", json={"change": "Bus is late"}, headers=self.hdr()).get_json()
        self.assertTrue(data["offline_fallback"])
        self.assertIn("CUDA out of memory", data["model_error"])
        self.assertIn("not detected", data["fallback_note"].lower())

        self.server.chatter = lambda body, server: server._reply("sorry, no JSON today")
        data = self.client.post("/api/story", json={"change": "Bus is late"}, headers=self.hdr()).get_json()
        self.assertTrue(data["offline_fallback"])
        self.assertNotIn("not detected", data["fallback_note"].lower())
        self.assertIn("notebook", data["fallback_note"].lower())

    # ------------------------------------------------------------- decode
    def test_08_unknown_phrase_never_claims_model_is_offline(self):
        self.start()
        data = self.client.post("/api/decode", json={"phrase": "zzq purple triangle Tuesday"}, headers=self.hdr()).get_json()
        self.assertNotIn("offline", data["reason"].lower())
        self.assertNotIn("model", data["reason"].lower())
        self.assertEqual(data["meaning_source"], "fallback")
        self.assertTrue(data["verification_required"])

    def test_09_low_confidence_grounded_decode_uses_qwen_interpretation(self):
        def chatter(body, server):
            if body.get("max_tokens", 999) <= 16:
                return server._reply("OK")
            return server._reply(MEANING_JSON)
        self.start(chatter=chatter)
        with patch.object(flask_app.memory, "retrieve", return_value=grounded_but_uninterpreted()):
            data = self.client.post("/api/decode", json={"phrase": "Fan off"}, headers=self.hdr()).get_json()
        self.assertEqual(data["meaning_source"], "qwen")
        self.assertEqual(data["source"], "vector+qwen")
        self.assertIsNone(data["model_error"])
        self.assertIn("fan", data["meaning"].lower())

    def test_10_decode_model_error_is_specific_not_generic(self):
        def chatter(body, server):
            return 400, {"error": {"message": "Model overloaded"}}
        self.start(chatter=chatter)
        with patch.object(flask_app.memory, "retrieve", return_value=grounded_but_uninterpreted()):
            data = self.client.post("/api/decode", json={"phrase": "Fan off"}, headers=self.hdr()).get_json()
        self.assertIn("Model overloaded", data["model_error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
