"""Offline regression suite for SabkeLiyeSaathi.

Run with:  python -m unittest discover -s tests -v

The suite always points ``SLS_VECTOR_DIR`` at a throwaway directory *before*
importing the app, so it can never touch a caregiver's real vector store. It
needs no GPU, no local LLM and no network: everything is the normal offline path.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["SLS_VECTOR_DIR"] = tempfile.mkdtemp(prefix="sls-unittests-")

import app as flask_app  # noqa: E402
import embeddings  # noqa: E402
import export_training_data  # noqa: E402
import i18n  # noqa: E402
import ingest_transcripts  # noqa: E402
import memory  # noqa: E402
import profiles as store  # noqa: E402
import safety  # noqa: E402
import seed_from_json  # noqa: E402
import vector_store as vs  # noqa: E402

LANGS = [entry["code"] for entry in i18n.LANGUAGES]


def reset_store() -> None:
    """Clean seed-only state for each test."""
    vs.init()
    conn = vs._connect()
    conn.execute("DELETE FROM records")
    conn.execute("DELETE FROM state")
    conn.execute("DELETE FROM profiles")
    conn.commit()
    vs._rebuild_index()
    seed_from_json.bootstrap_if_empty()


class SabkeLiyeSaathiTests(unittest.TestCase):
    def setUp(self):
        reset_store()
        self.client = flask_app.app.test_client()

    # ---------------------------------------------------------------- storage
    def test_01_single_vector_store_bootstrap(self):
        stats = self.client.get("/api/memory").get_json()
        self.assertEqual(stats["total"], 16)
        self.assertEqual(stats["by_source_type"], {"caregiver_verified": 0, "transcript": 0, "seed": 16})
        self.assertEqual(stats["index"], "FAISS IndexFlatIP (cosine)")
        self.assertEqual(stats["priority_order"], ["caregiver_verified", "transcript", "seed"])
        self.assertTrue(any(record["source_type"] == "seed" for record in vs.all_records()))
        # No runtime JSON files are produced next to the store.
        self.assertFalse((ROOT / "data" / "settings.json").exists())
        self.assertFalse((ROOT / "data" / "profiles.json").exists())

    def test_02_priority_order_and_verified_feedback(self):
        cue = "Priority test, same cue"
        memory.add_ingested({"communication_cue": cue, "context": "seed-ish", "calm_response": "SEED ANSWER",
                             "kind": "pattern", "source_type": "seed"})
        memory.add_ingested({"communication_cue": cue, "context": "transcript-ish", "calm_response": "TRANSCRIPT ANSWER",
                             "kind": "pattern", "source_type": "transcript"})
        memory.add_verified(cue, "VERIFIED ANSWER", context="caregiver words")
        result = memory.retrieve(cue, child_id=store.active_id())
        self.assertEqual(result["source_type"], "caregiver_verified")
        self.assertEqual(result["calm_response"], "VERIFIED ANSWER")
        self.assertEqual(result["confidence_score"], 1.0)
        sources = [m["source_type"] for m in result["matches"][:3]]
        self.assertEqual(sources[:2], ["caregiver_verified", "transcript"])

    def test_03_revision_sync_after_external_write(self):
        """A CLI process writes to SQLite; the server's FAISS index must follow."""
        before = vs.count()
        conn = sqlite3.connect(str(vs.DB_PATH))
        vector = embeddings.embed("CLI External Cue").tobytes()
        conn.execute("INSERT INTO records (id, context, communication_cue, calm_response, triggers, source_type, "
                     "kind, language, child_id, origin, replaces, created_at, updated_at, embedding) "
                     "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     ("external-1", "cli import", "CLI External Cue", "CLI calm reply", "[]", "transcript",
                      "pattern", "en", "", "cli", "", "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00",
                      vector))
        conn.execute("INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)",
                     (vs.REVISION_KEY, str(int(vs.get_state(vs.REVISION_KEY, "0")) + 1)))
        conn.commit()
        conn.close()
        hits = vs.search("CLI External Cue", top_k=3)
        self.assertEqual(vs.count(), before + 1)
        self.assertTrue(any(h["record"]["communication_cue"] == "CLI External Cue" for h in hits))

    def test_04_embeddings_are_deterministic_and_normalised(self):
        a = embeddings.embed("Fan off, spider coming")
        b = embeddings.embed("Fan off, spider coming")
        self.assertEqual(a.shape, (embeddings.DIM,))
        self.assertAlmostEqual(float((a * a).sum()), 1.0, places=4)
        self.assertTrue((a == b).all())
        # Indic scripts work without a model download.
        self.assertEqual(embeddings.embed("அம்மா பேருந்து மஞ்சள்").shape, (embeddings.DIM,))

    # ------------------------------------------------------------------- API
    def test_05_decode_contract(self):
        data = self.client.post("/api/decode", json={"phrase": "Fan off, spider coming", "language": "en"}).get_json()
        for key in ("calm_response", "matched_triggers", "confidence_score", "source_type",
                    "verification_required", "matches", "source", "safety",
                    "meaning_source", "low_confidence_threshold"):
            self.assertIn(key, data)
        self.assertIsInstance(data["confidence_score"], float)
        self.assertGreaterEqual(data["confidence_score"], 0.0)
        self.assertLessEqual(data["confidence_score"], 1.0)
        self.assertFalse(data["verification_required"])
        self.assertEqual(data["source_type"], "seed")
        self.assertEqual(data["meaning_source"], "vector")
        self.assertTrue(data["calm_response"])
        self.assertTrue(data["matches"])

    def test_06_low_confidence_feedback_writes_straight_to_store(self):
        cue = "Blue triangle Tuesday"
        low = self.client.post("/api/decode", json={"phrase": cue, "language": "en"}).get_json()
        self.assertTrue(low["verification_required"])
        self.assertEqual(low["confidence_score"], 0.0)
        self.assertFalse(low["matches"])
        response = self.client.post("/api/feedback", json={
            "communication_cue": cue, "calm_response": "I hear you. Let us look together.",
            "context": "caregiver correction", "language": "en"})
        self.assertEqual(response.status_code, 201)
        self.assertTrue(response.get_json()["created"])
        again = self.client.post("/api/decode", json={"phrase": cue, "language": "en"}).get_json()
        self.assertEqual(again["source_type"], "caregiver_verified")
        self.assertEqual(again["calm_response"], "I hear you. Let us look together.")
        self.assertGreater(again["confidence_score"], 0.9)
        self.assertEqual(vs.count(), 17)

    def test_07_settings_include_text_scale_and_validate(self):
        envelope = self.client.get("/api/settings").get_json()
        self.assertIn("memory", envelope)
        self.assertIn("languages", envelope)
        self.assertEqual(envelope["text_scale"], "normal")
        saved = self.client.put("/api/settings", json={"text_scale": "larger"}).get_json()
        self.assertEqual(saved["text_scale"], "larger")
        invalid = self.client.put("/api/settings", json={"text_scale": "huge", "engine": "cloud"}).get_json()
        self.assertEqual(invalid["text_scale"], "normal")
        self.assertEqual(invalid["engine"], "ollama")

    def test_08_story_and_decode_in_every_language(self):
        self.assertEqual(len(LANGS), 13)
        for language in LANGS:
            with self.subTest(language=language):
                decode = self.client.post("/api/decode", json={"phrase": "Fan off, spider coming", "language": language})
                self.assertEqual(decode.status_code, 200)
                self.assertTrue(decode.get_json()["calm_response"])
                story = self.client.post("/api/story", json={"change": "No school bus today", "language": language})
                self.assertEqual(story.status_code, 200)
                body = story.get_json()
                self.assertEqual(len(body["steps"]), 4)
                self.assertIn("safety", body)

    def test_09_notebook_crud_uses_vector_records(self):
        posted = self.client.post("/api/profile", json={"section": "dictionary", "item": {
            "phrase": "Notebook test phrase", "meaning": "A test meaning", "calm_response": "A calm test reply"}})
        self.assertEqual(posted.status_code, 201)
        entry = next(e for e in posted.get_json()["dictionary"] if e["phrase"] == "Notebook test phrase")
        self.assertEqual(entry["calm_response"], "A calm test reply")
        self.assertEqual(entry["source_type"], "caregiver_verified")
        updated = self.client.put("/api/profile", json={"section": "dictionary", "id": entry["id"],
                                                        "item": {"phrase": "Notebook test phrase",
                                                                 "meaning": "New meaning",
                                                                 "calm_response": "New calm reply"}})
        self.assertEqual(updated.status_code, 200)
        replaced = next(e for e in updated.get_json()["dictionary"] if e["id"] == entry["id"])
        self.assertEqual(replaced["calm_response"], "New calm reply")
        deleted = self.client.delete("/api/profile", json={"section": "dictionary", "id": entry["id"]})
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.get("/api/memory").get_json()["total"], 16)

    def test_10_profiles_crud_and_last_profile_guard(self):
        created = self.client.post("/api/profiles", json={"name": "Meera", "nickname": "Meeru", "age": "7"})
        self.assertEqual(created.status_code, 201)
        new_id = created.get_json()["active_id"]
        switched = self.client.put("/api/profiles/active", json={"id": "aarav"})
        self.assertEqual(switched.status_code, 200)
        self.assertEqual(switched.get_json()["active_id"], "aarav")
        removed = self.client.delete(f"/api/profiles/{new_id}")
        self.assertEqual(removed.status_code, 200)
        last = list(self.client.get("/api/profiles").get_json()["profiles"])
        self.assertEqual(len(last), 1)
        blocked = self.client.delete(f"/api/profiles/{last[0]['id']}")
        self.assertEqual(blocked.status_code, 400)

    def test_11_status_endpoint(self):
        data = self.client.get("/api/status?engine=lmstudio").get_json()
        self.assertEqual(data["engine"], "lmstudio")
        self.assertIn("ready", data)
        self.assertEqual(data["endpoint"], "http://localhost:1234")

    # --------------------------------------------------------------- guardrail
    def test_12_safety_guardrail(self):
        clean = safety.screen("I am here with you. Let us go slowly.")
        self.assertFalse(clean["screened"])
        flagged = safety.screen("He is diagnosed with a disorder and needs medication.")
        self.assertTrue(flagged["screened"])
        self.assertEqual(flagged["accepted"], "")
        self.assertIn("clinical", flagged["flags"])
        story = {"title": "A gentle day", "steps": [
            {"label": "What changed", "text": "The child is naughty", "visual_cue": "bus"},
            {"label": "What we will do", "text": "We look at the card", "visual_cue": "card"},
            {"label": "How to stay calm", "text": "We breathe", "visual_cue": "breath"},
            {"label": "What happens next", "text": "We go home", "visual_cue": "home"}],
            "calm_tip": "Speak calmly", "source": "qwen"}
        fallback = {"title": "A gentle day", "steps": [
            {"label": "What changed", "text": "The bus is late", "visual_cue": "bus"},
            {"label": "What we will do", "text": "We look at the card", "visual_cue": "card"},
            {"label": "How to stay calm", "text": "We breathe", "visual_cue": "breath"},
            {"label": "What happens next", "text": "We go home", "visual_cue": "home"}],
            "calm_tip": "Speak calmly"}
        checked = safety.screen_story(story, fallback)
        self.assertTrue(checked["safety"]["screened"])
        self.assertEqual(checked["story"]["steps"][0]["text"], "The bus is late")

    # ------------------------------------------------------------- CLI helpers
    def test_13_export_and_ingestion_share_one_store(self):
        out = Path(os.environ["SLS_VECTOR_DIR"]) / "training.jsonl"
        result = export_training_data.export(out, style="chat")
        self.assertEqual(result["examples"], 12)  # 8 patterns + 4 triggers have a calm response
        self.assertTrue(out.exists())
        blocks = "Context: the lift is closed\nCue: Lift sleeping, stairs now\n" \
                 "Response: I hear you. We will take the stairs together.\n---\n"
        ingested = ingest_transcripts.ingest(blocks, "unit-test", language="en", use_llm=False)
        self.assertEqual(ingested["added"], 1)
        stats = vs.stats()
        self.assertEqual(stats["by_source_type"]["transcript"], 1)
        found = memory.retrieve("Lift sleeping, stairs now", child_id=store.active_id())
        self.assertEqual(found["source_type"], "transcript")
        self.assertGreater(found["confidence_score"], 0.6)

    # ------------------------------------------------- static assets / i18n
    def test_14_locale_parity_and_html_keys(self):
        bundles = {}
        for language in LANGS:
            bundles[language] = json.loads((ROOT / "static" / "locales" / f"{language}.json").read_text(encoding="utf-8"))
        self.assertEqual(len({len(b) for b in bundles.values()}), 1)
        html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
        keys = set(re.findall(r'data-i18n(?:-[\w-]+)?="([^"]+)"', html))
        self.assertTrue(keys)
        missing = sorted(key for key in keys if key not in bundles["en"])
        self.assertEqual(missing, [])
        self.assertEqual(i18n.normalize_language("zz"), "en")
        self.assertNotEqual(i18n.t("ta", "ws1.decode"), i18n.t("en", "ws1.decode"))

    def test_15_html_ids_and_js_references(self):
        html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
        ids = re.findall(r'\sid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)), "duplicate HTML ids")
        js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        refs = set(re.findall(r'\$\("#([A-Za-z][\w-]*)"\)', js))
        missing = sorted(ref for ref in refs if ref not in set(ids))
        self.assertEqual(missing, [])

    def test_16_parallel_corpus_is_language_adaptation_not_caregiver_memory(self):
        """AIKosh parallel corpora become translation chats, never store records."""
        sys.path.insert(0, str(ROOT / "training"))
        import train_lora  # noqa: E402
        pair = train_lora.messages_for({"source": "बच्चा पंखा बंद करना चाहता है", "target": "শিশুটি পাখা বন্ধ করতে চায়"}, "")
        self.assertEqual(pair[-1]["content"], "শিশুটি পাখা বন্ধ করতে চায়")
        self.assertIn("translate", pair[0]["content"].lower())
        caregiver = train_lora.messages_for(
            {"instruction": "Interpret this cue",
             "input": "Context: Bedtime\nCommunication cue: Fan off",
             "output": "The fan is off. I will show you the picture now."}, "")
        self.assertNotIn("translate", caregiver[0]["content"].lower())
        override = train_lora.messages_for({"hi": "नमस्ते", "bn": "নমস্কার"}, "", "hi", "bn")
        self.assertEqual(override[-1]["content"], "নমস্কার")
        # The vector store is untouched: these datasets feed the GPU path only.
        self.assertEqual(vs.stats()["by_source_type"]["transcript"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
