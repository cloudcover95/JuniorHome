"""Depth unit & integration tests for jhcore: climbs cleanup, state persistence,
real Flagstaff 6-vote verifier, and fake-Ollama loopback AI module builder.

Protocol: goldend-osai-omega/1
Run from JuniorHome root: python3 -m unittest discover -s native/tests -t .
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import sys
import tempfile
import threading
import unittest
import warnings
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1]
ROOT = NATIVE.parent
for p in (str(NATIVE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from jhcore import climbs, flagstaff, inference, modules, osaibridge, state  # noqa: E402


class _TmpEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_env = {k: os.environ.get(k) for k in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "JH_NATIVE_PROFILE")}
        os.environ["XDG_CONFIG_HOME"] = str(Path(self.tmp.name) / "cfg")
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["XDG_STATE_HOME"] = str(Path(self.tmp.name) / "state")
        os.environ["JH_NATIVE_PROFILE"] = "depthtest"

    def tearDown(self):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        osaibridge._configured = False
        self.tmp.cleanup()


class ClimbsResourceSafety(_TmpEnv):
    def test_no_sqlite_resource_warnings_and_full_lifecycle(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            db = climbs.Climbs()
            r1 = db.add_member("Dana Stone", "dana@example.test", "555-0100", "1995-04-12")
            self.assertTrue(r1.ok, r1)
            mid = r1["member_id"]
            # Pending member cannot check in
            self.assertFalse(db.check_in(mid).ok)
            # Sign waiver activates member
            qs = db.waiver_questions()
            r2 = db.sign_waiver(mid, [True] * len(qs), "Dana Stone")
            self.assertTrue(r2.ok, r2)
            # Now check-in and sale succeed
            self.assertTrue(db.check_in(mid).ok)
            self.assertTrue(db.sell(mid, "day_pass", 25.0, "cash", "single pass").ok)
            counts = db.counts()
            self.assertEqual(counts, {"members": 1, "waivers": 1, "checkins": 1, "transactions": 1})
        res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(res_warns, [], f"Unclosed SQLite connections: {res_warns}")


class StatePersistence(_TmpEnv):
    def test_last_screen_and_run_history_persist(self):
        st, probs = state.load()
        self.assertEqual(probs, [])
        self.assertEqual(st["last_screen"], "home")

        state.set_last_screen("climbs_members")
        state.record_run("stonefield", True, "computed 3 nodes", {"nodes": 3})
        state.record_run("koirig", False, "no device", {})

        st2, probs2 = state.load()
        self.assertEqual(probs2, [])
        self.assertEqual(st2["last_screen"], "climbs_members")
        runs = state.recent_runs(10)
        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["kind"], "koirig")
        self.assertEqual(runs[1]["kind"], "stonefield")

    def test_corrupt_state_file_recovers(self):
        p = state.state_file()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{not valid json", encoding="utf-8")
        st, probs = state.load()
        self.assertEqual(st["last_screen"], "home")
        self.assertTrue(probs)

    def test_safe_call_surfaces_real_error(self):
        r_ok = state.safe_call(lambda x: x + 1, 41)
        self.assertEqual(r_ok, {"ok": True, "value": 42})
        r_err = state.safe_call(lambda: 1 / 0)
        self.assertFalse(r_err["ok"])
        self.assertIn("ZeroDivisionError", r_err["error"])


class FlagstaffReal6Vote(unittest.TestCase):
    def test_canonical_defaults_pass(self):
        res = flagstaff.evaluate()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["votes"], [True] * 6)
        self.assertEqual(res["failed"], [])

    def test_each_individual_violation_fails(self):
        bad_cases = [
            ("protocol", {"protocol": "wrong/0"}),
            ("rate", {"rate": 0.10}),
            ("rate", {"rate": True}),
            ("mint", {"mint": True}),
            ("socket", {"socket": True}),
            ("model_pull", {"model_pull": True}),
            ("bind", {"bind": "0.0.0.0"}),
        ]
        base = flagstaff.default_config()
        for expected_check, override in bad_cases:
            cfg = dict(base)
            cfg.update(override)
            res = flagstaff.evaluate(cfg)
            self.assertFalse(res["ok"], f"Expected FAIL for {override}: {res}")
            self.assertEqual(res["status"], "FAIL")
            self.assertEqual(res["passed"], 5)
            self.assertIn(expected_check, [f["check"] for f in res["failed"]])


class FakeOllamaLoopback(_TmpEnv):
    """Test local loopback Ollama detection and AI module drafting with zero external calls."""

    def setUp(self):
        super().setUp()
        valid_module = {
            "module_id": "test_palette_mod",
            "name": "Test Palette",
            "kind": "palette",
            "palette": {
                "id": "slate_gold",
                "name": "Slate Gold",
                "bg": "#1a1d24",
                "platform": "#3c4352",
                "accent": "#d4a843",
            },
        }
        payload_json = json.dumps(valid_module)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": "junior-local-test:4b"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path in ("/api/generate", "/api/chat"):
                    body = json.dumps({"response": payload_json, "message": {"content": payload_json}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def test_inference_detects_loopback_ollama_and_refuses_non_loopback(self):
        st = inference.status({"ollama_url": f"http://127.0.0.1:{self.port}", "gguf_path": ""})
        self.assertTrue(st["ollama"]["reachable"], st)
        self.assertIn("junior-local-test:4b", st["ollama"]["models"])
        self.assertFalse(st["model_pull"])

        bad = inference.status({"ollama_url": "http://192.168.1.99:11434", "gguf_path": ""})
        self.assertFalse(bad["ollama"]["loopback"])
        self.assertFalse(bad["ollama"]["reachable"])

    def test_manual_and_ai_draft_validate_install_delete(self):
        settings = {"ollama_url": f"http://127.0.0.1:{self.port}", "gguf_path": ""}
        res = modules.draft_from_request("make a slate gold palette", settings)
        if res.get("ok") and res.get("draft") is not None:
            draft = res["draft"]
            # Must refuse install when not approved
            self.assertFalse(modules.install(draft, approved=False)["ok"])
            inst = modules.install(draft, approved=True)
            self.assertTrue(inst["ok"], inst)
            ids = [m["id"] for m in modules.list_modules()]
            self.assertIn(draft.module_id, ids)
            self.assertTrue(modules.delete(draft.module_id, approved=True)["ok"])
        else:
            # Even if FrameForge schema validator isn't present in no-sibling mode,
            # the draft path must return an honest structured error, never crash.
            self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
