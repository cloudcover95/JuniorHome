#!/usr/bin/env python3
"""Tests for the read-only identity binding surface (GET /api/identity/status).

Canonical identity (bench/landsea/identity.py canonical()), kernel handshake
(bench/landsea/kernel_bridge.py identity()), and the desktop mirror parsed live
from ui/desktop.html are bound by one sha256 seal. Drift is reported per field
and never repaired.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import threading
import tomllib
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui import desktop_server, identity_binding

DESKTOP = REPO_ROOT / "ui" / "desktop.html"
PIN_REGISTRY = REPO_ROOT / "config" / "pin_registry.toml"
IDENTITY_PY = REPO_ROOT / "bench" / "landsea" / "identity.py"
REGISTRY_ENTRY = REPO_ROOT / "bench" / "landsea" / "registry_entry.json"
KERNEL_BRIDGE = REPO_ROOT / "bench" / "landsea" / "kernel_bridge.py"
TRIT_SCORE_FILTER = REPO_ROOT / "kernel" / "bench" / "trit_score_filter.py"
SO_PATH = REPO_ROOT / "bench" / "landsea" / "kernel_c" / "liblandsea_kernel.so"

EXPECTED_SEAL = "d8df6485f6644e345a68f1065a3360530733e6c283483d32cbd7740de5a69a0b"
TOKENS = ("--maroon", "--gold", "--sea-purple", "--sea-violet", "--sea-cyan: #4fe3d0", "--cyan", "--bg", "--text")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot() -> dict:
    return {str(p): _sha(p) for p in (DESKTOP, PIN_REGISTRY, IDENTITY_PY, REGISTRY_ENTRY, KERNEL_BRIDGE, TRIT_SCORE_FILTER)}


class IdentityBindingTests(unittest.TestCase):
    def test_clean_three_way_match_emits_seal_and_no_drift(self) -> None:
        before = _snapshot()
        so_before = SO_PATH.exists()
        b = identity_binding.build_identity_binding()
        canon = b["canonical"]["fields"]
        recomputed = hashlib.sha256(
            json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(b["sha256_seal"], recomputed)
        self.assertEqual(b["sha256_seal"], EXPECTED_SEAL)
        self.assertEqual(len(b["sha256_seal"]), 64)
        self.assertEqual(b["identity_seal_16"], EXPECTED_SEAL[:16])
        self.assertEqual(b["status"], "no_drift")
        self.assertIs(b["drift_detected"], False)
        self.assertEqual(b["kernel"]["drift"], [])
        self.assertEqual(b["desktop"]["drift"], [])
        self.assertEqual(b["drift_fields"], [])
        self.assertIs(b["auto_repair"], False)
        self.assertIs(b["repaired"], False)
        self.assertIs(b["registry_slot"], False)
        self.assertIs(b["read_only"], True)
        self.assertEqual(b["protocol"], "goldend-osai-omega/1")
        self.assertEqual(b["rate"], 0.05)
        self.assertEqual(b["bind"], "127.0.0.1")
        self.assertIs(b["model_pull"], False)
        self.assertIs(b["watts_measured"], False)
        self.assertIs(b["m4_claimed"], False)
        self.assertEqual(b["c_kernel_owner"], "goldend")
        self.assertIs(b["home_is_linux_kernel_tree"], False)
        # canonical comes from registry_entry via identity.canonical()
        self.assertEqual(canon["name"], "JuniorLandSea")
        self.assertEqual(canon["slot"], "no-slot")
        self.assertEqual(canon["pin_status"], "pin:probe-only")
        self.assertIs(canon["in_25_repo_registry"], False)
        # kernel handshake observed the kernel identity
        self.assertIn(b["kernel"]["engine"], ("c11", "python"))
        self.assertEqual(b["kernel"]["observed"]["slot"], "no-slot")
        # desktop parsed live from disk
        self.assertEqual(b["desktop"]["html_sha256"], _sha(DESKTOP))
        self.assertTrue(b["desktop"]["observed"])
        # registry unchanged: 25 modules, no sea slot
        reg = tomllib.loads(PIN_REGISTRY.read_text(encoding="utf-8"))
        self.assertEqual(len(reg["modules"]), 25)
        self.assertEqual(b["pin_registry"]["modules"], 25)
        self.assertIs(b["pin_registry"]["sea_slot_present"], False)
        self.assertIs(b["pin_registry"]["slot26_present"], False)
        self.assertEqual(before, _snapshot())
        self.assertEqual(so_before, SO_PATH.exists())

    def test_kernel_drift_reported_per_field_never_repaired(self) -> None:
        before = _snapshot()
        kb = identity_binding.kernel_bridge_module()
        real = kb.identity()

        def drifted():
            d = dict(real)
            d["slot"] = "slot26"
            d["pin_status"] = "pin:live"
            if isinstance(d.get("kernel_identity"), str):
                d["kernel_identity"] = d["kernel_identity"].replace("|no-slot|", "|slot26|").replace(
                    "|pin:probe-only|", "|pin:live|"
                )
            return d

        with mock.patch.object(kb, "identity", side_effect=drifted):
            b = identity_binding.build_identity_binding()
        fields = {d["field"]: d for d in b["kernel"]["drift"]}
        self.assertIn("slot", fields)
        self.assertEqual(fields["slot"]["canonical"], "no-slot")
        self.assertEqual(fields["slot"]["observed"], "slot26")
        self.assertEqual(fields["slot"]["surface"], "kernel")
        self.assertIn("pin_status", fields)
        self.assertEqual(fields["pin_status"]["canonical"], "pin:probe-only")
        self.assertEqual(fields["pin_status"]["observed"], "pin:live")
        self.assertEqual(b["desktop"]["drift"], [])
        self.assertEqual(b["status"], "drift_detected")
        self.assertIs(b["drift_detected"], True)
        self.assertIs(b["auto_repair"], False)
        self.assertIs(b["repaired"], False)
        self.assertEqual(b["sha256_seal"], EXPECTED_SEAL)
        self.assertEqual(b["canonical"]["fields"]["slot"], "no-slot")
        self.assertEqual(before, _snapshot())
        # after the patch is gone the real handshake is bound again
        again = identity_binding.build_identity_binding()
        self.assertEqual(again["status"], "no_drift")

    def test_desktop_drift_reported_per_field_never_repaired(self) -> None:
        before = _snapshot()
        desktop_bytes = DESKTOP.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "desktop.html"
            shutil.copyfile(DESKTOP, copy)
            text = copy.read_text(encoding="utf-8")
            if "PROBE_ONLY_IDENTITY" in text or "SLOT26_IDENTITY" in text:
                mutated = text.replace('slot: "no-slot"', "slot: 26", 1)
            else:
                self.assertIn("registry_slot=false", text)
                mutated = text.replace("registry_slot=false", "registry_slot=true", 1)
                mutated = mutated.replace("sea_slot_present: false", "sea_slot_present: true", 1)
            self.assertNotEqual(mutated, text)
            copy.write_text(mutated, encoding="utf-8")
            copy_sha = _sha(copy)
            b = identity_binding.build_identity_binding(desktop_html_path=copy)
            self.assertEqual(_sha(copy), copy_sha, "drifted desktop copy must not be rewritten")
        fields = {d["field"]: d for d in b["desktop"]["drift"]}
        self.assertTrue(fields, b["desktop"])
        if "registry_slot" in fields:
            self.assertIs(fields["registry_slot"]["canonical"], False)
            self.assertIs(fields["registry_slot"]["observed"], True)
            self.assertEqual(fields["registry_slot"]["surface"], "desktop")
            self.assertIn("in_25_repo_registry", fields)
            self.assertIs(fields["in_25_repo_registry"]["observed"], True)
        else:
            self.assertIn("slot", fields)
            self.assertEqual(fields["slot"]["canonical"], "no-slot")
        self.assertEqual(b["kernel"]["drift"], [])
        self.assertEqual(b["status"], "drift_detected")
        self.assertIs(b["drift_detected"], True)
        self.assertIs(b["auto_repair"], False)
        self.assertIs(b["repaired"], False)
        self.assertEqual(DESKTOP.read_bytes(), desktop_bytes)
        self.assertEqual(before, _snapshot())

    def test_desktop_named_constant_parsed_when_present(self) -> None:
        mirror = {
            "name": "JuniorLandSea", "slot": "no-slot", "runtime": "media",
            "pin_status": "pin:probe-only", "role": "land-sea-agent-teams",
            "server": "juniormce_landsea", "flow_id": "landsea_trit_automation",
            "workflow_id": "osai-landsea-handoff",
            "pieces": ["piece:land-nav", "piece:sea-pilot", "piece:coord-handoff"],
            "vehicle": "JuniorLand Touring", "in_25_repo_registry": False,
        }
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "desktop.html"
            body = DESKTOP.read_text(encoding="utf-8")
            lit = json.dumps(mirror).replace('"name"', "name", 1)
            copy.write_text(body + "\n<script>var PROBE_ONLY_IDENTITY = " + lit + ";</script>\n", encoding="utf-8")
            ok = identity_binding.build_identity_binding(desktop_html_path=copy)
            self.assertEqual(ok["desktop"]["constant"], "PROBE_ONLY_IDENTITY")
            self.assertEqual(ok["status"], "no_drift", ok["desktop"])
            bad = dict(mirror)
            bad["vehicle"] = "Wrong Vehicle"
            copy.write_text(body + "\n<script>var PROBE_ONLY_IDENTITY = " + json.dumps(bad) + ";</script>\n", encoding="utf-8")
            sha = _sha(copy)
            drift = identity_binding.build_identity_binding(desktop_html_path=copy)
            self.assertEqual(_sha(copy), sha)
        self.assertEqual(drift["status"], "drift_detected")
        d = {x["field"]: x for x in drift["desktop"]["drift"]}
        self.assertEqual(d["vehicle"]["canonical"], "JuniorLand Touring")
        self.assertEqual(d["vehicle"]["observed"], "Wrong Vehicle")
        self.assertIs(drift["repaired"], False)

    def test_trit_score_filter_and_desktop_tokens_intact(self) -> None:
        html = DESKTOP.read_text(encoding="utf-8")
        for tok in TOKENS:
            self.assertIn(tok, html)
        self.assertNotIn("cdn.", html.lower().replace("zero-cdn", ""))
        from kernel.bench import trit_score_filter

        res = trit_score_filter.selftest() if hasattr(trit_score_filter, "selftest") else None
        if isinstance(res, dict):
            self.assertIn(res.get("selftest", "PASS"), ("PASS", True))


class IdentityBindingHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        port_box = {"port": 0}
        handler_cls = desktop_server.make_handler(port_box)
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        cls.port = cls.httpd.server_address[1]
        port_box["port"] = cls.port
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def _get(self, path: str):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_live_get_identity_status(self) -> None:
        self.assertEqual(self.httpd.server_address[0], "127.0.0.1")
        code, data = self._get("/api/identity/status")
        self.assertEqual(code, 200)
        self.assertEqual(data["route"], "/api/identity/status")
        self.assertEqual(data["sha256_seal"], EXPECTED_SEAL)
        self.assertEqual(data["status"], "no_drift")
        self.assertIs(data["drift_detected"], False)
        self.assertIn("drift", data["kernel"])
        self.assertIn("drift", data["desktop"])
        self.assertIs(data["auto_repair"], False)
        self.assertIs(data["repaired"], False)

    def test_protocol_status_carries_identity_binding(self) -> None:
        code, data = self._get("/api/protocol/status")
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["route"], "/api/protocol/status")
        ib = data["identity_binding"]
        self.assertEqual(ib["sha256_seal"], EXPECTED_SEAL)
        self.assertEqual(ib["status"], "no_drift")
        self.assertIs(ib["auto_repair"], False)
        self.assertEqual(data["pin_registry"]["modules"], 25)
        self.assertIs(data["pin_registry"]["sea_slot_present"], False)

    def test_post_identity_status_rejected(self) -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/identity/status",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                code = resp.status
        except urllib.error.HTTPError as exc:
            code = exc.code
        self.assertIn(code, (404, 405))


if __name__ == "__main__":
    unittest.main(verbosity=2)
