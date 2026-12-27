"""Tests for the read-only security_profile surface on GET /api/protocol/status.

Proves the live identity anchor (64-hex sha256_seal alongside the retained
16-hex identity_seal_16), the five security-profile invariants, that
kernel/ui/security_profile.py imports no crypto/signing library, and that the
live 127.0.0.1 route carries security_profile under both PYTHONPATH orders.
Read-only: no network beyond 127.0.0.1, no model pull, no daemon.
Protocol: goldend-osai-omega/1.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.ui import desktop_server, identity_binding, security_profile  # noqa: E402

EXPECTED_SEAL = "d8df6485f6644e345a68f1065a3360530733e6c283483d32cbd7740de5a69a0b"
PROFILE_SRC = REPO_ROOT / "kernel" / "ui" / "security_profile.py"
FORBIDDEN_IMPORTS = ("hmac", "nacl", "cryptography", "dilithium", "ed25519", "pqcrypto", "ecdsa")


def _check_invariants(tc: unittest.TestCase, sp: dict) -> None:
    tc.assertEqual(sp["field"], "security_profile")
    tc.assertEqual(sp["status"], "reported")
    tc.assertIs(sp["read_only"], True)
    tc.assertEqual(sp["protocol"], "goldend-osai-omega/1")
    tc.assertEqual(sp["rate"], 0.05)
    tc.assertEqual(sp["bind"], "127.0.0.1")
    for k in ("model_pull", "watts_measured", "m4_claimed", "home_is_linux_kernel_tree",
              "auto_repair", "new_daemon_started", "new_crypto_claimed"):
        tc.assertIs(sp[k], False, k)
    tc.assertEqual(sp["c_kernel_owner"], "goldend")

    c16 = sp["close_16_hex"]
    tc.assertEqual(c16["form"], "sha256(...)[:16]")
    tc.assertIs(c16["display_or_index_prefix_only"], True)
    tc.assertIs(c16["safe_for_local_only_tamper_detection"], True)
    tc.assertEqual(c16["local_only_scope"], {"bind": "127.0.0.1", "peers": 0, "socket": False})
    tc.assertIs(c16["authorization_primitive"], False)
    tc.assertIs(c16["cross_boundary_acceptance"], False)
    tc.assertEqual(sorted(c16["cross_boundary_examples_excluded"]), ["network", "usb_fleet", "vm"])

    cbd = sp["cross_boundary_digest"]
    tc.assertEqual(cbd["required_hex_chars"], 64)
    tc.assertEqual(cbd["required_bits"], 256)
    tc.assertEqual(cbd["sha256_seal_hex_chars"], 64)
    tc.assertIs(cbd["identity_seal_16_retained_as_alias"], True)
    tc.assertIs(cbd["prefix_matches"], True)

    rmi = sp["routing_math_invariant"]
    for s in ("I2_S", "base243", "route_key", "energy_bounds"):
        tc.assertIn(s, rmi["subjects"])
    for k in ("kem_key_allowed", "chain_address_allowed", "mac_key_allowed", "signing_key_allowed"):
        tc.assertIs(rmi[k], False, k)

    pop = sp["parity_oracle_policy"]
    tc.assertIs(pop["public_state_parity_allowed"], True)
    tc.assertIs(pop["secret_material_parity_oracle_allowed"], False)
    tc.assertIs(pop["distinguishable_timing_energy_or_error_on_secret_keys_or_signing_nonces"], False)
    tc.assertIs(pop["secret_material_path_added"], False)

    cba = sp["cross_boundary_auth"]
    tc.assertEqual(cba["status"], "not_implemented_here")
    tc.assertEqual(cba["placement"], "off_path")
    tc.assertEqual(cba["implemented_primitives"], [])
    tc.assertIs(cba["new_crypto_claimed"], False)
    tc.assertEqual(cba["digest_anchor_value"], sp["identity_anchor"]["sha256_seal"])


class SecurityProfileAnchorTests(unittest.TestCase):
    def test_live_anchor_full_and_prefix_seals(self) -> None:
        sp = security_profile.security_profile_status()
        a = sp["identity_anchor"]
        live = identity_binding.build_identity_binding()
        self.assertIs(a["dynamic_call"], True)
        self.assertRegex(a["sha256_seal"], r"^[0-9a-f]{64}$")
        self.assertRegex(a["identity_seal_16"], r"^[0-9a-f]{16}$")
        self.assertEqual(a["sha256_seal"], EXPECTED_SEAL)
        self.assertEqual(a["sha256_seal"], live["sha256_seal"])
        self.assertEqual(a["identity_seal_16"], live["identity_seal_16"])
        self.assertEqual(a["sha256_seal"][:16], a["identity_seal_16"])
        self.assertIs(a["prefix_matches"], True)
        self.assertIs(a["identity_seal_16_retained"], True)
        self.assertEqual(a["identity_status"], "no_drift")
        self.assertEqual(sp["close_16_hex"]["example_value"], a["identity_seal_16"])
        self.assertEqual(sp["cross_boundary_digest"]["identity_seal_16"], a["identity_seal_16"])
        _check_invariants(self, sp)

    def test_anchor_is_called_live_not_copied(self) -> None:
        fake_full = "ab" * 32
        fake = {"sha256_seal": fake_full, "identity_seal_16": fake_full[:16], "status": "no_drift"}
        with mock.patch.object(identity_binding, "build_identity_binding", return_value=fake) as m:
            sp = security_profile.security_profile_status()
        self.assertTrue(m.called)
        self.assertEqual(sp["identity_anchor"]["sha256_seal"], fake_full)
        self.assertEqual(sp["cross_boundary_digest"]["identity_seal_16"], fake_full[:16])
        self.assertIs(sp["identity_anchor"]["prefix_matches"], True)

    def test_prefix_mismatch_is_reported_not_repaired(self) -> None:
        fake = {"sha256_seal": "ab" * 32, "identity_seal_16": "cd" * 8, "status": "no_drift"}
        with mock.patch.object(identity_binding, "build_identity_binding", return_value=fake):
            sp = security_profile.security_profile_status()
        self.assertEqual(sp["status"], "anchor_mismatch")
        self.assertIs(sp["identity_anchor"]["prefix_matches"], False)
        self.assertIs(sp["auto_repair"], False)
        self.assertEqual(sp["identity_anchor"]["identity_seal_16"], "cd" * 8)

    def test_helper_failure_degrades_cleanly(self) -> None:
        with mock.patch.object(security_profile, "security_profile_status", side_effect=RuntimeError("x")):
            sp = desktop_server._security_profile_safe()
        self.assertEqual(sp["status"], "unavailable")
        self.assertEqual(sp["error"], "RuntimeError")
        self.assertIs(sp["new_crypto_claimed"], False)


class SecurityProfileSourceTests(unittest.TestCase):
    def test_no_crypto_or_signing_imports(self) -> None:
        tree = ast.parse(PROFILE_SRC.read_text(encoding="utf-8"))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
        for n in names:
            for bad in FORBIDDEN_IMPORTS:
                self.assertNotIn(bad, n.lower(), n)
        self.assertEqual(sorted(set(names)), ["__future__", "json", "kernel.ui", "pathlib", "re", "sys", "typing"])

    def test_no_signing_implementation_names(self) -> None:
        src = PROFILE_SRC.read_text(encoding="utf-8")
        for pat in (r"\bdef\s+sign", r"\bdef\s+verify", r"hashlib\.sha256\(.*secret"):
            self.assertIsNone(re.search(pat, src), pat)


class SecurityProfileHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        port_box = {"port": 0}
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), desktop_server.make_handler(port_box))
        port_box["port"] = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_protocol_status_carries_security_profile(self) -> None:
        self.assertEqual(self.httpd.server_address[0], "127.0.0.1")
        port = self.httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/protocol/status", timeout=60) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data["route"], "/api/protocol/status")
        self.assertTrue(data["ok"])
        self.assertEqual(data["identity_binding"]["status"], "no_drift")
        self.assertEqual(data["identity_binding"]["sha256_seal"], EXPECTED_SEAL)
        self.assertIn(data["envelope_parity"]["status"], ("goldend_not_present", "parity_ok", "parity_drift"))
        self.assertIn("security_profile", data)
        _check_invariants(self, data["security_profile"])
        self.assertEqual(data["security_profile"]["identity_anchor"]["sha256_seal"], EXPECTED_SEAL)

    def test_both_pythonpath_orders(self) -> None:
        code = (
            "import json, threading, urllib.request\n"
            "from http.server import ThreadingHTTPServer\n"
            "from kernel.ui import desktop_server\n"
            "box = {'port': 0}\n"
            "srv = ThreadingHTTPServer(('127.0.0.1', 0), desktop_server.make_handler(box))\n"
            "box['port'] = srv.server_address[1]\n"
            "threading.Thread(target=srv.serve_forever, daemon=True).start()\n"
            "host = srv.server_address[0]\n"
            "d = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{srv.server_address[1]}/api/protocol/status', timeout=60).read())\n"
            "srv.shutdown(); srv.server_close()\n"
            "sp = d['security_profile']\n"
            "print(json.dumps({'host': host, 'ok': d['ok'], 'ib': d['identity_binding']['status'],"
            " 'ep': d['envelope_parity']['status'], 'sp': sp['status'],"
            " 'full': sp['identity_anchor']['sha256_seal'], 'short': sp['identity_anchor']['identity_seal_16'],"
            " 'auth': sp['cross_boundary_auth']['status']}))\n"
        )
        for pp in ("ports:.", ".:ports"):
            env = dict(os.environ, PYTHONPATH=pp)
            proc = subprocess.run([sys.executable, "-P", "-c", code], cwd=REPO_ROOT, env=env,
                                  capture_output=True, text=True, timeout=180)
            self.assertEqual(proc.returncode, 0, f"{pp}: {proc.stderr[-1500:]}")
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(res["host"], "127.0.0.1", pp)
            self.assertTrue(res["ok"], pp)
            self.assertEqual(res["ib"], "no_drift", pp)
            self.assertIn(res["ep"], ("goldend_not_present", "parity_ok", "parity_drift"), pp)
            self.assertEqual(res["sp"], "reported", pp)
            self.assertEqual(res["full"], EXPECTED_SEAL, pp)
            self.assertEqual(res["full"][:16], res["short"], pp)
            self.assertEqual(res["auth"], "not_implemented_here", pp)


if __name__ == "__main__":
    unittest.main()
