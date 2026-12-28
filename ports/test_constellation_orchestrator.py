#!/usr/bin/env python3
"""Tests for the STARS constellation orchestrator (constellation.climbs_freight_intake)."""
from __future__ import annotations

import ast
import http.client
import json
import os
import sys
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "ports")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ports import constellation_orchestrator as co  # noqa: E402
from kernel.ui import desktop_server  # noqa: E402

MODULE_PATH = ROOT / "ports" / "constellation_orchestrator.py"


def _snapshot(path: Path):
    out = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in sorted(dirnames):
            out.append(("d", str((Path(dirpath) / name).relative_to(path))))
        for name in sorted(filenames):
            fp = Path(dirpath) / name
            out.append(("f", str(fp.relative_to(path)), fp.stat().st_size, fp.stat().st_mtime_ns))
    return out


def _live_slot_count() -> int:
    with open(ROOT / "config" / "pin_registry.toml", "rb") as fh:
        return len(tomllib.load(fh)["modules"])


class PathHygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.mkdtemp(prefix="constellation_")
        self.root = os.path.join(self.td, "stage")
        os.makedirs(self.root)
        os.makedirs(os.path.join(self.td, "01_Legal"))
        os.symlink(os.path.join(self.td, "01_Legal"), os.path.join(self.root, "link_legal"))
        os.symlink("/tmp", os.path.join(self.root, "escape"))

    def _reject(self, export_dir: str) -> None:
        r = co.climbs_freight_intake(export_dir=export_dir, staging_root=self.root)
        self.assertFalse(r["ok"], export_dir)
        self.assertFalse(r["path_hygiene"]["ok"], export_dir)
        self.assertFalse(r["flagstaff"]["votes"]["path_hygiene"], export_dir)
        self.assertLess(r["flagstaff"]["votes_passed"], 6)

    def test_rejects_forbidden_remote_and_symlink(self) -> None:
        for p in (
            "01_Legal/out",
            "02_Assets/mesh",
            "JuniorSolana/export",
            "http://example.invalid/out",
            "https://example.invalid/out",
            "hf.co/models/x",
            "link_legal",
            "escape",
            "../outside",
        ):
            self._reject(p)

    def test_accepts_local_stage_dir(self) -> None:
        r = co.climbs_freight_intake(export_dir="ok_dir", staging_root=self.root)
        self.assertTrue(r["path_hygiene"]["ok"])
        self.assertTrue(r["ok"])

    def test_unpinned_and_vetoed_slugs(self) -> None:
        for mods in (
            ["JuniorClimbs", "NotAPinnedRepo"],
            ["JuniorSolana"],
            ["JuniorClimbs", "01_Legal/x"],
            ["02_Assets/y"],
            ["https://example.invalid/repo"],
            ["http://example.invalid/repo"],
            [],
        ):
            r = co.climbs_freight_intake(participating_modules=mods)
            self.assertFalse(r["pins"]["all_resolved"], mods)
            self.assertFalse(r["flagstaff"]["votes"]["pins_resolved"], mods)
            self.assertLess(r["flagstaff"]["votes_passed"], 6, mods)

    def test_default_modules_resolve_from_live_registry(self) -> None:
        r = co.climbs_freight_intake()
        slugs = [m["slug"] for m in r["pins"]["resolved"]]
        self.assertIn("JuniorClimbs", slugs)
        self.assertTrue(r["pins"]["registry_read_only"])
        self.assertEqual(r["pins"]["vetoed"], [])


class RegistryTests(unittest.TestCase):
    def test_registry_count_is_live(self) -> None:
        live = _live_slot_count()
        self.assertEqual(co.climbs_freight_intake()["registry_slot_count"], live)
        self.assertEqual(co.constellation_status()["registry_slot_count"], live)
        self.assertEqual(co.load_pin_registry()["registry_slot_count"], live)

    def test_registry_count_not_hardcoded(self) -> None:
        src = MODULE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("registry_slot_count\": 25", src)
        self.assertNotIn("registry_slot_count = 25", src)
        with tempfile.TemporaryDirectory() as td:
            alt = Path(td) / "pin_registry.toml"
            alt.write_text('[[modules]]\nslot = 1\nslug = "JuniorClimbs"\npin_status = "pin:live"\n'
                           '[[modules]]\nslot = 2\nslug = "goldend"\npin_status = "pin:live"\n', encoding="utf-8")
            res = co.resolve_participating_modules(["JuniorClimbs", "JuniorLand"], registry_path=alt)
            self.assertEqual(res["registry_slot_count"], 2)
            self.assertEqual([v["reason"] for v in res["vetoed"]], ["unpinned_slug"])

    def test_registry_dispatch(self) -> None:
        self.assertIn("constellation.climbs_freight_intake", co.CONSTELLATION_REGISTRY)
        r = co.run_constellation("constellation.climbs_freight_intake")
        self.assertTrue(r["ok"])
        bad = co.run_constellation("constellation.nope")
        self.assertFalse(bad["ok"])


class PipelineTests(unittest.TestCase):
    def test_winsor_and_absmean(self) -> None:
        w = co.winsor_p95([0.0, 1.0, -1.0, 2.0, 100.0])
        self.assertLessEqual(max(abs(v) for v in w["values"]), w["cap"])
        self.assertEqual(w["values"][-1], w["cap"])
        q = co.junior_absmean([0.0, 3.0, -3.0, 0.1])
        self.assertEqual(q["trits"], [0, 1, -1, 0])

    def test_packing_uses_stars_phase1(self) -> None:
        r = co.climbs_freight_intake()
        pk = r["packing"]
        self.assertEqual(pk["codec_backend"], "goldend.stars.trit_layout_router.pack_adaptive")
        self.assertIn(pk["layout"], ("i2_s", "base243", "bitcos", "csr_ternary"))
        self.assertTrue(pk["roundtrip_exact"])
        self.assertEqual(set(pk["candidate_wire_bytes"]), {"i2_s", "base243", "bitcos"})

    def test_sparse_prune_zero_false_negatives(self) -> None:
        r = co.climbs_freight_intake()
        self.assertEqual(r["filter_backend"], "goldend.stars.trit_layout_router")
        self.assertGreater(r["filter_stats"]["pruned"], 0)
        self.assertEqual(r["lookup"]["false_negatives"], 0)
        self.assertTrue(r["lookup"]["exact_vs_brute_force"])
        self.assertEqual(r["lookup"]["matches"], r["lookup"]["brute_force_matches"])

    def test_custom_sparse_candidates(self) -> None:
        base = co.climbs_freight_intake()
        q = base["freight_delta"]["trits"]
        dim = len(q)
        cands = [{"id": "match", "trits": list(q)}]
        for i in range(8):
            t = [0] * dim
            if i % 2:
                t[i % dim] = 1 if q[i % dim] == 0 else -q[i % dim]
            cands.append({"id": f"sparse_{i}", "trits": t})
        r = co.climbs_freight_intake(candidates=cands)
        self.assertGreater(r["filter_stats"]["pruned"], 0)
        self.assertEqual(r["lookup"]["false_negatives"], 0)
        self.assertEqual(r["lookup"]["matches"][0]["id"], "match")

    def test_stellation_note_report_only(self) -> None:
        n = co.climbs_freight_intake()["stellation_gravity_note"]
        self.assertEqual(n["stellations"], ["stell-06", "stell-08", "stell-09"])
        self.assertEqual(n["mode"], "report_only")
        self.assertIs(n["new_geometric_kernel"], False)

    def test_compute_heads_land_sea_python(self) -> None:
        h = co.climbs_freight_intake()["compute_heads"]
        self.assertIs(h["land_is_c_kernel"], False)
        self.assertIs(h["sea_is_c_kernel"], False)
        self.assertEqual(h["c_kernel_owner"], "goldend")
        self.assertIs(h["home_is_linux_kernel_tree"], False)
        self.assertIs(h["sea_pin_added"], False)
        self.assertTrue(h["placement_envelope"]["available"])
        self.assertTrue(h["compute_env"]["available"])


class CloseAndGateTests(unittest.TestCase):
    def test_close_256(self) -> None:
        r = co.climbs_freight_intake()
        self.assertEqual(len(r["close_256"]), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in r["close_256"]))
        self.assertEqual(r["close"], r["close_256"][:16])
        self.assertIs(r["close_16_is_auth_primitive"], False)
        body = {k: v for k, v in r.items() if k not in ("close", "close_256", "close_scope")}
        self.assertEqual(co.sha256_hex(body), r["close_256"])

    def test_flagstaff_six(self) -> None:
        r = co.climbs_freight_intake()
        self.assertEqual(r["flagstaff"]["votes_total"], 6)
        self.assertEqual(len(r["flagstaff"]["votes"]), 6)
        self.assertEqual(r["flagstaff"]["votes_passed"], 6)
        self.assertTrue(r["flagstaff"]["passed"])

    def test_flagstaff_less_than_six_on_failure(self) -> None:
        r = co.climbs_freight_intake(participating_modules=["nope"])
        self.assertLess(r["votes_passed"], 6)
        self.assertFalse(r["flagstaff"]["passed"])


class ThermalTests(unittest.TestCase):
    def test_shed_at_76c(self) -> None:
        r = co.climbs_freight_intake(temp_c=76)
        self.assertEqual(r["thermal_guard"], "THERMAL_GUARD_SHED_CAD")
        self.assertEqual(r["render_engine"], "SHED_TO_MANIFEST_ONLY")
        self.assertNotEqual(r["track"], "Track C")

    def test_boundary_72c(self) -> None:
        r = co.climbs_freight_intake(temp_c=72.0)
        self.assertEqual(r["thermal_guard"], "THERMAL_GUARD_SHED_CAD")
        self.assertEqual(r["render_engine"], "SHED_TO_MANIFEST_ONLY")

    def test_track_c(self) -> None:
        for kw in ({"temp_c": 84}, {"temp_c": 90}, {"soc_pct": 19.9}, {"temp_c": 40, "soc_pct": 10}):
            r = co.climbs_freight_intake(**kw)
            self.assertEqual(r["track"], "Track C", kw)
            self.assertEqual(r["render_engine"], "SHED_TO_MANIFEST_ONLY", kw)
        r = co.climbs_freight_intake(temp_c=40, soc_pct=80)
        self.assertEqual(r["thermal_guard"], "NOMINAL")


class JepaTests(unittest.TestCase):
    def _check_breach(self, metrics) -> None:
        with tempfile.TemporaryDirectory() as td:
            before = _snapshot(Path(td))
            cwd = os.getcwd()
            os.chdir(td)
            try:
                r = co.climbs_freight_intake(jepa_metrics=metrics)
            finally:
                os.chdir(cwd)
            self.assertEqual(_snapshot(Path(td)), before)
        self.assertEqual(r["jepa_status"], "CAVITY_QUARANTINE")
        self.assertTrue(r["in_memory_pin_rollback"])
        self.assertIs(r["disk_mutated"], False)
        self.assertEqual(r["rolled_back_pins"], list(reversed(r["pin_stack_before"])))
        self.assertEqual(r["pin_stack_after"], [])
        self.assertFalse(r["flagstaff"]["votes"]["jepa_within_bounds"])
        self.assertLess(r["flagstaff"]["votes_passed"], 6)
        self.assertEqual(r["writes_performed"], 0)

    def test_cavity_shear_breach(self) -> None:
        self._check_breach({"cavity_shear": 0.86})

    def test_l_jepa_breach(self) -> None:
        self._check_breach({"L_JEPA": 0.26})

    def test_within_bounds_no_rollback(self) -> None:
        r = co.climbs_freight_intake(jepa_metrics={"cavity_shear": 0.85, "L_JEPA": 0.25})
        self.assertEqual(r["jepa_status"], "JEPA_WITHIN_BOUNDS")
        self.assertFalse(r["in_memory_pin_rollback"])
        self.assertEqual(r["rolled_back_pins"], [])
        self.assertEqual(r["pin_stack_after"], r["pin_stack_before"])


class InvariantTests(unittest.TestCase):
    def test_apply_false_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            before_tmp = _snapshot(root)
            before_repo = sorted(os.listdir(ROOT / "ports"))
            cwd = os.getcwd()
            os.chdir(td)
            try:
                r = co.climbs_freight_intake(export_dir="out_dir", staging_root=td, apply=False)
                r2 = co.climbs_freight_intake(apply=True)
            finally:
                os.chdir(cwd)
            self.assertEqual(_snapshot(root), before_tmp)
            self.assertEqual(sorted(os.listdir(ROOT / "ports")), before_repo)
        self.assertIs(r["apply"], False)
        self.assertTrue(r["dry_run"])
        self.assertEqual(r["writes_performed"], 0)
        self.assertEqual(r["network_calls"], 0)
        self.assertIs(r2["apply"], False)
        self.assertTrue(r2["apply_requested"])
        self.assertEqual(r2["writes_performed"], 0)

    def test_standing_invariants(self) -> None:
        for r in (co.climbs_freight_intake(), co.constellation_status()):
            self.assertEqual(r["protocol"], "goldend-osai-omega/1")
            self.assertEqual(r["rate"], 0.05)
            self.assertIs(r["model_pull"], False)
            self.assertEqual(r["bind"], "127.0.0.1")
            self.assertEqual(r["JUNIOR_SVD"], 0)
            self.assertIs(r["ternary_as_key"], False)
            self.assertIs(r["parity_on_secret"], False)
            self.assertEqual(r["cross_boundary_auth"], "not_implemented_here")
            self.assertIs(r["new_crypto_claimed"], False)
            self.assertIs(r["watts_measured"], False)
            self.assertIs(r["m4_claimed"], False)
            self.assertEqual(len(r["safety_flags"]), 6)
            self.assertTrue(all(v is False for v in r["safety_flags"].values()))

    def test_no_crypto_imports(self) -> None:
        banned = {"hmac", "nacl", "cryptography", "ecdsa", "ed25519", "Crypto", "Cryptodome", "pqcrypto", "oqs"}
        for path in (MODULE_PATH, ROOT / "ports" / "test_constellation_orchestrator.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn(a.name.split(".")[0], banned, path.name)
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0], banned, path.name)


class LoopbackHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port_box = {"port": 0}
        handler = desktop_server.make_handler(cls.port_box)
        cls.server = desktop_server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = int(cls.server.server_address[1])
        cls.port_box["port"] = cls.port
        cls.host = cls.server.server_address[0]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def _req(self, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif method in ("POST", "PUT", "DELETE"):
            payload = b"{}"
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    def test_bind_loopback(self) -> None:
        self.assertEqual(self.host, "127.0.0.1")
        self.assertEqual(desktop_server.HOST, "127.0.0.1")

    def test_status(self) -> None:
        code, raw = self._req("GET", "/api/constellation/status")
        self.assertEqual(code, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertIs(data["read_only"], True)
        self.assertEqual(data["bind"], "127.0.0.1")
        self.assertEqual(data["registry_slot_count"], _live_slot_count())

    def test_run_forces_apply_false(self) -> None:
        code, raw = self._req("POST", "/api/constellation/run", {"apply": True, "temp_c": 76})
        self.assertEqual(code, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertIs(data["apply"], False)
        self.assertEqual(data["writes_performed"], 0)
        self.assertEqual(data["flagstaff"]["votes_passed"], 6)
        self.assertGreater(data["filter_stats"]["pruned"], 0)
        self.assertEqual(data["thermal_guard"], "THERMAL_GUARD_SHED_CAD")

    def test_run_veto_returns_400(self) -> None:
        for body in ({"export_dir": "01_Legal/out"}, {"participating_modules": ["JuniorSolana"]},
                     {"participating_modules": ["NotPinned"]}, {"constellation_id": "constellation.nope"}):
            code, raw = self._req("POST", "/api/constellation/run", body)
            self.assertEqual(code, 400, body)
            self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])

    def test_methods(self) -> None:
        for method in ("POST", "PUT", "DELETE"):
            code, _ = self._req(method, "/api/constellation/status")
            self.assertEqual(code, 405, method)
        for method in ("GET", "PUT", "DELETE"):
            code, _ = self._req(method, "/api/constellation/run")
            self.assertEqual(code, 405, method)
        for method in ("POST", "PUT", "DELETE"):
            code, _ = self._req(method, "/api/package/status")
            self.assertEqual(code, 405, method)
        code, _ = self._req("POST", "/api/protocol/status")
        self.assertEqual(code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
