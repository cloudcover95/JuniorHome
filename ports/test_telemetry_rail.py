#!/usr/bin/env python3
"""Tests for ports/telemetry_rail.py — continuous loopback telemetry rail."""
import http.client
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ports import telemetry_rail as tr  # noqa: E402

SRC = (ROOT / "ports" / "telemetry_rail.py").read_text(encoding="utf-8")


def scripted(script):
    idx = {"i": 0}

    def make(name):
        def fn():
            st = script[min(idx["i"], len(script) - 1)][name]
            return tr._plane(name, st, {}, [] if st == "ok" else ["i2sd_offline" if name == "mcp" else "probe_exception"])
        return fn
    return {n: make(n) for n in tr.PLANES}, idx


def allst(s):
    return {n: s for n in tr.PLANES}


class ProbeTests(unittest.TestCase):
    def test_mcp_probe_shape(self):
        p = tr.probe_mcp()
        self.assertEqual(p["plane"], "mcp")
        self.assertIn(p["status"], tr.STATES)
        self.assertTrue(p["checks"]["i2sd_module_available"])
        for name in ("goldend", "JuniorLand", "JuniorSea", "web3node"):
            self.assertIn(name, p["checks"]["mcp_stdio_entrypoints"])
        self.assertIn("reachable", p["checks"]["i2sd_loopback"])

    def test_mcp_offline_is_degraded_not_faked(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nothing listens here now
        p = tr.probe_mcp(i2sd_port=port)
        self.assertFalse(p["checks"]["i2sd_loopback"]["reachable"])
        self.assertIn("i2sd_offline", p["reasons"])
        self.assertEqual(p["status"], "degraded")
        self.assertFalse(p["online"])

    def test_mcp_online_when_i2sd_answers(self):
        from ports.i2sd_server import serve
        srv = serve(port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            p = tr.probe_mcp(i2sd_port=srv.server_address[1])
            self.assertTrue(p["checks"]["i2sd_loopback"]["reachable"])
            self.assertNotIn("i2sd_offline", p["reasons"])
        finally:
            srv.shutdown(); srv.server_close(); th.join(5)

    def test_i2sd_probe_refuses_non_loopback(self):
        r = tr.probe_i2sd(host="0.0.0.0")
        self.assertTrue(r["refused"])
        self.assertFalse(r["reachable"])

    def test_image_kernel_honest(self):
        p = tr.probe_image_kernel()
        self.assertTrue(p["userspace_only"])
        self.assertTrue(p["checks"]["kernel_tree"])
        for k in ("vmlinuz", "iso", "ml_kem"):
            self.assertIsInstance(p[k], bool)
            self.assertEqual(p[k], bool(p["checks"]["artifacts"][k]))
        self.assertEqual(p["status"], "ok")

    def test_image_kernel_missing_tree_critical(self):
        with tempfile.TemporaryDirectory() as td:
            p = tr.probe_image_kernel(Path(td))
            self.assertEqual(p["status"], "critical")
            self.assertFalse(p["vmlinuz"])

    def test_goldend_mce(self):
        p = tr.probe_goldend_mce()
        self.assertEqual(p["status"], "ok", p)
        self.assertTrue(p["checks"]["loopback_guard_rejects_0_0_0_0"])
        self.assertTrue(p["checks"]["gaia_proto"]["protocol_ok"])

    def test_agi(self):
        p = tr.probe_agi()
        self.assertIn(p["status"], tr.STATES)
        self.assertTrue(p["checks"]["imports"]["ports.osai.juniorllm"])
        self.assertTrue(p["checks"]["imports"]["src.junioragi"])
        self.assertEqual(p["checks"]["scale_flip_budget"]["scale"], "4B")
        self.assertIn("headroom", p["checks"])


class LoopTests(unittest.TestCase):
    def test_continuous_thread_and_ring(self):
        eng = tr.TelemetryEngine(interval=0.05)
        eng.ring = __import__("collections").deque(maxlen=3)
        eng.start()
        self.assertTrue(eng.running)
        deadline = time.time() + 5
        while eng.tick < 5 and time.time() < deadline:
            time.sleep(0.02)
        eng.stop()
        self.assertFalse(eng.running)
        self.assertGreaterEqual(eng.tick, 5)
        self.assertLessEqual(len(eng.ring), 3)
        stopped_at = eng.tick
        time.sleep(0.2)
        self.assertEqual(eng.tick, stopped_at)

    def test_sample_once_deterministic_shape(self):
        probes, _ = scripted([allst("ok")])
        eng = tr.TelemetryEngine(probes=probes)
        a = eng.sample_once()
        b = eng.sample_once()
        self.assertEqual(a["tick"] + 1, b["tick"])
        self.assertEqual(a["overall"], "ok")
        self.assertTrue(a["ts"].endswith("Z"))
        self.assertEqual(a["protocol"], "goldend-osai-omega/1")
        self.assertEqual(a["rate"], 0.05)

    def test_probe_exception_is_critical(self):
        probes, _ = scripted([allst("ok")])
        def boom():
            raise RuntimeError("x")
        probes["agi"] = boom
        snap = tr.TelemetryEngine(probes=probes).sample_once()
        self.assertEqual(snap["planes"]["agi"]["status"], "critical")


class AlertTests(unittest.TestCase):
    def test_transitions_and_dedupe(self):
        script = [allst("ok"), allst("ok"),
                  {**allst("ok"), "mcp": "degraded"},
                  {**allst("ok"), "mcp": "degraded"},
                  {**allst("ok"), "mcp": "critical"},
                  allst("ok")]
        probes, idx = scripted(script)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "alerts.jsonl"
            eng = tr.TelemetryEngine(probes=probes, history_path=path)
            for i in range(len(script)):
                idx["i"] = i
                eng.sample_once()
            h = eng.alerts.snapshot()
            self.assertEqual([e["transition"] for e in h["history"]],
                             ["ok->degraded", "degraded->critical", "resolved"])
            self.assertEqual(h["deduped_repeats"], 4 * 6 - 3)
            self.assertEqual(h["active"], [])
            rows = [json.loads(l) for l in path.read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            for e in h["history"]:
                self.assertTrue(e["ts"].endswith("Z"))

    def test_active_alert_open(self):
        probes, _ = scripted([{**allst("ok"), "agi": "critical"}])
        eng = tr.TelemetryEngine(probes=probes)
        eng.sample_once()
        h = eng.alerts.snapshot()
        self.assertEqual(len(h["active"]), 1)
        self.assertEqual(h["active"][0]["plane"], "agi")


class RecoveryTests(unittest.TestCase):
    def test_guided_recovery(self):
        probes, _ = scripted([{**allst("ok"), "mcp": "degraded", "agi": "critical"}])
        snap = tr.TelemetryEngine(probes=probes).sample_once()
        plans = snap["recovery"]
        self.assertEqual({p["plane"] for p in plans}, {"mcp", "agi"})
        for p in plans:
            self.assertFalse(p["destructive"])
            self.assertFalse(p["auto_safe"])
            self.assertFalse(p["model_pull"])
            self.assertTrue(p["reason"] and p["check"] and p["verify"])
            self.assertEqual(len(p["pin"]), 16)

    def test_no_recovery_when_ok(self):
        probes, _ = scripted([allst("ok")])
        self.assertEqual(tr.TelemetryEngine(probes=probes).sample_once()["recovery"], [])


class LedgerTests(unittest.TestCase):
    def test_chain_and_tamper(self):
        script = [allst("ok"), {**allst("ok"), "mcp": "degraded"}, allst("ok")]
        probes, idx = scripted(script)
        with tempfile.TemporaryDirectory() as td:
            eng = tr.TelemetryEngine(probes=probes, ledger_path=Path(td) / "l.jsonl")
            for i in range(3):
                idx["i"] = i
                eng.sample_once()
            rows = eng.ledger.all_rows()
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["prev_hash"], tr.GENESIS)
            for a, b in zip(rows, rows[1:]):
                self.assertEqual(b["prev_hash"], a["entry_hash"])
            v = eng.ledger.verify()
            self.assertTrue(v["ok"])
            self.assertEqual(v["head"], eng.ledger.head)
            for r in rows:
                self.assertEqual(r["protocol"], tr.PROTOCOL)
                self.assertEqual(r["rate"], 0.05)
                self.assertEqual(len(r["pin"]), 16)
                self.assertTrue(r["flags"]["paper"])
                self.assertFalse(any(val for k, val in r["flags"].items() if k != "paper"))
            bad = json.loads(json.dumps(rows))
            bad[1]["payload"]["overall"] = "ok"
            self.assertFalse(tr.verify_chain(bad)["ok"])
            bad2 = json.loads(json.dumps(rows))
            del bad2[1]
            self.assertFalse(tr.verify_chain(bad2)["ok"])
            reloaded = tr.Ledger(path=Path(td) / "l.jsonl")
            self.assertEqual(reloaded.head, eng.ledger.head)

    def test_steady_state_does_not_grow_ledger(self):
        probes, _ = scripted([allst("ok")])
        eng = tr.TelemetryEngine(probes=probes)
        for _ in range(4):
            eng.sample_once()
        self.assertEqual(eng.ledger.count, 1)


class QuantTests(unittest.TestCase):
    def _q(self, states, open_alerts=0):
        planes = {n: {"status": s} for n, s in zip(tr.PLANES, states)}
        return tr.quant_signal(planes, open_alerts)

    def test_ternary_mapping(self):
        q = self._q(["ok", "degraded", "critical", "ok"])
        self.assertEqual(q["trits"], [1, 0, -1, 1])
        self.assertEqual(q["regime"], "halt")
        self.assertFalse(q["risk_gate"]["allow_paper_step"])

    def test_healthy_and_caution(self):
        self.assertEqual(self._q(["ok"] * 4)["regime"], "healthy")
        self.assertEqual(self._q(["ok", "degraded", "ok", "ok"])["regime"], "caution")
        self.assertEqual(self._q(["ok"] * 4, open_alerts=1)["alert_pressure_trit"], 0)

    def test_live_never_allowed(self):
        for s in tr.STATES:
            q = self._q([s] * 4)
            self.assertFalse(q["risk_gate"]["allow_live_execution"])
            self.assertTrue(q["paper_only"])
            self.assertTrue(all(t in (-1, 0, 1) for t in q["vector"]))

    def test_deterministic(self):
        self.assertEqual(self._q(["ok", "ok", "degraded", "ok"]), self._q(["ok", "ok", "degraded", "ok"]))


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = tr.TelemetryEngine(interval=0.05)
        cls.eng.start()
        cls.srv = tr.serve(cls.eng, port=0)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close(); cls.eng.stop(); cls.th.join(5)

    def get(self, path, headers=None, method="GET"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Host": f"127.0.0.1:{self.port}"}
        h.update(headers or {})
        c.request(method, path, headers=h)
        r = c.getresponse()
        body = r.read()
        ct = r.getheader("Content-Type")
        c.close()
        return r.status, body, ct

    def test_bound_loopback(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_endpoints(self):
        for ep in ("/health", "/api/telemetry/snapshot", "/api/telemetry/alerts",
                   "/api/telemetry/recovery", "/api/telemetry/ledger", "/api/telemetry/quant"):
            s, b, _ = self.get(ep)
            self.assertEqual(s, 200, ep)
            d = json.loads(b)
            self.assertEqual(d["protocol"], "goldend-osai-omega/1")
        s, b, _ = self.get("/api/telemetry/snapshot")
        d = json.loads(b)
        self.assertEqual(set(d["planes"]), set(tr.PLANES))
        self.assertIn("ledger_head", d)
        self.assertIn("quant", d)
        s, b, _ = self.get("/api/telemetry/ledger")
        self.assertTrue(json.loads(b)["integrity"]["ok"])
        self.assertEqual(self.get("/nope")[0], 404)
        self.assertEqual(self.get("/health", method="POST")[0], 405)

    def test_sse_stream_live(self):
        before = self.eng.tick
        s, b, ct = self.get("/api/telemetry/stream?limit=3")
        self.assertEqual(s, 200)
        self.assertTrue(ct.startswith("text/event-stream"))
        events = [l for l in b.decode().splitlines() if l.startswith("data: ")]
        self.assertEqual(len(events), 3)
        ticks = [json.loads(l[6:])["tick"] for l in events]
        self.assertEqual(ticks, sorted(set(ticks)))
        self.assertGreater(ticks[-1], before)

    def test_ndjson_stream(self):
        s, b, ct = self.get("/api/telemetry/stream?format=ndjson&limit=2")
        self.assertEqual(s, 200)
        self.assertTrue(ct.startswith("application/x-ndjson"))
        rows = [json.loads(l) for l in b.decode().splitlines() if l.strip()]
        self.assertEqual(len(rows), 2)

    def test_guards(self):
        self.assertEqual(self.get("/health", {"Host": "evil.example"})[0], 403)
        self.assertEqual(self.get("/health", {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.get("/health", {"Host": f"localhost:{self.port}"})[0], 200)

    def test_non_loopback_bind_rejected(self):
        for host in ("0.0.0.0", "::", "192.168.1.10", "localhost"):
            with self.assertRaises(ValueError):
                tr.serve(self.eng, host=host, port=0)


class CliAndHygieneTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "ports" / "telemetry_rail.py"), *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=120)

    def test_selftest(self):
        r = self.run_cli("--selftest")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(json.loads(r.stdout)["ok"])

    def test_once(self):
        r = self.run_cli("--once")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(json.loads(r.stdout)["overall"], tr.STATES)

    def test_serve_rejects_all_interfaces(self):
        r = self.run_cli("--serve", "--host", "0.0.0.0", "--port", "0")
        self.assertEqual(r.returncode, 2)
        self.assertIn("127.0.0.1", r.stdout)

    def test_mcp_federation_and_land_sea_fields(self):
        mcp = tr.probe_mcp(tr.REPO_ROOT)
        fp = mcp["checks"]["federation_packages"]
        self.assertEqual(set(fp), {"juniorland", "juniorsea", "goldend"})
        self.assertTrue(all(isinstance(v, bool) for v in fp.values()))
        ls = tr.land_sea_span()
        self.assertTrue(ls["coord_handoff_ok"])
        self.assertEqual(ls["touring_vehicle"], "Touring")
        self.assertEqual(ls["seacraft_vessel"], "SeaCraft")

    def test_hygiene(self):
        for bad in ("/Users/", "/home/hatch/", "<script", "javascript:"):
            self.assertNotIn(bad, SRC)
        self.assertNotIn("urllib.request", SRC)
        self.assertNotIn("requests", SRC.replace("evaluate_request", ""))
        self.assertEqual(tr.pin("a", "b", "c"),
                         __import__("hashlib").sha256(b"a|b|c").hexdigest()[:16])


if __name__ == "__main__":
    unittest.main()
