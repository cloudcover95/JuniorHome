"""Unit tests for native/jhcore (supervisor, settings, paths, logs, gate, osaibridge,
Climbs storage, modules_local).

Protocol: goldend-osai-omega/1
Run from the JuniorHome root:  python3 -m unittest discover -s native/tests -t .
Uses a temporary HOME and JH_NATIVE_PROFILE so real user data is never touched.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1]
ROOT = NATIVE.parent
for p in (str(NATIVE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

_TMP = tempfile.mkdtemp(prefix="jh-core-test-")
os.environ["HOME"] = _TMP
for k in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "JH_RESOURCES"):
    os.environ.pop(k, None)
os.environ["JH_NATIVE_PROFILE"] = "coretest"

from jhcore import climbs, gate, logs, modules_local, osaibridge, paths, settings  # noqa: E402
from jhcore.supervisor import HOST, InstanceLock, ServiceSpec, Supervisor, free_port, port_in_use  # noqa: E402

PY = sys.executable
HTTP = "from http.server import HTTPServer, BaseHTTPRequestHandler\n" \
       "class H(BaseHTTPRequestHandler):\n" \
       "    def do_GET(self):\n        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n" \
       "    def log_message(self, *a):\n        pass\n" \
       "import sys\nHTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n"


def free_tcp_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


class Paths(unittest.TestCase):
    def test_profile_suffix_and_xdg_layout(self):
        self.assertEqual(paths.config_dir(), Path(_TMP) / ".config" / "juniorhome-coretest")
        self.assertEqual(paths.data_dir(), Path(_TMP) / ".local" / "share" / "juniorhome-coretest")
        self.assertEqual(paths.state_dir(), Path(_TMP) / ".local" / "state" / "juniorhome-coretest")
        self.assertEqual(paths.log_dir(), paths.state_dir() / "logs")

    def test_source_mode_finds_repos(self):
        if paths.resources_root() is None:
            self.assertEqual(paths.install_mode(), "source")
            self.assertTrue((paths.frameforge_root() / "python" / "frameforge" / "sim.py").is_file())
            self.assertTrue((paths.frameforge2d_root() / "engine").is_dir())

    def test_ensure_dirs(self):
        paths.ensure_dirs()
        for d in (paths.config_dir(), paths.data_dir(), paths.state_dir(), paths.log_dir()):
            self.assertTrue(d.is_dir())


class Settings(unittest.TestCase):
    def test_defaults_when_missing(self):
        f = settings.settings_file()
        if f.exists():
            f.unlink()
        s, problems = settings.load()
        self.assertEqual(s["ollama_url"], "http://127.0.0.1:11434")
        self.assertEqual(problems, [])

    def test_invalid_values_fall_back_with_problem(self):
        s, problems = settings.validate({"ff2d_port": 80, "restart_limit": 999, "theme": "neon",
                                         "ollama_url": "not a url"})
        self.assertEqual(s["ff2d_port"], settings.DEFAULTS["ff2d_port"])
        self.assertEqual(s["restart_limit"], settings.DEFAULTS["restart_limit"])
        self.assertEqual(s["theme"], "dark")
        self.assertEqual(s["ollama_url"], settings.DEFAULTS["ollama_url"])
        self.assertGreaterEqual(len(problems), 3)

    def test_save_and_reload(self):
        s, _ = settings.load()
        s["theme"] = "light"
        s["restart_limit"] = 2
        settings.save(s)
        again, problems = settings.load()
        self.assertEqual(again["theme"], "light")
        self.assertEqual(again["restart_limit"], 2)
        self.assertEqual(problems, [])

    def test_corrupt_file_uses_defaults(self):
        settings.settings_file().parent.mkdir(parents=True, exist_ok=True)
        settings.settings_file().write_text("{not json")
        s, problems = settings.load()
        self.assertEqual(s["theme"], "dark")
        self.assertTrue(problems)


class Logs(unittest.TestCase):
    def test_rotate_file(self):
        p = logs.service_log_path("rot")
        p.write_bytes(b"x" * 2000)
        self.assertTrue(logs.rotate_file(p, 1000, 3))
        self.assertTrue(p.with_name(p.name + ".1").exists())
        self.assertFalse(logs.rotate_file(p, 1000, 3))


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.sup = Supervisor({"restart_limit": 2, "restart_window_s": 60, "health_interval_s": 1})

    def tearDown(self):
        self.sup.stop_all()

    def http_spec(self, name, port):
        return ServiceSpec(name=name, label=name, cmd=lambda p: [PY, "-c", HTTP, str(p)],
                           preferred_port=port, health_path="/", startup_timeout=10)

    def test_start_health_and_clean_stop(self):
        port = free_tcp_port()
        self.sup.register(self.http_spec("svc", port))
        st = self.sup.ensure("svc")
        self.assertEqual(st["state"], "running", st)
        self.assertEqual(st["port"], port)
        self.assertTrue(port_in_use(port))
        pid = st["pid"]
        self.sup.stop("svc")
        self.assertEqual(self.sup.get("svc")["state"], "stopped")
        self.assertIsNotNone(pid)
        deadline = time.time() + 3
        while port_in_use(port) and time.time() < deadline:
            time.sleep(0.1)
        self.assertFalse(port_in_use(port))

    def test_ensure_is_idempotent(self):
        self.sup.register(self.http_spec("svc", free_tcp_port()))
        a = self.sup.ensure("svc")
        b = self.sup.ensure("svc")
        self.assertEqual(a["pid"], b["pid"])

    def test_busy_port_moves_to_free_port(self):
        port = free_tcp_port()
        blocker = socket.socket()
        blocker.bind((HOST, port))
        blocker.listen(1)
        try:
            self.sup.register(self.http_spec("svc", port))
            st = self.sup.ensure("svc")
            self.assertEqual(st["state"], "running", st)
            self.assertNotEqual(st["port"], port)
            self.assertTrue(st["port_moved"])
            self.assertIn("busy", st["detail"])
        finally:
            blocker.close()

    def test_free_port_reports_preferred_when_free(self):
        port = free_tcp_port()
        self.assertEqual(free_port(port), (port, False))

    def test_crash_restart_then_limit(self):
        # Starts, serves briefly? No: exits with code 1 after becoming healthy is hard for http.
        # Use a process that stays alive, then kill it by its exact pid.
        self.sup.register(self.http_spec("svc", free_tcp_port()))
        st = self.sup.ensure("svc")
        self.assertEqual(st["state"], "running", st)
        seen = []
        for i in range(2):
            pid = self.sup.services["svc"].proc.pid
            os.kill(pid, 9)
            self.sup.services["svc"].proc.wait(timeout=5)
            self.sup.check_once()
            time.sleep(0.5)
            self.sup.check_once()
            cur = self.sup.get("svc")
            seen.append(cur["state"])
            self.assertNotEqual(self.sup.services["svc"].proc.pid if self.sup.services["svc"].proc else None, pid)
        self.assertEqual(self.sup.get("svc")["restarts"], 2)
        pid = self.sup.services["svc"].proc.pid
        os.kill(pid, 9)
        self.sup.services["svc"].proc.wait(timeout=5)
        self.sup.check_once()
        cur = self.sup.get("svc")
        self.assertEqual(cur["state"], "failed", (seen, cur))
        self.assertIn("restart limit", cur["detail"])
        self.sup.reset_failed("svc")
        self.assertEqual(self.sup.ensure("svc")["state"], "running")

    def test_missing_command_fails_with_error(self):
        self.sup.register(ServiceSpec(name="bad", label="bad", cmd=lambda p: ["/nonexistent/jh-binary"]))
        st = self.sup.ensure("bad")
        self.assertEqual(st["state"], "failed")
        self.assertIn("could not start", st["detail"])

    def test_stop_all_stops_children(self):
        self.sup.register(self.http_spec("a", free_tcp_port()))
        self.sup.register(self.http_spec("b", free_tcp_port()))
        pa = self.sup.ensure("a")["pid"]
        pb = self.sup.ensure("b")["pid"]
        self.sup.stop_all()
        for pid in (pa, pb):
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


class Lock(unittest.TestCase):
    def test_second_instance_refused_until_release(self):
        a = InstanceLock()
        self.assertTrue(a.acquire())
        try:
            code = ("import sys; sys.path[:0]=%r\nfrom jhcore.supervisor import InstanceLock\n"
                    "print(InstanceLock().acquire())\n") % ([str(NATIVE)])
            env = dict(os.environ)
            out = subprocess.run([PY, "-c", code], capture_output=True, text=True, env=env, timeout=20)
            self.assertEqual(out.stdout.strip(), "False", out.stderr)
            self.assertEqual(a.owner_pid(), os.getpid())
        finally:
            a.release()
        b = InstanceLock()
        self.assertTrue(b.acquire())
        b.release()


class Gate(unittest.TestCase):
    def test_locked_flags_and_protocol(self):
        e = gate.secure({"action": "test", "paper": False, "model_pull": True, "mint": True,
                         "socket": True, "binding": True, "custodial": True})
        self.assertTrue(e["paper"])
        for k in ("model_pull", "mint", "socket", "binding", "custodial"):
            self.assertFalse(e[k], k)
        self.assertEqual(e["protocol"], "goldend-osai-omega/1")

    def test_record_writes_under_app_folders(self):
        e = gate.record("test.action", {"k": "v"})
        self.assertNotIn("receipt_error", e)
        log = paths.state_dir() / "actions.jsonl"
        self.assertTrue(log.is_file())
        self.assertIn("test.action", log.read_text())
        self.assertTrue((paths.data_dir() / "gaia_mesh").is_dir())
        self.assertFalse((Path(_TMP) / ".juniorhome" / "gaia_mesh").exists())


class OsaiBridge(unittest.TestCase):
    def test_imports_ports_osai(self):
        self.assertEqual(osaibridge.location(), "ports.osai")

    def test_missing_function_reports_not_available(self):
        ok, msg = osaibridge.call("omega", "no_such_function_xyz")
        self.assertFalse(ok)
        self.assertIn("not available yet", msg)

    def test_missing_module_reports_not_available(self):
        ok, msg = osaibridge.call("no_such_module_xyz", "anything")
        self.assertFalse(ok)
        self.assertIn("not available yet", msg)

    def test_real_function_returns_value(self):
        ok, t = osaibridge.call("prompts", "templates")
        self.assertTrue(ok, t)

    def test_no_core_fallback(self):
        src = (NATIVE / "jhcore" / "osaibridge.py").read_text()
        self.assertNotIn('"core.', src)
        self.assertNotIn("('ports.osai', 'core')", src)


class ClimbsStorage(unittest.TestCase):
    def setUp(self):
        self.db = Path(tempfile.mkdtemp(prefix="climbs-", dir=_TMP)) / "climbs.sqlite3"
        self.c = climbs.Climbs(self.db)

    def test_member_waiver_checkin_sale_persist_across_reopen(self):
        r = self.c.add_member("Test Climber", "t@example.com")
        self.assertTrue(r.ok, r)
        mid = r["member_id"]
        ci = self.c.check_in(mid)
        self.assertFalse(ci.ok)
        self.assertIn("no check-in was recorded", ci["error"])
        qs = self.c.waiver_questions()
        w = self.c.sign_waiver(mid, [True] * len(qs), "Test Climber")
        self.assertTrue(w.ok, w)
        ci = self.c.check_in(mid)
        self.assertTrue(ci.ok, ci)
        s = self.c.sell(mid, "day_pass", 15)
        self.assertTrue(s.ok, s)
        again = climbs.Climbs(self.db)
        counts = again.counts()
        self.assertEqual(counts["members"], 1)
        self.assertEqual(counts["checkins"], 1)
        self.assertEqual(counts["transactions"], 1)
        self.assertGreaterEqual(counts["waivers"], 1)
        self.assertEqual(again.member(mid)["status"], "active")

    def test_errors_are_honest(self):
        self.assertFalse(self.c.add_member("")["ok"])
        self.assertFalse(self.c.check_in("nobody")["ok"])
        r = self.c.add_member("Second")
        self.assertFalse(self.c.sell(r["member_id"], "day_pass", -3)["ok"])
        self.assertFalse(self.c.sell("nobody", "day_pass", 5)["ok"])
        self.assertEqual(self.c.counts()["transactions"], 0)


class LocalModules(unittest.TestCase):
    def test_stonefield(self):
        self.assertNotIn("error", modules_local.stonefield_status())
        self.assertNotIn("error", modules_local.stonefield_tick())

    def test_koirig(self):
        self.assertNotIn("error", modules_local.koirig_names())

    def test_hardware_readonly(self):
        h = modules_local.hardware_status()
        self.assertIsInstance(h, dict)

    def test_cub_mesh(self):
        m = modules_local.cub_mesh()
        self.assertTrue(m.get("vertices"), m)
        self.assertTrue(m.get("faces"), m)


if __name__ == "__main__":
    unittest.main()
