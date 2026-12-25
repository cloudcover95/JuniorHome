"""Dedicated GTK4 native screen test suite.

Protocol: goldend-osai-omega/1
Run under Xvfb (DISPLAY set) from the JuniorHome root:
    python3 -m unittest native.tests.test_screens
Skips cleanly when no DISPLAY is available.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1]
ROOT = NATIVE.parent
for p in (str(NATIVE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


@unittest.skipUnless(os.environ.get("DISPLAY"), "DISPLAY not set (run under Xvfb)")
class NativeScreensGTK4(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_env = {k: os.environ.get(k) for k in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "JH_NATIVE_PROFILE")}
        os.environ["XDG_CONFIG_HOME"] = str(Path(self.tmp.name) / "cfg")
        os.environ["XDG_DATA_HOME"] = str(Path(self.tmp.name) / "data")
        os.environ["XDG_STATE_HOME"] = str(Path(self.tmp.name) / "state")
        os.environ["JH_NATIVE_PROFILE"] = "screentest"

    def tearDown(self):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_all_screens_activate_navigate_and_persist_state(self):
        import gi
        gi.require_version("Gtk", "4.0")
        from gi.repository import GLib  # noqa: E402
        from jhapp.main import JuniorHomeApp, NAV  # noqa: E402
        from jhcore import climbs, osaibridge, state  # noqa: E402

        osaibridge._configured = False
        app = JuniorHomeApp(start_screen="home")
        results = {"visited": [], "flagstaff": "", "last_screen": "", "climbs_ok": False, "error": None}

        def drive():
            try:
                # 1. Visit every screen in NAV and ensure on_show succeeds
                for sid, _title in NAV:
                    shown = app.navigate(sid)
                    self.assertEqual(shown, sid)
                    self.assertEqual(app.stack.get_visible_child_name(), sid)
                    results["visited"].append(sid)

                # 2. Check HomeScreen Flagstaff 6-vote label
                app.navigate("home")
                results["flagstaff"] = app.screens["home"].flagstaff_lbl.get_text()

                # 3. Check persistence of last_screen
                app.navigate("settings")
                st, probs = state.load()
                self.assertEqual(probs, [])
                results["last_screen"] = st["last_screen"]

                # 4. Exercise Climbs end-to-end through the screens
                db = climbs.Climbs()
                r = db.add_member("Alex Peak", "alex@example.test")
                self.assertTrue(r.ok, r)
                qs = db.waiver_questions()
                self.assertTrue(db.sign_waiver(r["member_id"], [True] * len(qs), "Alex Peak").ok)
                self.assertTrue(db.check_in(r["member_id"]).ok)
                self.assertTrue(db.sell(r["member_id"], "day_pass", 20.0, "cash", "test").ok)
                for csid in ("climbs_members", "climbs_waiver", "climbs_checkin", "climbs_sales"):
                    app.navigate(csid)
                results["climbs_ok"] = True
            except Exception as e:
                results["error"] = f"{type(e).__name__}: {e}"
            finally:
                app.quit()
            return False

        GLib.timeout_add(150, drive)
        app.run([])
        app.shutdown_all()
        osaibridge._configured = False

        self.assertIsNone(results["error"], results["error"])
        self.assertEqual(len(results["visited"]), len(NAV))
        self.assertIn("PASS (6/6)", results["flagstaff"])
        self.assertEqual(results["last_screen"], "settings")
        self.assertTrue(results["climbs_ok"])


if __name__ == "__main__":
    unittest.main()
