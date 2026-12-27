#!/usr/bin/env python3
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import identity as ident

class TestIdentity(unittest.TestCase):
    def test_canonical_seal_stable(self):
        a, b = ident.identity(), ident.identity()
        self.assertEqual(a["identity_seal"], b["identity_seal"])
        self.assertEqual(len(a["identity_seal"]), 16)
        self.assertTrue(a["ok"], a["checks"])
        self.assertEqual(a["identity"]["name"], "JuniorLandSea")
        self.assertEqual(a["identity"]["slot"], "no-slot")
        self.assertFalse(a["identity"]["registry_slot"])
        self.assertFalse(a["identity"]["in_25_repo_registry"])
        self.assertEqual(a["pack_chain"]["latest_verified_sent"], 68)
    def test_desktop_mirror_no_drift(self):
        d = ident.identity(desktop_mirror=dict(ident.DESKTOP_MIRROR))
        self.assertEqual(d["desktop_drift"], []); self.assertTrue(d["ok"])
    def test_desktop_drift_reported_not_repaired(self):
        bad = dict(ident.DESKTOP_MIRROR); bad["slot"] = 25
        bad["vehicle"] = "Wrong Vehicle"
        d = ident.identity(desktop_mirror=bad)
        self.assertEqual(sorted(d["desktop_drift"]), ["slot", "vehicle"])
        self.assertFalse(d["ok"])
        self.assertEqual(d["identity"]["slot"], "no-slot")
    def test_kernel_handshake_bound(self):
        d = ident.identity()
        self.assertTrue(d["kernel"]["registry_ok"])
        self.assertIn(d["kernel"]["engine"], ("c11", "python"))
        if d["kernel"]["engine"] == "c11":
            self.assertTrue(d["kernel"]["kernel_verified"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
