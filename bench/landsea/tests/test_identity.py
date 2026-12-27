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

    def test_pack84_identity_v2_doctrine_and_per_field_drift(self):
        v1 = ident.identity()
        v2 = ident.identity_v2()
        self.assertTrue(v2["ok"], v2["checks"])
        self.assertEqual(v2["schema_version"], 2)
        self.assertIsNone(v2["slot"])
        self.assertEqual(v2["slot_label"], "no-slot")
        self.assertEqual(v2["pin_status"], "pin:probe-only")
        self.assertEqual(v2["registry_modules"], 25)
        self.assertFalse(v2["sea_registry_slot"])
        self.assertEqual(v2["sea_kernel_filter"]["sea_role"], "main_kernel_filter")
        self.assertFalse(v2["sea_kernel_filter"]["compute_placement_equals_registry_governance"])
        self.assertEqual(v2["legacy_identity_seal"], v1["identity_seal"])
        self.assertEqual(len(v2["identity_v2_seal"]), 16)
        self.assertEqual(v2["drift_mask_bytes"], 3)
        self.assertEqual(len(v2["drift_mask_trits"]), 11)
        self.assertEqual(v2["drift_mask_i2s_hex"], "000000")
        self.assertEqual(v2["drift_mask_purpose"], "drift_state_only")
        self.assertEqual(v2["pack_chain"]["latest_verified_sent"], 84)
        self.assertEqual(v2["pack_chain"]["close"], "3ec0929443d5f03b")

        # Per-field drift detection: reported, never repaired, 3B I2_S drift mask non-zero
        bad = dict(ident.DESKTOP_MIRROR)
        bad["slot"] = 25
        bad["vehicle"] = "Wrong Vehicle"
        drifted = ident.identity_v2(desktop_mirror=bad)
        self.assertFalse(drifted["ok"])
        self.assertFalse(drifted["drift_repaired"])
        self.assertEqual(sorted(drifted["desktop_drift"]), ["slot", "vehicle"])
        self.assertEqual(drifted["field_drift"]["slot"]["expected"], "no-slot")
        self.assertEqual(drifted["field_drift"]["slot"]["observed"], 25)
        self.assertFalse(drifted["field_drift"]["slot"]["repaired"])
        self.assertEqual(drifted["identity"]["slot"], "no-slot")
        self.assertNotEqual(drifted["drift_mask_i2s_hex"], "000000")
        self.assertEqual(drifted["drift_mask_trits"].count(-1), 2)

if __name__ == "__main__":
    unittest.main(verbosity=2)
