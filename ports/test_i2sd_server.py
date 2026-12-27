#!/usr/bin/env python3
"""Tests for ports/i2sd_server.py — canonical gaia I2_S + MS export, loopback only."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import pack_i2s_hex  # noqa: E402
from ports.i2sd_server import (  # noqa: E402
    handle, pack_trits, run_selftest, serve, unpack_hex,
)


class PackTests(unittest.TestCase):
    def test_canonical_vector(self):
        self.assertEqual(pack_trits([0, 1, -1, 0], "gaia"), "24")
        self.assertEqual(pack_trits([0, 1, -1, 0], "ms"), "49")

    def test_gaia_matches_gaia_bus(self):
        for trits in ([1], [1, -1], [1, 1, 1, 1, 1], [-1] * 9, [0] * 7):
            self.assertEqual(pack_trits(list(trits), "gaia"),
                             pack_i2s_hex(list(trits)))

    def test_roundtrip_both_modes(self):
        trits = [1, 0, -1, 1, -1, -1, 0, 1, 0]
        for mode in ("gaia", "ms"):
            self.assertEqual(unpack_hex(pack_trits(trits, mode), len(trits), mode),
                             trits)

    def test_ms_padding_uses_zero_code(self):
        # Single 0 trit in ms mode: code 1 in every lane incl. padding.
        self.assertEqual(pack_trits([0], "ms"), "55")
        self.assertEqual(pack_trits([0], "gaia"), "00")

    def test_reserved_code_rejected(self):
        for mode in ("gaia", "ms"):
            with self.assertRaises(ValueError):
                unpack_hex("03", 1, mode)

    def test_unpack_validation(self):
        for args in (("2", 1, "gaia"), ("zz", 1, "gaia"), ("24", 5, "gaia"),
                     ("24", 0, "gaia"), ("24", True, "gaia"),
                     ("24", 4, "bogus")):
            with self.assertRaises(ValueError):
                unpack_hex(*args)


class HandleTests(unittest.TestCase):
    def test_pack_endpoint(self):
        status, payload = handle("POST", "/api/i2sd/pack",
                                 {"trits": [0, 1, -1, 0]}, 8767)
        self.assertEqual(status, 200)
        self.assertEqual((payload["gaia_hex"], payload["ms_hex"]), ("24", "49"))
        self.assertEqual(len(payload["close"]), 16)

    def test_pack_rejects_bad_trits(self):
        for body in ({"trits": []}, {"trits": [2]}, {"trits": [True]},
                     {"trits": [0.5]}, {"trits": [1], "extra": 1}, None):
            status, _ = handle("POST", "/api/i2sd/pack", body, 8767)
            self.assertEqual(status, 400, body)

    def test_status_flags_false(self):
        status, payload = handle("GET", "/api/i2sd/status", None, 8767)
        self.assertEqual(status, 200)
        self.assertEqual(payload["bind"], "127.0.0.1")
        self.assertFalse(any(payload["flags"].values()))
        self.assertEqual(payload["rate"], 0.05)

    def test_unknown_route_404(self):
        status, _ = handle("GET", "/api/i2sd/nope", None, 8767)
        self.assertEqual(status, 404)


class ServerTests(unittest.TestCase):
    def test_non_loopback_host_refused(self):
        with self.assertRaises(ValueError):
            serve(host="192.0.2.1", port=0)

    def test_live_transient_port(self):
        result = run_selftest()
        self.assertTrue(result["ok"])
        self.assertTrue(result["rebind_403"])


if __name__ == "__main__":
    unittest.main()
