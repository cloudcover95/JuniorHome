#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Unit tests for the 28-slot pin registry promotion & unified layered carrier (L0/L1/L3)."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from kernel.engines import carrier_layer
from kernel.registry import pin_state
from kernel.ui import desktop_server, identity_binding, juniorhome_tritpack_wrapper
from ports import mcp_os_mce_rail
from ports.osai import mce
from src.juniorllm.memory.memory_backend import JuniorLLMMemoryBackend, MemoryRecord


class TestCarrierLayerAnd28SlotRegistry(unittest.TestCase):
    def test_28_slot_pin_registry_and_triad(self) -> None:
        st = pin_state.build_pin_state()
        self.assertTrue(st["ok"], st["violations"])
        inv = st["invariants"]
        self.assertEqual(inv["module_count"], 28)
        self.assertEqual(inv["slot5_slug"], "JuniorMemSys")
        self.assertTrue(inv["sea_slot_present"])
        self.assertTrue(inv["slot26"])
        self.assertEqual(inv["slot26_slug"], "JuniorLand")
        self.assertEqual(inv["slot27_slug"], "JuniorSea")
        self.assertEqual(inv["slot28_slug"], "goldend")
        self.assertEqual(inv["pinned_triad_slots"], {"JuniorLand": 26, "JuniorSea": 27, "goldend": 28})
        slot25 = [m for m in st["modules"] if m["slot"] == 25][0]
        self.assertEqual(slot25["slug"], "JuniorSolana")
        self.assertEqual(slot25["state"], "ARCHIVED_BLOCKED")
        self.assertFalse(slot25["build_allowed"])
        # Non-slot probe-only peers remain probe-only
        peers = {p["slug"]: p for p in st["federation_peers"]}
        self.assertEqual(peers["JuniorLandSea"]["pin_governance"], "pin:probe-only")
        self.assertIsNone(peers["JuniorLandSea"]["slot"])
        self.assertEqual(peers["JuniorDeck"]["pin_governance"], "pin:probe-only")

    def test_three_identity_surfaces_converge_no_drift(self) -> None:
        ib = identity_binding.build_identity_binding()
        self.assertEqual(ib["status"], "no_drift")
        self.assertFalse(ib["drift_detected"])
        self.assertFalse(ib["auto_repair"])
        self.assertTrue(ib["pin_registry"]["ok"])
        self.assertEqual(ib["pin_registry"]["modules"], 28)

        wrap = juniorhome_tritpack_wrapper.build_integrated_tritpack_status()
        self.assertTrue(wrap["pin_registry"]["ok"])
        self.assertEqual(wrap["pin_registry"]["modules"], 28)
        self.assertTrue(wrap["identity_v2"]["ok"])

    def test_carrier_frame_codecs_and_strict_rejections(self) -> None:
        sample = [0, 1, -1, 0, 1, 1, -1, 0, -1, 0, 1]
        for codec in ("gaia_i2s", "ms_i2s", "base243"):
            frame = carrier_layer.encode_carrier_frame(sample, codec=codec, route_target="mce->juniorllm")
            self.assertEqual(frame.protocol, "goldend-osai-omega/1")
            self.assertEqual(frame.rate, 0.05)
            self.assertEqual(len(frame.receipt), 16)
            self.assertEqual(carrier_layer.decode_carrier_frame(frame), sample)

        # Dual I2_S canonical byte parity
        self.assertEqual(carrier_layer.pack_i2s([0, 1, -1, 0], "gaia_i2s").hex(), "24")
        self.assertEqual(carrier_layer.pack_i2s([0, 1, -1, 0], "ms_i2s").hex(), "49")

        # Strict 0b11 crumb rejection
        with self.assertRaises(ValueError):
            carrier_layer.unpack_i2s(bytes([0b00_00_00_11]), 4, "gaia_i2s")
        with self.assertRaises(ValueError):
            carrier_layer.unpack_i2s(bytes([0b11_00_00_00]), 4, "ms_i2s")

        # Strict base243 >= 243 byte rejection
        for bad in (243, 244, 255):
            with self.assertRaises(ValueError):
                carrier_layer.unpack_base243((5).to_bytes(2, "big") + bytes([bad]))

        # Tampered receipt rejected
        bad_frame = carrier_layer.CarrierFrame(
            **{**carrier_layer.encode_carrier_frame(sample, codec="gaia_i2s").to_dict(), "receipt": "0" * 16}
        )
        with self.assertRaises(ValueError):
            carrier_layer.decode_carrier_frame(bad_frame)

    def test_l0_l1_exact_topk_parity_both_regimes(self) -> None:
        # dim <= 64 -> tp_route_key_matrix_planes
        q64 = [[((i * 2 + q) % 3) - 1 for i in range(64)] for q in range(4)]
        r64 = [[((i * 5 + r) % 3) - 1 for i in range(64)] for r in range(20)]
        l0_64 = carrier_layer.l0_route_topk(q64, r64, k=5)
        l1_64 = carrier_layer.route_topk_trits(q64, r64, k=5, prefer_l1=True)
        self.assertEqual(l1_64["topk"], l0_64)

        # dim > 64 -> tp_pure_dist_topk_batch_i2s
        q128 = [[((i + q * 3) % 3) - 1 for i in range(128)] for q in range(3)]
        r128 = [[((i * 7 + r) % 3) - 1 for i in range(128)] for r in range(24)]
        l0_128 = carrier_layer.l0_route_topk(q128, r128, k=5)
        l1_128 = carrier_layer.route_topk_trits(q128, r128, k=5, prefer_l1=True)
        self.assertEqual(l1_128["topk"], l0_128)

        # L3 goldend probe is read-only and honest
        l3 = carrier_layer.probe_l3_goldend()
        self.assertEqual(l3["c_kernel_owner"], "goldend")
        self.assertEqual(l3["pinned_slot"], 28)
        self.assertFalse(l3["cloned"])
        self.assertFalse(l3["watts_measured"])

    def test_mce_carrier_routing_and_juniorllm_memory_backend(self) -> None:
        st = mce.carrier_layer_status()
        self.assertTrue(st["ok"])
        routed = mce.carrier_route_envelope([0, 1, -1, 0, 1, -1], codec="base243", route_target="mce->juniorllm")
        self.assertTrue(routed["ok"])
        self.assertTrue(routed["roundtrip_exact"])
        self.assertEqual(routed["pinned_triad_slots"], {"JuniorLand": 26, "JuniorSea": 27, "goldend": 28})

        recs = [
            MemoryRecord("r0", "land", "2400", "gaia_i2s", "exact match"),
            MemoryRecord("r1", "sea", "24ff", "gaia_i2s", "farther"),
            MemoryRecord("r2", "ms", "4900", "ms_i2s", "wrong map"),
        ]
        backend = JuniorLLMMemoryBackend(records=recs)
        bst = backend.status()
        self.assertEqual(bst["status"], "local_read_only")
        self.assertIn(bst["carrier_tier"], ("l0_stdlib", "l1_c11_cached"))
        self.assertEqual(len(bst["carrier_receipt"]), 16)

        res = backend.query_topk("2400", k=5, i2s_map="gaia_i2s")
        self.assertFalse(res["abstain"])
        self.assertIn(res["carrier_tier"], ("l0_stdlib", "l1_c11_cached"))
        self.assertEqual(len(res["carrier_receipt"]), 16)
        self.assertEqual([h["record_id"] for h in res["hits"]], ["r0", "r1"])
        self.assertEqual(res["hits"][0]["hamming"], 0)

    def test_mcp_tool_and_live_desktop_carrier_route(self) -> None:
        tools = {t["name"]: t for t in mcp_os_mce_rail.as_mcp_tools()}
        self.assertIn("trinity_carrier_status", tools)
        self.assertTrue(tools["trinity_carrier_status"]["annotations"]["readOnlyHint"])
        mcp_res = mcp_os_mce_rail.call_mcp_tool("trinity_carrier_status")
        self.assertTrue(mcp_res["ok"])
        self.assertEqual(mcp_res["pin_registry_triad"]["modules"], 28)

        port_box = {"port": 0}
        srv = ThreadingHTTPServer(("127.0.0.1", 0), desktop_server.make_handler(port_box))
        port = srv.server_address[1]
        port_box["port"] = port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/carrier/status", timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(body["ok"])
            self.assertEqual(body["route"], "/api/carrier/status")
            self.assertEqual(body["pin_registry_triad"]["modules"], 28)
            self.assertTrue(body["parity"]["dim64_exact"])
            self.assertTrue(body["parity"]["dim128_exact"])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
