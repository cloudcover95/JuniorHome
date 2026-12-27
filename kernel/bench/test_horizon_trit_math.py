#!/usr/bin/env python3
"""Unit tests for Pack 80 horizon trit-pack scoring, filtering, inference math, and Home hooks."""
from __future__ import annotations

import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel.bench import horizon_trit_math as htm
from kernel.bench import trit_score_filter as tsf
from kernel.ui import desktop_server
from ports import compute_env, mcp_os_mce_rail, telemetry_rail


def _rand_trits(rng: random.Random, dim: int = 64, density: float = 0.6) -> list[int]:
    return [rng.choice((-1, 1)) if rng.random() < density else 0 for _ in range(dim)]


def _planes_bytes(trits: list[int]) -> tuple[bytes, bytes, int]:
    dim = len(trits)
    pos = bytearray((dim + 7) // 8)
    neg = bytearray((dim + 7) // 8)
    e = 0
    for i, t in enumerate(trits):
        bit = 1 << (7 - (i & 7))
        if t == 1:
            pos[i >> 3] |= bit
            e += 1
        elif t == -1:
            neg[i >> 3] |= bit
            e += 1
    return bytes(pos), bytes(neg), e


class TestHorizonTritMath(unittest.TestCase):
    def test_winsor_p95_i2s_exact_parity_with_trit_score_filter(self) -> None:
        samples = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, -1.0, 0.0, 0.5, -0.25],
            [float(i) - 3.5 for i in range(11)],
            [1e-12, -1e-12, 0.0, 0.0],
        ]
        for xs in samples:
            a = htm.quantize_winsor_p95_i2s(xs)
            b = tsf.score(xs)
            self.assertEqual(a["trits"], b["trits"])
            self.assertEqual(a["i2s_hex"], b["i2s_hex"])
            self.assertEqual(a["gamma"], b["gamma"])
            self.assertEqual(a["energy"], b["energy"])

    def test_route_key_planes_2bc_exact_vs_6bc_and_pure_distance(self) -> None:
        rng = random.Random(20261227)
        for _ in range(200):
            q = _rand_trits(rng, 64, rng.random())
            r = _rand_trits(rng, 64, rng.random())
            qp = htm.trits_to_planes(q)
            rp = htm.trits_to_planes(r)
            rk_6 = htm.route_key(*htm.dot_ham_fast(qp[0], qp[1], rp[0], rp[1]))
            rk_2 = htm.route_key_planes(qp[0], qp[1], rp[0], rp[1], qp[2], rp[2])
            pd = htm.pure_distance(q, r)
            self.assertEqual(rk_2, rk_6)
            self.assertEqual(rk_2, pd["key"])
            self.assertEqual(2 * pd["key"], 11 * pd["eq"] - pd["D"])
            self.assertLessEqual(rk_2, htm.key_upper_bound(qp[2], rp[2]))

    def test_disjoint_plane_and_non_trit_rejected_not_repaired(self) -> None:
        with self.assertRaises(ValueError):
            htm.route_key_planes(0b11, 0b01, 0b10, 0b00, 2, 1)
        with self.assertRaises(ValueError):
            htm.pure_distance([1, 2, 0], [1, 0, -1])
        with self.assertRaises(ValueError):
            htm.quantize_winsor_p95_i2s([1.0, float("nan"), 0.0])

    def test_filter_route_indexed_exact_vs_plain(self) -> None:
        rng = random.Random(42)
        centroids = {
            f"d{i}": _planes_bytes(_rand_trits(rng, 64, 0.75 if i < 3 else 0.12))
            for i in range(18)
        }
        files = [_planes_bytes(_rand_trits(rng, 64, 0.65)) for _ in range(60)]
        idx = htm.build_centroid_index(centroids, dim=64)
        peaks_plain: dict[str, int] = {}
        peaks_idx: dict[str, int] = {}
        keys_plain, keys_idx = [], []
        pruned_idx = 0
        for f in files:
            _, kp, _ = htm.filter_route(f, centroids, peaks_plain, dim=64)
            _, ki, st = htm.filter_route_indexed(f, idx, peaks_idx)
            keys_plain.append(kp)
            keys_idx.append(ki)
            pruned_idx += st["pruned"]
        self.assertEqual(keys_idx, keys_plain)
        self.assertEqual(peaks_idx, peaks_plain)
        self.assertGreater(pruned_idx, 0)

    def test_matrix_distance_scan_exact_all_orders_and_gate(self) -> None:
        rng = random.Random(77)
        q = _rand_trits(rng, 64, 0.6)
        rows = [(f"r{i}", _rand_trits(rng, 64, 0.5)) for i in range(80)]
        brute_best = max(rows, key=lambda nr: htm.pure_distance(q, nr[1])["key"])
        brute_key = htm.pure_distance(q, brute_best[1])["key"]
        for order in ("ltr", "rtl", "query_first"):
            name, key, st = htm.matrix_distance_scan(q, rows, order=order)
            self.assertEqual(key, brute_key)
            self.assertEqual(name, brute_best[0])
            self.assertGreater(st["pruned_rows"], 0)
        # Gate stricter than every row yields abstention (None, None)
        n_abs, k_abs, _ = htm.matrix_distance_scan(q, rows, order="query_first", gate_key=brute_key + 50)
        self.assertIsNone(n_abs)
        self.assertIsNone(k_abs)

    def test_across_asymmetry_horizon_abstention_and_meteor_weights(self) -> None:
        rng = random.Random(79)
        q = _rand_trits(rng, 64, 0.7)
        r = _rand_trits(rng, 64, 0.3)
        asym = htm.across_asymmetry(q, r)
        self.assertEqual(asym["delta_D"], 11 * (asym["eq"] - asym["er"]))

        # Event-horizon partition abstains when gate is unreachable
        rows = [("near", q), ("mid", r), ("opp", [-t for t in q])]
        hp_open = htm.horizon_partition(q, rows, gate_key=-320, band=110)
        self.assertGreaterEqual(hp_open["counts"]["inside"], 1)
        self.assertFalse(hp_open["abstained"])
        self.assertEqual(len(hp_open["close"]), 16)

        hp_strict = htm.horizon_partition(q, rows, gate_key=9999, band=110)
        self.assertEqual(hp_strict["counts"]["inside"], 0)
        self.assertTrue(hp_strict["abstained"])
        self.assertEqual(hp_strict["signal"], 0)

        # gate_from_qmark moves monotonically stricter with deeper z/volume
        g_lo, _ = htm.gate_from_qmark(0.1, 100.0, 100.0)
        g_hi, _ = htm.gate_from_qmark(3.0, 300.0, 100.0)
        self.assertGreater(g_hi, g_lo)

        # Meteor curriculum weights: photon=1.0, inside=0.25, far escaped=0.1
        m_in = htm.meteor_row(D0=100, D_h=200, mass=40)
        m_ph = htm.meteor_row(D0=250, D_h=200, mass=40)
        m_es = htm.meteor_row(D0=9000, D_h=200, mass=40)
        self.assertEqual(m_in["class"], "inside")
        self.assertEqual(m_in["weight"], 0.25)
        self.assertEqual(m_ph["class"], "photon")
        self.assertEqual(m_ph["weight"], 1.0)
        self.assertEqual(m_es["class"], "escaped")
        self.assertEqual(m_es["weight"], 0.1)

        # Receipt-chained training records
        tr = htm.training_records([("os", q)], [("rec0", "os", r), ("rec1", "os", q)])
        self.assertEqual(len(tr["records"]), 2)
        self.assertEqual(tr["records"][1]["prev"], tr["records"][0]["close"])
        self.assertEqual(tr["chain_tip"], tr["records"][1]["close"])

    def test_memsys_topk_exact_context_pack_curation_and_delta_etch(self) -> None:
        rng = random.Random(78)
        trit_rows = [_rand_trits(rng, 64, 0.55) for _ in range(50)]
        recs = [htm.trits_to_planes(t) for t in trit_rows]
        q = recs[0]
        got, stats = htm.topk_exact(q, recs, k=5, exclude=0)
        # Brute-force reference
        brute = []
        for idx, rec in enumerate(recs):
            if idx == 0:
                continue
            k_val = htm.route_key_planes(q[0], q[1], rec[0], rec[1], q[2], rec[2])
            brute.append((idx, k_val, htm.ham_pq(q, rec)))
        brute.sort(key=lambda t: (-t[1], t[0]))
        self.assertEqual(got, brute[:5])
        self.assertEqual(stats["k"], 5)

        # Greedy skip-oversize context_pack
        ranked = [(0, 100, 1), (1, 90, 2), (2, 80, 3), (3, 70, 4)]
        picked, used = htm.context_pack(ranked, [300, 900, 200, 400], budget=950)
        self.assertEqual(picked, [0, 2, 3])
        self.assertEqual(used, 900)

        # Diversity curation keeps training diversity separate from retrieval index
        domains = ["os" if i % 2 == 0 else "vault" for i in range(len(recs))]
        # Inject exact duplicate of recs[0]
        recs_dup = recs + [recs[0]]
        domains_dup = domains + ["os"]
        kept, cur_st = htm.curate_ham_diversity(recs_dup, domains_dup, r=20)
        self.assertTrue(cur_st["retrieval_index_separate"])
        self.assertGreaterEqual(cur_st["skipped_dupe_ham_le_r"], 1)
        for i, a in enumerate(kept):
            for b in kept[i + 1 :]:
                self.assertGreater(htm.ham_pq(recs_dup[a], recs_dup[b]), 20)

        # Delta-etch exact roundtrip
        base = [1, -1, 0, 1] * 16
        near = list(base)
        near[0] = -1
        near[6] = 1
        etch = htm.delta_etch(base, near)
        self.assertEqual(etch["n_delta"], 2)
        self.assertTrue(etch["pays_vs_i2s"])
        self.assertEqual(htm.etch_apply(base, etch), near)

    def test_pack80_stellation_view_and_home_additive_hooks(self) -> None:
        wave = [math.sin(i * htm.PHI) for i in range(32)]
        sv = htm.stellation_view(wave, "stell-02-great-icosa")
        self.assertTrue(sv["routing_recommended"])
        self.assertEqual(len(sv["trits"]), 32)
        sv1 = htm.stellation_view(wave, "stell-01-convex-icosa")
        self.assertFalse(sv1["routing_recommended"])

        # Direct status & existing trit_score_filter untouched closes
        st = htm.pack80_status()
        self.assertTrue(st["ok"])
        self.assertFalse(st["model_pull"])
        self.assertFalse(st["watts_measured"])
        self.assertFalse(st["svd"])
        self.assertEqual(tsf.execute("land")["close"], "8328162180324b3d")
        self.assertEqual(tsf.execute("sea")["close"], "a310437101d52562")
        self.assertEqual(tsf.horizon_score_filter()["close"], st["close"])

        # compute_env hook
        ce = compute_env.dispatch_compute(task="horizon_pack80")
        self.assertTrue(ce["ok"])
        self.assertEqual(ce["task"], "horizon_pack80")

        # telemetry_rail hook
        tr = telemetry_rail.horizon_pack80_receipt()
        self.assertTrue(tr["ok"])
        self.assertEqual(tr["route"], "/api/trit/horizon")
        self.assertEqual(tr["close"], st["close"])

        # MCP hook
        mcp_res = mcp_os_mce_rail.call_mcp_tool("trinity_horizon_pack80_status")
        self.assertTrue(mcp_res["ok"])
        self.assertEqual(mcp_res["close"], st["close"])

        # Desktop server GET /api/trit/horizon hook
        ds_res = desktop_server.build_trit_horizon_status()
        self.assertTrue(ds_res["ok"])
        self.assertEqual(ds_res["route"], "/api/trit/horizon")
        self.assertEqual(ds_res["close"], st["close"])



    def test_pack81_83_refined_filter_rule_and_guardrails(self) -> None:
        # Lossy/compressed dim32 -> symmetric stell-02-great-icosa
        p32 = htm.select_filter_policy(32, compressed=True)
        self.assertEqual(p32["transform"], "stell-02-great-icosa")
        self.assertTrue(p32["apply_stellation"])
        self.assertFalse(p32["budget_select_by_weight"])
        self.assertFalse(p32["per_row_key_fold"])

        # Native dim64 -> identity + horizon abstention + soft all-row meteor weights
        p64 = htm.select_filter_policy(64, compressed=False)
        self.assertEqual(p64["transform"], "identity")
        self.assertFalse(p64["apply_stellation"])
        self.assertTrue(p64["horizon_abstention"])
        self.assertEqual(p64["meteor_mode"], "soft_all_row_weights")
        self.assertFalse(p64["budget_select_by_weight"])
        self.assertFalse(p64["per_row_key_fold"])

        # Reject invalid inputs rather than repairing
        with self.assertRaises(ValueError):
            htm.select_filter_policy(0)
        with self.assertRaises(ValueError):
            htm.select_filter_policy(True)  # type: ignore[arg-type]

        # Honest negatives codified as guardrails
        for key in (
            "kinship16_routing_fold",
            "dim64_native_stellation_routing",
            "dim64_horizon_view_space_gate0",
            "meteor256_budget_selection",
            "per_row_scoring_key_selection",
        ):
            self.assertIn(key, htm.NEGATIVE_RESULT_GUARDRAILS)

    def test_pack82_i2s_hamming_batch_parity_and_callers(self) -> None:
        from kernel.bench import i2s_protocol_opt
        from kernel.engines import fetch_adapter
        from ports.brain import memsys_palace

        # Mismatched lengths exact parity
        q = "0123456789abcdef"
        cands = ["", "00", "0123", "0123456789abcdef", "fedcba9876543210ff"]
        ref = [fetch_adapter.i2s_hamming(q, c) for c in cands]
        opt = i2s_protocol_opt.i2s_hamming_batch(q, cands)
        self.assertEqual(opt, ref)

        # Callers selftests pass with batch acceleration
        self.assertEqual(fetch_adapter.selftest()["selftest"], "PASS")
        self.assertEqual(memsys_palace.selftest()["selftest"], "PASS")

    def test_pack84_status_and_home_additive_hooks(self) -> None:
        st84 = htm.pack84_status()
        self.assertTrue(st84["ok"])
        self.assertEqual(st84["pack84_manifest"]["close"], "3ec0929443d5f03b")
        self.assertEqual(st84["pack84_manifest"]["trit_layout"]["format"], "base243")
        self.assertEqual(st84["pack84_manifest"]["trit_layout"]["bpw"], 1.6)
        self.assertTrue(st84["pack82_i2s_hamming_batch"]["ok"])
        self.assertTrue(st84["pack84_identity_v2"]["ok"])
        self.assertIsNone(st84["pack84_identity_v2"]["slot"])
        self.assertEqual(st84["pack84_identity_v2"]["registry_modules"], 28)
        self.assertEqual(st84["pack84_identity_v2"]["drift_mask_bytes"], 3)

        # Additive hooks all agree on pack84 close
        self.assertEqual(tsf.pack84_refined_filter_status()["close"], st84["close"])
        ce = compute_env.dispatch_compute(task="horizon_pack84")
        self.assertTrue(ce["ok"])
        self.assertEqual(ce["task"], "horizon_pack84")
        tr = telemetry_rail.horizon_pack84_receipt()
        self.assertTrue(tr["ok"])
        self.assertEqual(tr["route"], "/api/trit/pack84")
        self.assertEqual(tr["close"], st84["close"])
        mcp_res = mcp_os_mce_rail.call_mcp_tool("trinity_pack84_status")
        self.assertTrue(mcp_res["ok"])
        self.assertEqual(mcp_res["close"], st84["close"])
        ds_res = desktop_server.build_trit_pack84_status()
        self.assertTrue(ds_res["ok"])
        self.assertEqual(ds_res["route"], "/api/trit/pack84")
        self.assertEqual(ds_res["close"], st84["close"])
        id_res = desktop_server.build_mce_land_sea_identity()
        self.assertTrue(id_res["ok"])
        self.assertTrue(id_res["identity_v2"]["ok"])
        self.assertEqual(id_res["identity_v2"]["legacy_identity_seal"], id_res["identity_seal"])

if __name__ == "__main__":
    unittest.main()
