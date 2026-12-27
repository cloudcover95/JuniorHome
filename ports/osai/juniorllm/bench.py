"""JuniorLLM multi-inference test bench: per-stellation trit-pack scoring
filter identities x {web3node, stock, landsea} inference matrix.

Goldends local-first directive agent/swarm protocol.
goldend-osai-omega/1 rate 0.05 flags false loopback, no model_pull.
Icosahedron stellations (brain/stellation_gravity) are the filter
identities replacing a single main pack: each routes the golden wave
(stride/sign/cut/chiral/depth), packs Winsor-P95->junior_absmean->I2_S
(gaia internal), scored ham_pq vs base + trit-scorer domain identity.
TOP3 triad (stell-06/08/09) folds consensus; all-10 vote reported too.
"""
from __future__ import annotations
import hashlib, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BENCH = ROOT.parents[1] / "bench"  # ~/workspace/juniorcloud/bench
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from brain.gaia_bus import N_DIM, ham_pq, junior_absmean  # noqa: E402
from brain.stellation_gravity import (  # noqa: E402
    PHI, STELLATIONS, TOP3_TRIAD, linear_golden_wave, make_arc_key,
    route_stellation)
from ports.osai.juniorllm.engine import (  # noqa: E402
    FLAGS, PROTOCOL, RATE, canonical_close, stock_adapter, web3node_adapter)

try:
    from trit_delta_scorer import DOMAIN_SEEDS, dot_ham, embed
except Exception:  # scorer optional; identity still sealed without it
    DOMAIN_SEEDS, dot_ham, embed = {}, None, None

SIGNALS = ("web3node", "stock", "landsea")


def signal_wave(name):
    """Deterministic N_DIM wave per inference source. No live data."""
    if name == "web3node":
        return [math.sin(i * PHI) for i in range(N_DIM)]
    if name == "stock":
        rets = [0.02, -0.01, 0.03, 0.005, -0.02, 0.04, 0.01, -0.005]
        return [rets[i % len(rets)] * 25.0 * math.cos(i * 0.7)
                for i in range(N_DIM)]
    if name == "landsea":
        # versus baselines land484/513.16 sea561/427.94 -> phase wave
        return [math.sin(i * PHI + 484 / 561) - 0.5 * math.cos(i * 513.16 / 427.94)
                for i in range(N_DIM)]
    raise ValueError(name)


def scorer_identity(slug, spec):
    """Trit-pack scoring filter identity: domain scores for this stellation."""
    if embed is None:
        return {"scorer": "absent"}
    text = (f"{slug} {spec['family']} stellation icosahedron trit pack "
            f"stride{spec['stride']} chiral{spec['chiral']} depth{spec['depth']}")
    fp, fn, energy, hx = embed(text)
    scores = {}
    for dom, seed in DOMAIN_SEEDS.items():
        cp, cn, _, _ = embed(seed)
        d, h = dot_ham(fp, fn, cp, cn)
        scores[dom] = round(0.55 * ((d / 64 + 1) * 0.5) + 0.45 * (1 - h / 128), 4)
    best = max(scores, key=scores.get)
    return {"i2s_hex": hx, "energy": energy, "domain_scores": scores,
            "route_domain": best, "route_score": scores[best]}


def stellation_row(slug, spec, base_wave, base_pack, prev="genesis"):
    comb, lw, rw = route_stellation(base_wave, spec)
    pack = junior_absmean(comb)
    pl, pr = junior_absmean(lw), junior_absmean(rw)
    return {
        "slug": slug, "family": spec["family"], "stride": spec["stride"],
        "sign": spec["sign"], "cut": spec["cut"], "chiral": spec["chiral"],
        "depth": spec["depth"], "top3": slug in TOP3_TRIAD,
        "i2s_hex": pack["i2s_hex"], "scale": round(float(pack["scale"]), 6),
        "energy": pack["energy"], "pos": pack.get("pos"), "neg": pack.get("neg"),
        "ham_pq_vs_base": ham_pq(pack, base_pack),
        "chiral_ham": ham_pq(pl, pr),
        "arc_key": make_arc_key(slug, "linear", 3, pack["i2s_hex"], prev)["arc_key_blake2b"],
        "scorer": scorer_identity(slug, spec),
        "_trits": pack["trits"],
    }


def consensus(rows, slugs):
    sums = [0] * N_DIM
    for r in rows:
        if r["slug"] in slugs:
            for i, t in enumerate(r["_trits"]):
                sums[i] += t
    trits = [1 if s > 0 else -1 if s < 0 else 0 for s in sums]
    pack = junior_absmean([float(t) for t in trits])
    agree = [sum(1 for a, b in zip(r["_trits"], trits) if a == b) / N_DIM
             for r in rows if r["slug"] in slugs]
    return {"members": list(slugs), "i2s_hex": pack["i2s_hex"],
            "energy": pack["energy"], "trits": trits,
            "mean_agreement": round(sum(agree) / len(agree), 4)}


def run_matrix(prev="genesis"):
    matrix, identities = {}, {}
    for name in SIGNALS:
        wave = signal_wave(name)
        base_wave = linear_golden_wave(wave)
        base_pack = junior_absmean(base_wave)
        rows = [stellation_row(s, sp, base_wave, base_pack, prev)
                for s, sp in STELLATIONS.items()]
        top3 = consensus(rows, TOP3_TRIAD)
        all10 = consensus(rows, tuple(STELLATIONS))
        hams = [r["ham_pq_vs_base"] for r in rows]
        matrix[name] = {
            "base_i2s_hex": base_pack["i2s_hex"], "base_energy": base_pack["energy"],
            "ham_vs_base": {r["slug"]: r["ham_pq_vs_base"] for r in rows},
            "ham_mean": round(sum(hams) / len(hams), 2),
            "ham_min": min(hams), "ham_max": max(hams),
            "closest": rows[hams.index(min(hams))]["slug"],
            "farthest": rows[hams.index(max(hams))]["slug"],
            "top3_consensus": {k: v for k, v in top3.items() if k != "trits"},
            "all10_consensus": {k: v for k, v in all10.items() if k != "trits"},
            "top3_vs_all10_ham": sum(1 for a, b in zip(top3["trits"], all10["trits"]) if a != b),
            "adapter": web3node_adapter(top3["trits"][:8]),
        }
        if name == "web3node":
            identities = {r["slug"]: {k: v for k, v in r.items() if k != "_trits"}
                          for r in rows}
    strat = {"stratified": "cap64/plane", "dedupe_ham_le": 20, "top3_triad": list(TOP3_TRIAD)}
    try:
        from strat_index import build_index
        recs = [json.loads(l) for l in open(BENCH / "corpus/corpus.jsonl")]
        inv = {x["name"]: x for x in json.load(open(BENCH / "inventory.json"))}
        idx = build_index(recs, inv)
        strat.update({k: idx[k] for k in ("total_records", "total_selected", "close")})
        strat["planes"] = {pl: {k: v[k] for k in ("records", "deduped_n", "cap_used",
                           "min_pair_ham_selected", "pin_live_share_selected")}
                           for pl, v in idx["planes"].items()}
        strat["top3_folds"] = {pl: v["top3_fold"]["i2s_hex"] for pl, v in idx["planes"].items()}
    except Exception as e:
        strat["error"] = str(e)
    stock = stock_adapter([0.02, -0.01, 0.03, 0.005, -0.02, 0.04, 0.01, -0.005])
    note = "juniorllm stellation matrix 10x3 top3 consensus"
    pack_hex = matrix["web3node"]["top3_consensus"]["i2s_hex"]
    return {"protocol": PROTOCOL, "rate": RATE, "bind": "127.0.0.1",
            "flags": dict(FLAGS), "stellations": len(STELLATIONS),
            "top3_triad": list(TOP3_TRIAD), "identities": identities,
            "matrix": matrix, "strat_index": strat,
            "stock_gate": {k: stock[k] for k in
                           ("score", "side", "notional_c", "cap_c", "paper_only", "broker")},
            "close": canonical_close(prev if len(prev) >= 7 else "0" * 16, pack_hex, note)}


if __name__ == "__main__":
    print(json.dumps(run_matrix(), indent=1))
