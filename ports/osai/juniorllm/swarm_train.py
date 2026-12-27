"""Swarm-logic scaling of JuniorLLM 4B side-training.

6 plane shards (one corpus domain each) -> parallel STE workers
(multiprocess spawn, 1 BLAS thread each) -> trit consensus averaging
via TOP3 stellation fold (stell-06 + stell-08 - 0.5*stell-09)/1.5,
mirroring brain/stellation_gravity vault_vec -> Goldend receipt per
shard + composite -> drift-ham stop guard.

Goldends local-first directive agent/swarm protocol.
goldend-osai-omega/1 rate 0.05 flags false loopback, no model_pull.
Same model config as single-worker smoke (803,968 params); swarm total
tokens matched to single baseline by steps_per_shard = total_steps/6.
"""
from __future__ import annotations
import hashlib, json, math, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ports.osai.juniorllm.engine import (  # noqa: E402
    FLAGS, PROTOCOL, RATE, canonical_close, drift_ham, receipt, verify_chain)

# plane -> corpus domain shard (each of 6 scorer domains exactly once)
PLANE_SHARDS = {
    "os": "kernel_engines",
    "vault": "web3node",
    "notes": "brain_4b",
    "media": "http_ui",
    "cad": "landsea_sim",
    "stock": "ports_workflows",
}
TOP3 = ("stell-06-comp-5-octa", "stell-08-comp-10-tetra",
        "stell-09-excavated-dodec")
DRIFT_FRAC_STOP = 0.50  # mean trit disagreement vs consensus; stop recursion


def shard_corpus(jsonl_path, cap_chars=60_000):
    """Split corpus.jsonl text into 6 domain shards of byte tokens."""
    domains = set(PLANE_SHARDS.values())
    text = {d: [] for d in domains}
    size = {d: 0 for d in domains}
    for line in Path(jsonl_path).open():
        r = json.loads(line)
        d = r.get("domain")
        if d in domains and size[d] < cap_chars:
            t = r.get("text") or r.get("snippet") or ""
            text[d].append(t)
            size[d] += len(t)
    shards = {}
    for plane, dom in PLANE_SHARDS.items():
        joined = "\n".join(text[dom])[:cap_chars]
        shards[plane] = {"domain": dom, "chars": len(joined),
                         "tokens": [b % 512 for b in joined.encode()]}
    return shards


def _worker(job):
    """One STE shard worker. Spawn-safe top-level; 1 thread to avoid
    BLAS oversubscription across 6 workers on 4 CPUs."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    import numpy as np
    from ports.fwd.ref import ModelConfig
    from ports.train.trainer import load_checkpoint, train_loop
    plane, domain, tokens, out_dir, steps, seed, init_ckpt = job
    toks = np.array(tokens, dtype=np.int64)
    if len(toks) < 4096:
        toks = np.tile(toks, 4096 // max(1, len(toks)) + 1)
    split = int(len(toks) * 0.9)
    cfg = ModelConfig(vocab_size=512, dim=128, n_layers=4, n_heads=4,
                      n_kv_heads=2, ffn_dim=352)
    s = train_loop(cfg, toks[:split], toks[split:], out_dir,
                   max_steps=steps, max_seconds=300, batch_size=4,
                   seq_len=128, eval_every=steps, ckpt_every=steps, seed=seed,
                   weights=load_checkpoint(init_ckpt)[1] if init_ckpt else None)
    ckpt = Path(out_dir) / "latest.npz"
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    return {"plane": plane, "domain": domain, "seed": seed,
            "param_count": s["param_count"], "steps": s["steps_completed"],
            "tokens_seen": s["tokens_seen"], "elapsed_s": s["elapsed_s"],
            "tok_per_s": s["train_tok_per_s"], "best_val_ppl": s["best_val_ppl"],
            "history": s["history"], "ckpt_sha256": sha,
            "ckpt_bytes": ckpt.stat().st_size, "out_dir": str(out_dir)}


def _fold(a, b, c):
    """TOP3 stellation fold, recursive over weights dict/list/arrays.
    (06 + 08 - 0.5*09)/1.5 per stellation_gravity vault_vec."""
    import numpy as np
    if isinstance(a, dict):
        return {k: _fold(a[k], b[k], c[k]) for k in a}
    if isinstance(a, list):
        return [_fold(x, y, z) for x, y, z in zip(a, b, c)]
    return ((a + b - 0.5 * c) / 1.5).astype(np.float32)


def _trits(arr):
    import numpy as np
    thr = 0.5 * float(np.mean(np.abs(arr))) or 1e-9
    return np.where(arr > thr, 1, np.where(arr < -thr, -1, 0)).astype(np.int8)


def _flat(weights):
    if isinstance(weights, dict):
        for k in sorted(weights):
            yield from _flat(weights[k])
    elif isinstance(weights, list):
        for x in weights:
            yield from _flat(x)
    else:
        yield weights


def trit_consensus(top3_weights):
    """Majority trit vote across TOP3; agreement + sampled gaia pack."""
    import numpy as np
    agree_num = agree_den = 0
    sample = []
    for arrs in zip(*[_flat(w) for w in top3_weights]):
        votes = sum(_trits(a).astype(np.int16) for a in arrs)
        cons = np.where(votes > 0, 1, np.where(votes < 0, -1, 0))
        for a in arrs:
            agree_num += int(np.sum(_trits(a) == cons))
            agree_den += cons.size
        if len(sample) < 256:
            sample.extend(cons.ravel()[::max(1, cons.size // 64)].tolist())
    sample = (sample + [0] * 256)[:256]
    # gaia I2_S LSB-first: 0->00 +1->01 -1->10
    code = {0: 0, 1: 1, -1: 2}
    hexs = bytes(sum(code[int(t)] << (2 * j) for j, t in enumerate(sample[i:i + 4]))
                 for i in range(0, 256, 4)).hex()
    return {"mean_agreement": round(agree_num / max(1, agree_den), 4),
            "sample_i2s_hex": hexs, "sample_trits": [int(t) for t in sample]}


def shard_sample_hex(weights):
    import numpy as np
    sample = []
    for a in _flat(weights):
        if len(sample) >= 256:
            break
        t = _trits(a).ravel()
        sample.extend(t[::max(1, t.size // 64)].tolist())
    sample = (sample + [0] * 256)[:256]
    code = {0: 0, 1: 1, -1: 2}
    return bytes(sum(code[int(t)] << (2 * j) for j, t in enumerate(sample[i:i + 4]))
                 for i in range(0, 256, 4)).hex()


def run_swarm(jsonl, out_root, steps_per_shard=6, workers=6, rounds=1):
    import multiprocessing as mp
    import numpy as np
    from ports.train.trainer import eval_loss, load_checkpoint, save_checkpoint
    out_root = Path(out_root)
    shards = shard_corpus(jsonl)
    chain = []
    round_history = []
    init_ckpt = None
    total_tokens_all = 0
    t_all = time.perf_counter()
    for rnd in range(rounds):
        jobs = [(plane, shards[plane]["domain"], shards[plane]["tokens"],
                 str(out_root / plane), steps_per_shard, 42, init_ckpt)  # shared init
                for i, plane in enumerate(PLANE_SHARDS)]
        t0 = time.perf_counter()
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            results = pool.map(_worker, jobs)
        wall = time.perf_counter() - t0
        results.sort(key=lambda r: list(PLANE_SHARDS).index(r["plane"]))

        # TOP3: best-3 shards by val ppl take stellation identities in rank order
        ranked = sorted(results, key=lambda r: r["best_val_ppl"])
        top3 = ranked[:3]
        weights = [load_checkpoint(Path(r["out_dir"]) / "latest.npz")[1] for r in top3]
        cfg = load_checkpoint(Path(top3[0]["out_dir"]) / "latest.npz")[0]
        consensus_w = _fold(*weights)
        save_checkpoint(out_root / "consensus.npz", cfg, consensus_w,
                        {"fold": "top3_stellation", "members": [r["plane"] for r in top3]})
        trit = trit_consensus(weights)

        # pooled val: tail of every shard, consensus ppl vs shard ppls
        pooled = []
        for plane in PLANE_SHARDS:
            toks = shards[plane]["tokens"]
            pooled.extend(toks[int(len(toks) * 0.9):][:4000])
        pooled = np.array(pooled, dtype=np.int64)
        cons_loss = eval_loss(cfg, consensus_w, pooled, batch_size=4, seq_len=128,
                              n_batches=4, quantize=True)
        cons_ppl = round(math.exp(min(cons_loss, 50.0)), 2)

        # drift: shard trit sample vs consensus sample
        drifts = {}
        for r in results:
            w = load_checkpoint(Path(r["out_dir"]) / "latest.npz")[1]
            drifts[r["plane"]] = drift_ham(shard_sample_hex(w), trit["sample_i2s_hex"]) / (64 * 8)
        mean_drift = round(sum(drifts.values()) / len(drifts), 4)
        drift_stop = mean_drift > DRIFT_FRAC_STOP

        pass  # chain accumulates across rounds
        for r in results:
            prev = chain[-1]["close"] if chain else "0" * 16
            chain.append(receipt(
                f"swarm r{rnd} shard {r['plane']} {r['domain']} ppl={r['best_val_ppl']} "
                f"tok_s={r['tok_per_s']}", prev, r["ckpt_sha256"][:32], depth=1))
        composite = receipt(
            f"swarm r{rnd} composite top3={[r['plane'] for r in top3]} cons_ppl={cons_ppl} "
            f"agree={trit['mean_agreement']} drift={mean_drift}",
            chain[-1]["close"], trit["sample_i2s_hex"][:32], depth=1)
        chain.append(composite)
        total_tokens_all += sum(r['tokens_seen'] for r in results)
        round_history.append({'round': rnd, 'consensus_ppl': cons_ppl,
                              'top3': [r['plane'] for r in top3], 'drift': mean_drift})
        init_ckpt = str(out_root / 'consensus.npz')
        if drift_stop: break
    wall = time.perf_counter() - t_all

    total_tokens = sum(r["tokens_seen"] for r in results)
    return {"protocol": PROTOCOL, "rate": RATE, "bind": "127.0.0.1",
            "flags": dict(FLAGS), "planes": list(PLANE_SHARDS),
            "shards": [{k: r[k] for k in ("plane", "domain", "steps", "tokens_seen",
                        "elapsed_s", "tok_per_s", "best_val_ppl", "ckpt_sha256")}
                       for r in results],
            "wall_s": round(wall, 2), "total_tokens": total_tokens_all, "rounds": round_history,
            "aggregate_tok_per_s": round(total_tokens_all / wall, 2),
            "sum_worker_tok_per_s": round(sum(r["tok_per_s"] for r in results), 2),
            "top3": [{"stellation": TOP3[i], "plane": top3[i]["plane"],
                      "domain": top3[i]["domain"],
                      "best_val_ppl": top3[i]["best_val_ppl"]} for i in range(3)],
            "consensus": {"val_ppl_pooled": cons_ppl,
                          "mean_agreement": trit["mean_agreement"],
                          "sample_i2s_hex": trit["sample_i2s_hex"]},
            "drift": {"per_plane_frac": {k: round(v, 4) for k, v in drifts.items()},
                      "mean_frac": mean_drift, "stop": drift_stop,
                      "continue_recursion": not drift_stop},
            "receipts": chain, "chain_valid": verify_chain(chain),
            "composite_close": composite["close"],
            "baseline_single": {"tok_per_s": 321, "val_ppl": 22.01, "steps": 36,
                                "tokens": 18432}}


if __name__ == "__main__":
    base = Path(os.environ.get("JUNIORCLOUD_ROOT", str(Path(__file__).resolve().parents[4])))
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    r = run_swarm(base / "bench/corpus/corpus.jsonl",
                  base / "bench/juniorllm_swarm", steps_per_shard=steps, rounds=rounds)
    print(json.dumps(r, indent=1))
