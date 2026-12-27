#!/usr/bin/env python3
"""Land/Sea compiled-kernel prototype benchmarks vs Python reference.

Parity first (exact-ish double, same op order): mixed trit scripts
land+sea incl. reverse/friction/current/buoyancy disturbance vs
sim.py step-for-step final state; trit filter keys vs Python exact.
Then timing: batch rollout ticks/s and trit-filter records/s,
Python vs C11, same inputs, labelled x86 host, watts unmeasured.
Python remains reference/fallback for Linux image + smaller-model
workflows; C is optional accelerator. Arena core untouched."""
import hashlib, json, pathlib, random, sys, time
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "goldend"))
from sim import JuniorLandTouring, SeaCraft, DT
import kernel_bridge as kb
from goldend.core import gaia_receipt, pack_i2s_hex

OUT = ROOT / "bench" / "results" / "landsea_kernel.json"

def script(n, seed):
    rng = random.Random(seed)
    return ([rng.choice((-1, 0, 1, 1)) for _ in range(n)],
            [rng.choice((-1, 0, 1)) for _ in range(n)])

def py_rollout(kind, th, st, current=(0.0, 0.0), y0=0.0, vy0=0.0):
    c = JuniorLandTouring() if kind == "land" else \
        SeaCraft(current=tuple(current))
    if kind == "sea":
        c.pose.y, c.vy = y0, vy0
    for t, s in zip(th, st):
        c.step(t, s, DT)
    return {"x": c.pose.x, "y": c.pose.y, "z": c.pose.z,
            "yaw": c.pose.yaw, "speed": c.speed,
            "vy": getattr(c, "vy", 0.0), "step_count": c.step_count}

def max_dev(a, b):
    return max(abs(a[k] - b[k]) for k in
               ("x", "y", "z", "yaw", "speed", "vy"))

def main():
    ok, label = kb.build(force=True)
    parity = {}
    cases = [("land", 600, 7, (0.0, 0.0), 0.0, 0.0),
             ("land", 600, 11, (0.0, 0.0), 0.0, 0.0),
             ("sea", 600, 7, (0.3, -0.1), 0.8, 2.5),
             ("sea", 600, 13, (-0.2, 0.4), -0.5, 0.0)]
    for kind, n, seed, cur, y0, vy0 in cases:
        th, st = script(n, seed)
        c = kb.rollout(kind, th, st, current=cur, y0=y0, vy0=vy0)
        p = py_rollout(kind, th, st, cur, y0, vy0)
        parity[f"{kind}{seed}"] = {
            "engine": c["engine"], "max_dev": max_dev(c, p),
            "step_count": c["step_count"]}
    # trit filter parity: strat-scale 384 records x dim64 + dim96
    rng = random.Random(7)
    q = [rng.choice((-1, 0, 1)) for _ in range(64)]
    recs = [[rng.choice((-1, 0, 1)) for _ in range(64)]
            for _ in range(384)]
    keys_c, eng = kb.trit_filter(q, recs)
    keys_p = [11 * sum(a * b for a, b in zip(q, r))
              - 9 * sum(a != b for a, b in zip(q, r)) for r in recs]
    filter_parity = {"engine": eng, "exact": keys_c == keys_p,
                     "records": 384, "dim": 64}
    # timing, same inputs both engines; best of 3, labelled
    th, st = script(600, 7)
    def timeit(fn, reps):
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            best = min(best, time.perf_counter() - t0)
        return best
    bench = {}
    for kind, cur in (("land", (0.0, 0.0)), ("sea", (0.3, -0.1))):
        reps = 200
        tp = timeit(lambda: py_rollout(kind, th, st, cur), reps)
        tc = timeit(lambda: kb.rollout(kind, th, st, current=cur),
                    reps)
        bench[f"{kind}_rollout_600tick"] = {
            "python_ticks_s": round(600 * reps / tp),
            "c_ticks_s": round(600 * reps / tc),
            "speedup": round(tp / tc, 2)}
    reps = 200
    tp = timeit(lambda: [11 * sum(a * b for a, b in zip(q, r))
                         - 9 * sum(a != b for a, b in zip(q, r))
                         for r in recs], reps)
    tc = timeit(lambda: kb.trit_filter(q, recs), reps)
    bench["trit_filter_384x64"] = {
        "python_records_s": round(384 * reps / tp),
        "c_records_s": round(384 * reps / tc),
        "speedup": round(tp / tc, 2),
        "note": "list-of-lists API conversion-bound"}
    import array as _a
    qb = _a.array("b", q).tobytes()
    fb = _a.array("b", [t for r in recs for t in r]).tobytes()
    keys_f, eng_f = kb.trit_filter_flat(qb, fb, 384, 64)
    filter_parity["flat_exact"] = keys_f == keys_p
    filter_parity["flat_engine"] = eng_f
    tf = timeit(lambda: kb.trit_filter_flat(qb, fb, 384, 64), reps)
    bench["trit_filter_flat_384x64"] = {
        "c_records_s": round(384 * reps / tf),
        "speedup_vs_python_list": round(tp / tf, 2)}
    so_bytes = kb.SO.stat().st_size if kb.SO.exists() else None
    src_bytes = kb.SRC.stat().st_size
    chain = ROOT / "exports" / ".pack_chain.json"
    prev = json.loads(chain.read_text()).get("close", "0" * 16) \
        if chain.exists() else "0" * 16
    note = (f"landsea c11 kernel parity max_dev="
            f"{max(v['max_dev'] for v in parity.values()):.3g} "
            f"land_speedup={bench['land_rollout_600tick']['speedup']} "
            f"sea_speedup={bench['sea_rollout_600tick']['speedup']} "
            f"filter_speedup={bench['trit_filter_384x64']['speedup']}")
    seal = gaia_receipt(note, prev, pack_i2s_hex([1, 0, -1, 1]))
    out = {"protocol": "goldend-osai-omega/1", "rate": 0.05,
           "bind": "127.0.0.1",
           "flags": {"mint": False, "socket": False, "fetch": False,
                     "model_pull": False, "ue5_launch": False,
                     "ml_kem": False},
           "build": {"ok": ok, "label": label, "cc": "cc -O2 -std=c11",
                     "src_bytes": src_bytes, "so_bytes": so_bytes,
                     "so_sha256": hashlib.sha256(
                         kb.SO.read_bytes()).hexdigest()
                     if kb.SO.exists() else None},
           "parity": parity, "filter_parity": filter_parity,
           "bench": bench, "host": "x86_64 VM, watts_measured=false",
           "role": "optional accelerator; Python sim.py reference/"
                   "fallback; arena FrameForge core untouched",
           "seal": seal}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
