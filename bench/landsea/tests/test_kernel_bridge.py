#!/usr/bin/env python3
"""C kernel bridge parity vs Python reference; skips cleanly to
Python-fallback assertions when no compiler/.so (Linux image)."""
import array, pathlib, random, sys
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import kernel_bridge as kb
from kernel_bench import script, py_rollout, max_dev

def test_rollout_parity_land_sea():
    for kind, seed, cur, y0, vy0 in (
            ("land", 7, (0.0, 0.0), 0.0, 0.0),
            ("sea", 7, (0.3, -0.1), 0.8, 2.5)):
        th, st = script(600, seed)
        c = kb.rollout(kind, th, st, current=cur, y0=y0, vy0=vy0)
        p = py_rollout(kind, th, st, cur, y0, vy0)
        assert c["engine"] in ("c11", "python")
        assert max_dev(c, p) == 0.0, (kind, c, p)
        assert c["step_count"] == 600

def test_trit_filter_exact_both_apis():
    rng = random.Random(7)
    q = [rng.choice((-1, 0, 1)) for _ in range(64)]
    recs = [[rng.choice((-1, 0, 1)) for _ in range(64)]
            for _ in range(384)]
    expect = [11 * sum(a * b for a, b in zip(q, r))
              - 9 * sum(a != b for a, b in zip(q, r)) for r in recs]
    keys, _ = kb.trit_filter(q, recs)
    assert keys == expect
    flat, _ = kb.trit_filter_flat(
        array.array("b", q).tobytes(),
        array.array("b", [t for r in recs for t in r]).tobytes(),
        384, 64)
    assert flat == expect

def test_bad_trit_rejected():
    accepted = False
    try:
        kb.rollout("land", [2], [0])
        accepted = True
    except AssertionError:
        pass
    assert not accepted


def test_trace_and_batch_parity():
    specs = []
    for kind, seed, cur, y0, vy0 in (
            ("land", 7, (0.0, 0.0), 0.0, 0.0),
            ("sea", 13, (0.3, -0.1), 0.4, -0.5)):
        th, st = script(240, seed)
        trace, eng = kb.rollout_trace(kind, th, st, current=cur,
                                      y0=y0, vy0=vy0)
        assert eng in ("c11", "python") and len(trace) == 241
        assert trace[0]["step_count"] == 0 and trace[-1]["step_count"] == 240
        ref = py_rollout(kind, th, st, cur, y0, vy0)
        assert max_dev(trace[-1], ref) == 0.0
        specs.append({"kind": kind, "throttle": th, "steer": st,
                      "current": cur, "y0": y0, "vy0": vy0})
    finals, eng = kb.rollout_batch(specs)
    assert eng in ("c11", "python") and len(finals) == 2
    for sp, f in zip(specs, finals):
        ref = py_rollout(sp["kind"], sp["throttle"], sp["steer"],
                         sp["current"], sp["y0"], sp["vy0"])
        assert max_dev(f, ref) == 0.0

def test_identity_handshake():
    ident = kb.identity()
    assert ident["name"] == "JuniorLandSea" and ident["slot"] == "no-slot" and ident["registry_slot"] is False
    assert ident["runtime"] == "media"
    assert ident["pin_status"] == "pin:probe-only"
    assert ident["vehicle"] == "JuniorLand Touring"
    assert ident["registry_ok"] is True, ident["checks"]
    assert len(ident["identity_seal"]) == 16
    if ident["engine"] == "c11":
        assert ident["kernel_identity"] == kb.IDENTITY_EXPECTED
        assert ident["kernel_verified"] is True
    else:  # compiler-free image: labelled, not faked
        assert ident["kernel_verified"] is False

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
