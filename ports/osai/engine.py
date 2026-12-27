"""engine: JuniorLLM / JuniorOSai ternary kernels on this CPU, with a self-check.

Protocol: goldend-osai-omega/1

Wraps, does not copy, the repo kernels:
  JuniorLLM junior_bitnet/i2s.py        I2_S pack / unpack (2 bits per trit)
  JuniorLLM junior_bitnet/i2s_c.py      the same pack compiled from rails/linux/i2s_pack.c
  JuniorLLM junior_bitnet/bitlinear.py  BitLinear dot with absmean / absmax quantisation
  JuniorLLM junior_osai/kernels/bitplane.py  pack2 and bitplane_matvec
  JuniorLLM junior_osai/kernels/front.py, stack.py  ternary front end and size-based layer pick
  JuniorLLM rails/linux/bitplane.c     C bit-plane matvec, built into the app data folder

All weights here are small SYNTHETIC arrays made from a fixed seed. These kernels are
single matrix-vector building blocks. Nothing here runs a language model, and it is not
evidence that a 4B model can run on them.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config

PROTOCOL = config.PROTOCOL
LABEL = "synthetic weights (fixed seed), not a model"


def _llm() -> Path:
    return config.repo_or_missing("JuniorLLM")


def build_dir() -> Path:
    return config.data() / "osai" / "lib"


def build_c(force: bool = False) -> dict:
    """Compile JuniorLLM rails/linux/bitplane.c and i2s_pack.c into <data>/osai/lib."""
    src = _llm() / "rails" / "linux"
    out = build_dir()
    cc = shutil.which("cc") or shutil.which("gcc")
    res = {"compiler": cc, "dir": str(out), "built": {}, "errors": {}}
    if not cc:
        res["errors"]["compiler"] = "no C compiler (cc/gcc) found"
        return res
    if not (src / "bitplane.c").is_file():
        res["errors"]["source"] = "JuniorLLM rails/linux C sources not found (sibling repo JuniorLLM missing)"
        return res
    out.mkdir(parents=True, exist_ok=True)
    for name in ("bitplane", "i2s_pack"):
        so = out / f"lib{name}.so"
        c = src / f"{name}.c"
        if so.is_file() and not force and so.stat().st_mtime >= c.stat().st_mtime:
            res["built"][name] = str(so)
            continue
        p = subprocess.run([cc, "-O2", "-fPIC", "-shared", str(c), "-o", str(so)], capture_output=True, text=True, timeout=60)
        if p.returncode == 0 and so.is_file():
            res["built"][name] = str(so)
        else:
            res["errors"][name] = p.stderr.strip()[-300:]
    return res


WORKER = r"""
import json, sys, time, ctypes, statistics
from pathlib import Path
import numpy as np
req = json.loads(sys.stdin.read())
lib = Path(req["lib"])
out = {"kernels": {}, "checks": {}, "timing": [], "errors": {}}

def timed(fn, repeats):
    ts = []
    for _ in range(repeats):
        a = time.perf_counter(); fn(); ts.append(time.perf_counter() - a)
    return statistics.median(ts)

try:
    from junior_bitnet import i2s
    from junior_bitnet.bitlinear import bitlinear
    from junior_bitnet.math import absmean
    from junior_osai.kernels import bitplane, front, stack
    out["kernels"]["python"] = ["junior_bitnet/i2s.py", "junior_bitnet/bitlinear.py",
                                "junior_osai/kernels/bitplane.py", "junior_osai/kernels/front.py",
                                "junior_osai/kernels/stack.py"]
except Exception as e:
    print(json.dumps({"errors": {"import": type(e).__name__ + ": " + str(e)}}))
    sys.exit(0)

rng = np.random.default_rng(req.get("seed", 7))

# ---- pack / unpack round trip (I2_S) ----
trits = rng.choice([-1, 0, 1], size=1003).astype(int).tolist()
blob = i2s.pack(trits)
back = i2s.unpack(blob, len(trits))
out["checks"]["i2s_roundtrip"] = {"ok": back == trits, "trits": len(trits), "packed_bytes": len(blob)}
codes = (np.frombuffer(blob, dtype=np.uint8)[:, None] >> np.array([6, 4, 2, 0])) & 3
ref = [{0: 0, 1: 1, 2: -1}.get(int(c), 0) for c in codes.reshape(-1)[:len(trits)]]
out["checks"]["i2s_unpack_vs_reference"] = {"ok": ref == back}

# pack2 (bitplane) round trip, reference decode in plain Python
T1 = rng.choice([-1, 0, 1], size=(37, 41)).astype(np.int8)
pk = bitplane.pack2(T1)
flat = []
for b in pk.tolist():
    for sh in (0, 2, 4, 6):
        flat.append(((b >> sh) & 3) - 1)
out["checks"]["pack2_roundtrip"] = {"ok": flat[:T1.size] == T1.reshape(-1).tolist(), "packed_bytes": int(pk.nbytes)}

# ---- C i2s pack ----
c_i2s = lib / "libi2s_pack.so"
if c_i2s.is_file():
    try:
        l = ctypes.CDLL(str(c_i2s))
        l.i2s_pack.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte)]
        l.i2s_pack.restype = ctypes.c_int
        arr = (ctypes.c_int * len(trits))(*trits)
        buf = (ctypes.c_ubyte * (len(trits) + 4))()
        k = l.i2s_pack(arr, len(trits), buf)
        out["checks"]["c_i2s_pack_matches_python"] = {"ok": bytes(buf[:k]) == blob, "lib": str(c_i2s)}
        out["kernels"]["c"] = out["kernels"].get("c", []) + ["rails/linux/i2s_pack.c"]
    except Exception as e:
        out["errors"]["c_i2s"] = str(e)
else:
    out["checks"]["c_i2s_pack_matches_python"] = {"ok": None, "note": "C library not built"}

# ---- BitLinear vs plain reference ----
x = rng.standard_normal(64).tolist()
w = rng.standard_normal(64).tolist()
bl = bitlinear(x, w)
dw = sum(abs(v) for v in w) / len(w)
wq = [max(-1, min(1, int(round(v / dw)))) for v in w]
am = max(abs(v) for v in x)
xq = [max(-127, min(127, int(round(v * 127.0 / am)))) for v in x]
acc = sum(a * b for a, b in zip(xq, wq))
yref = acc * (dw / 127.0)
out["checks"]["bitlinear_vs_reference"] = {"ok": abs(bl["y"] - yref) < 1e-9 and bl["acc"] == acc,
                                          "y": bl["y"], "reference": yref, "n": 64}

# ---- bitplane matvec vs dense reference, several sizes; C path ----
cbp = None
c_bp = lib / "libbitplane.so"
if c_bp.is_file():
    try:
        cbp = ctypes.CDLL(str(c_bp))
        cbp.junior_bitplane.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
                                        ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_size_t, ctypes.c_size_t]
        cbp.junior_bitplane.restype = ctypes.c_int
        out["kernels"]["c"] = out["kernels"].get("c", []) + ["rails/linux/bitplane.c"]
    except Exception as e:
        out["errors"]["c_bitplane"] = str(e); cbp = None

def c_matvec(T, xv, gamma):
    T = np.ascontiguousarray(T, dtype=np.int8); xv = np.ascontiguousarray(xv, dtype=np.float32)
    m, k = T.shape
    y = np.empty(m, dtype=np.float32)
    rc = cbp.junior_bitplane(T.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), xv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                             y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_float(gamma), m, k)
    return y if rc == 0 else None

sizes = req.get("sizes") or [[64, 64], [256, 256], [512, 512], [1024, 1024]]
reps = int(req.get("repeats", 7))
for m, k in sizes:
    W = rng.standard_normal((m, k)).astype(np.float32) * 0.02
    T, gamma = front.to_trit(W)
    xv = rng.standard_normal(k).astype(np.float32)
    dense = (T.astype(np.float32) * gamma) @ xv
    plain = [gamma * sum(int(T[i, j]) * float(xv[j]) for j in range(k)) for i in range(min(m, 16))]
    bp = bitplane.bitplane_matvec(T, xv, gamma)
    st = stack.run(T, xv, gamma)
    row = {"m": m, "k": k, "stack_layer": st["layer"], "stack_pick": stack.pick(m, k),
           "rel_err_bitplane": float(np.linalg.norm(bp - dense) / (np.linalg.norm(dense) + 1e-12)),
           "max_abs_err_vs_plain_first16": float(max(abs(float(bp[i]) - plain[i]) for i in range(len(plain)))),
           "rel_err_stack": float(np.linalg.norm(st["y"] - dense) / (np.linalg.norm(dense) + 1e-12)),
           "dense_fp32_ms": round(timed(lambda: (T.astype(np.float32) * gamma) @ xv, reps) * 1e3, 4),
           "bitplane_py_ms": round(timed(lambda: bitplane.bitplane_matvec(T, xv, gamma), reps) * 1e3, 4),
           "stack_ms": round(timed(lambda: stack.run(T, xv, gamma), reps) * 1e3, 4)}
    if cbp is not None:
        yc = c_matvec(T, xv, gamma)
        row["rel_err_c"] = None if yc is None else float(np.linalg.norm(yc - dense) / (np.linalg.norm(dense) + 1e-12))
        row["bitplane_c_ms"] = round(timed(lambda: c_matvec(T, xv, gamma), reps) * 1e3, 4)
    row["ok"] = row["rel_err_bitplane"] < 1e-5 and row["rel_err_stack"] < 1e-5 and (row.get("rel_err_c") in (None,) or row["rel_err_c"] < 1e-5)
    out["timing"].append(row)

out["layer_pick"] = {f"{m}x{k}": stack.pick(m, k) for m, k in ((64, 64), (512, 512), (1024, 1024), (2560, 2560))}
out["numpy"] = np.__version__
print(json.dumps(out, default=float))
"""


def self_check(sizes=None, repeats: int = 7, build: bool = True) -> dict:
    """Run the kernel self-check in a subprocess with JuniorLLM on its path."""
    t0 = time.perf_counter()
    b = build_c() if build else {"built": {}, "errors": {}, "compiler": None}
    llm = config.repo("JuniorLLM")
    base = {"protocol": PROTOCOL, "label": LABEL, "c_build": b, "juniorllm": str(llm) if llm else None}
    if llm is None:
        base.update(ok=False, error="sibling repo JuniorLLM not found; set JH_REPOS or place it next to JuniorHome")
        return base
    py = sys.executable
    env = config.env(pythonpath=llm)
    try:
        p = subprocess.run([py, "-c", WORKER], cwd=str(llm), env=env, capture_output=True, text=True, timeout=300,
                           input=json.dumps({"lib": str(build_dir()), "sizes": sizes, "repeats": repeats}))
        d = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {"errors": {"worker": p.stderr[-400:]}}
    except Exception as e:
        d = {"errors": {"worker": f"{type(e).__name__}: {e}"}}
    checks = d.get("checks", {})
    oks = [c.get("ok") for c in checks.values() if isinstance(c, dict)]
    rows = d.get("timing", [])
    ok = bool(oks) and all(o is True for o in oks if o is not None) and bool(rows) and all(r.get("ok") for r in rows) and not d.get("errors")
    base.update(d)
    base["ok"] = ok
    base["seconds"] = round(time.perf_counter() - t0, 3)
    base["conditions"] = {"cpu_count": os.cpu_count(), "repeats": repeats, "timing": "median wall time per call",
                          "python": sys.version.split()[0],
                          "note": "Single ternary matrix-vector kernels on synthetic weights. Not language-model inference."}
    base["model_note"] = ("These kernels compute one ternary matrix-vector product. They do not load or run a 4B model; "
                          "the local model path is a GGUF file run by a llama.cpp-style runtime (see slot).")
    return base


def summary_rows(res: dict) -> list:
    rows = []
    for name, c in (res.get("checks") or {}).items():
        rows.append({"check": name, "ok": {True: "pass", False: "FAIL", None: "not built"}.get(c.get("ok"), str(c.get("ok")))})
    for r in res.get("timing") or []:
        rows.append({"check": f"{r['m']}x{r['k']} {r['stack_layer']}", "ok": "pass" if r.get("ok") else "FAIL",
                     "dense_ms": r.get("dense_fp32_ms"), "bitplane_py_ms": r.get("bitplane_py_ms"),
                     "bitplane_c_ms": r.get("bitplane_c_ms"), "rel_err": r.get("rel_err_bitplane")})
    return rows


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "ports.osai.engine JuniorLLM ternary kernels cpu self-check protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.engine gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.engine",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": _flags,
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__" and "--selftest" in __import__("sys").argv:
    import json as _json
    print(_json.dumps({"ok": True, **gaia_receipt()}, indent=2, default=str))
