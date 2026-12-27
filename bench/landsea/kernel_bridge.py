#!/usr/bin/env python3
"""Bridge: Land/Sea Python reference <-> compiled C kernel.

Python sim.py is the reference and the fallback -- the Linux image
and smaller-model Python workflows must run with no compiler, so
import failure or a missing .so degrades to Python, labelled, never
an error. The C kernel is an optional accelerator for batch rollout
and trit scoring/filtering (4B identity path: exact integer key
11*dot-9*ham). Arena FrameForge core untouched. Loopback/none,
no network, no commits."""
from __future__ import annotations
import ctypes, hashlib, json, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sim import JuniorLandTouring, SeaCraft, DT

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "kernel_c" / "landsea_kernel.c"
SO = HERE / "kernel_c" / "liblandsea_kernel.so"

class _State(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double),
                ("z", ctypes.c_double), ("yaw", ctypes.c_double),
                ("speed", ctypes.c_double), ("vy", ctypes.c_double),
                ("step_count", ctypes.c_int64)]

def build(force=False):
    """cc -O2 -std=c11 -shared -fPIC; returns (ok, label)."""
    hdr = HERE / "kernel_c" / "landsea_kernel.h"
    if SO.exists() and not force and \
            SO.stat().st_mtime >= max(SRC.stat().st_mtime,
                                     hdr.stat().st_mtime):
        return True, "cached"
    try:
        r = subprocess.run(
            ["cc", "-O2", "-std=c11", "-shared", "-fPIC",
             "-o", str(SO), str(SRC), "-lm"],
            capture_output=True, text=True, timeout=60)
    except Exception as e:  # no compiler on image: Python fallback
        return False, f"no-compiler:{type(e).__name__}"
    return (r.returncode == 0,
            "built" if r.returncode == 0 else r.stderr.strip()[:200])

_lib = None
def lib():
    global _lib
    if _lib is None:
        ok, _ = build()
        if not ok:
            _lib = False
        else:
            try:
                _lib = ctypes.CDLL(str(SO))
                _lib.ls_rollout.restype = ctypes.c_int64
                _lib.ls_rollout.argtypes = [
                    ctypes.POINTER(_State), ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_int8), ctypes.c_int64,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double]
                _lib.ls_rollout_trace.restype = ctypes.c_int64
                _lib.ls_rollout_trace.argtypes = [
                    ctypes.POINTER(_State), ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_int8), ctypes.c_int64,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.POINTER(_State)]
                _lib.ls_rollout_batch.restype = ctypes.c_int64
                _lib.ls_rollout_batch.argtypes = [
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_int8), ctypes.c_int64,
                    ctypes.c_int64, ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(_State)]
                _lib.ls_kernel_identity.restype = ctypes.c_char_p
                _lib.ls_kernel_identity.argtypes = []
                _lib.ls_trit_key.restype = ctypes.c_int64
                _lib.ls_trit_filter.argtypes = [
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_int8), ctypes.c_int64,
                    ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
            except (OSError, AttributeError):
                _lib = False
    return _lib or None

def rollout(kind, throttle, steer, dt=DT, current=(0.0, 0.0),
            y0=0.0, vy0=0.0):
    """kind 'land'|'sea', trit scripts -> final state dict + engine.
    C when available, Python reference otherwise; same semantics."""
    assert kind in ("land", "sea") and len(throttle) == len(steer)
    L = lib()
    if L is not None:
        s = _State(0.0, y0, 0.0, 0.0, 0.0, vy0, 0)
        n = len(throttle)
        th = (ctypes.c_int8 * n)(*throttle)
        st = (ctypes.c_int8 * n)(*steer)
        rc = L.ls_rollout(ctypes.byref(s), 0 if kind == "land" else 1,
                          th, st, n, dt, current[0], current[1])
        assert rc == n, "kernel rejected trit script"
        return {"x": s.x, "y": s.y, "z": s.z, "yaw": s.yaw,
                "speed": s.speed, "vy": s.vy,
                "step_count": s.step_count, "engine": "c11"}
    craft = JuniorLandTouring() if kind == "land" else \
        SeaCraft(current=tuple(current))
    craft.pose.y, craft_vy = y0, vy0
    if kind == "sea":
        craft.vy = vy0
    for t, s_ in zip(throttle, steer):
        craft.step(int(t), int(s_), dt)
    return {"x": craft.pose.x, "y": craft.pose.y, "z": craft.pose.z,
            "yaw": craft.pose.yaw, "speed": craft.speed,
            "vy": getattr(craft, "vy", 0.0),
            "step_count": craft.step_count, "engine": "python"}

def trit_filter(query, records):
    """Exact keys 11*dot-9*ham. RETIRED list shape (roadmap item 2):
    packs once to int8 flat and delegates to trit_filter_flat -- the
    packed registry store is the production input shape; this wrapper
    exists only for legacy callers/tests."""
    import array as _a
    dim = len(query)
    flat = _a.array("b", [int(t) for r in records for t in r])
    return trit_filter_flat(_a.array("b", [int(t) for t in query]).tobytes(),
                            flat.tobytes(), len(records), dim)

def trit_filter_flat(query, flat, m, dim):
    """Zero-conversion path: query/flat are bytes or array('b') of
    int8 trits (registry records stored packed). List-of-lists API
    above is conversion-bound at 384x64 (measured 0.74x); packed
    storage is the production shape for goldend filtering."""
    L = lib()
    if L is not None:
        qb = bytes(query) if not isinstance(query, (bytes, bytearray)) \
            else bytes(query)
        fb = bytes(flat) if not isinstance(flat, (bytes, bytearray)) \
            else bytes(flat)
        assert len(qb) == dim and len(fb) == m * dim
        q = (ctypes.c_int8 * dim).from_buffer_copy(qb)
        rec = (ctypes.c_int8 * len(fb)).from_buffer_copy(fb)
        keys = (ctypes.c_int64 * m)()
        L.ls_trit_filter(q, rec, m, dim, keys)
        return list(keys), "c11-flat"
    import array as _a
    qa = _a.array("b"); qa.frombytes(bytes(query))
    fa = _a.array("b"); fa.frombytes(bytes(flat))
    out = []
    for r in range(m):
        rec = fa[r * dim:(r + 1) * dim]
        dot = sum(a * b for a, b in zip(qa, rec))
        ham = sum(a != b for a, b in zip(qa, rec))
        out.append(11 * dot - 9 * ham)
    return out, "python"

def _state_dict(s, engine):
    return {"x": s.x, "y": s.y, "z": s.z, "yaw": s.yaw,
            "speed": s.speed, "vy": s.vy,
            "step_count": s.step_count, "engine": engine}

def rollout_trace(kind, throttle, steer, dt=DT, current=(0.0, 0.0),
                  y0=0.0, vy0=0.0):
    """Per-tick states (n pre-step + final) for JEPA episodes.
    Returns (states, engine); Python fallback identical semantics."""
    assert kind in ("land", "sea") and len(throttle) == len(steer)
    n = len(throttle)
    L = lib()
    if L is not None:
        s = _State(0.0, y0, 0.0, 0.0, 0.0, vy0, 0)
        th = (ctypes.c_int8 * n)(*throttle)
        st = (ctypes.c_int8 * n)(*steer)
        trace = (_State * (n + 1))()
        rc = L.ls_rollout_trace(
            ctypes.byref(s), 0 if kind == "land" else 1, th, st, n,
            dt, current[0], current[1], trace)
        assert rc == n, "kernel rejected trit script"
        return [_state_dict(trace[i], "c11") for i in range(n + 1)], "c11"
    craft = JuniorLandTouring() if kind == "land" else \
        SeaCraft(current=tuple(current))
    craft.pose.y = y0
    if kind == "sea":
        craft.vy = vy0
    out = []
    for t, s_ in zip(throttle, steer):
        out.append({"x": craft.pose.x, "y": craft.pose.y,
                    "z": craft.pose.z, "yaw": craft.pose.yaw,
                    "speed": craft.speed,
                    "vy": getattr(craft, "vy", 0.0),
                    "step_count": craft.step_count, "engine": "python"})
        craft.step(int(t), int(s_), dt)
    out.append({"x": craft.pose.x, "y": craft.pose.y,
                "z": craft.pose.z, "yaw": craft.pose.yaw,
                "speed": craft.speed, "vy": getattr(craft, "vy", 0.0),
                "step_count": craft.step_count, "engine": "python"})
    return out, "python"

def rollout_batch(specs, dt=DT):
    """Batch rollout: specs = [{kind, throttle, steer, current?,
    y0?, vy0?}] all same tick count. One C call when available.
    Returns (final_states, engine)."""
    assert specs
    n = len(specs[0]["throttle"])
    assert all(len(s["throttle"]) == n == len(s["steer"]) for s in specs)
    m = len(specs)
    L = lib()
    if L is not None:
        kinds = (ctypes.c_int8 * m)(
            *[0 if s["kind"] == "land" else 1 for s in specs])
        th = (ctypes.c_int8 * (m * n))(
            *[t for s in specs for t in s["throttle"]])
        st = (ctypes.c_int8 * (m * n))(
            *[t for s in specs for t in s["steer"]])
        cur = (ctypes.c_double * (2 * m))(
            *[v for s in specs for v in s.get("current", (0.0, 0.0))])
        y0 = (ctypes.c_double * m)(*[s.get("y0", 0.0) for s in specs])
        vy0 = (ctypes.c_double * m)(*[s.get("vy0", 0.0) for s in specs])
        out = (_State * m)()
        rc = L.ls_rollout_batch(kinds, th, st, m, n, dt, cur, y0, vy0, out)
        assert rc == m, "kernel rejected batch"
        return [_state_dict(out[i], "c11") for i in range(m)], "c11"
    return [rollout(s["kind"], s["throttle"], s["steer"], dt,
                    s.get("current", (0.0, 0.0)), s.get("y0", 0.0),
                    s.get("vy0", 0.0)) for s in specs], "python"


IDENTITY_EXPECTED = (
    "JuniorLandSea|no-slot|media|pin:probe-only|"
    "goldend-osai-omega/1|rate0.05|A=left|dt1/60|"
    "land484/513.1583|sea561/427.9377|kernel_c11_v2|"
    "python_reference_sim.py|arena_frameforge_untouched")

def identity():
    """Kernel identity handshake vs registry_entry.json.

    C string is canonical in-kernel; registry JSON is canonical
    module identity (no-slot/media/pin:probe-only, baselines,
    control law). Mismatch = stale .so / drifted registry:
    reported, never silently accepted. Python fallback (no
    compiler, Linux image) returns registry identity labelled
    engine=python, kernel_verified=False."""
    reg = json.loads((HERE / "registry_entry.json").read_text())
    ident = reg["identity"]; base = ident["baselines"]
    checks = {
        "name": reg["name"] == "JuniorLandSea",
        "no_slot": reg["slot"] == "no-slot" and ident["slot"] == "no-slot",
        "media": reg["runtime"] == "media",
        "pin_probe_only": reg["pin_status"] == "pin:probe-only",
        "protocol": reg["protocol"] == "goldend-osai-omega/1",
        "rate_005": reg["rate"] == 0.05,
        "vehicle_touring": ident["vehicle"] == "JuniorLand Touring",
        "baselines": (base["land_capture_tick"] == 484
                      and base["land_score"] == 513.1583
                      and base["sea_capture_tick"] == 561
                      and base["sea_score"] == 427.9377),
        "flags_false": not any(reg["flags"].values()),
        "loopback": reg["bind"] == "127.0.0.1",
        "not_in_25": ident["in_25_repo_registry"] is False,
    }
    L = lib()
    kernel_str = None
    if L is not None:
        try:
            kernel_str = L.ls_kernel_identity().decode()
        except (AttributeError, UnicodeDecodeError):
            kernel_str = None
    checks["kernel_string"] = kernel_str == IDENTITY_EXPECTED
    seal_src = kernel_str or IDENTITY_EXPECTED
    return {
        "name": "JuniorLandSea", "slot": "no-slot", "registry_slot": False, "runtime": "media",
        "pin_status": "pin:probe-only",
        "protocol": "goldend-osai-omega/1", "rate": 0.05,
        "vehicle": "JuniorLand Touring",
        "engine": "c11" if kernel_str else "python",
        "kernel_identity": kernel_str,
        "kernel_verified": bool(kernel_str) and all(checks.values()),
        "registry_ok": all(v for k, v in checks.items()
                           if k != "kernel_string"),
        "checks": checks,
        "identity_seal": hashlib.sha256(
            seal_src.encode()).hexdigest()[:16],
        "arena_frameforge_core": "untouched",
    }
