"""JuniorOmega visual-layer adapter (read-only use of the JuniorOmega copy).

Everything drawn comes from JuniorOmega's own code or from another module's real
output. Where Omega's code cannot process something, the result says so.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import config

HERE = Path(__file__).resolve().parent


def _omega():
    return config.repo_or_missing("JuniorOmega")


def _ff():
    return config.repo_or_missing("FrameForge")


def _odata():
    return config.data() / "omega"


def _env():
    return config.env(pythonpath=_omega())


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def run(args, cwd=None, timeout=40, py=None):
    try:
        p = subprocess.run([str(py or config.omega_python()), *args], cwd=str(cwd or _omega()), env=_env(), capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except FileNotFoundError as e:
        return -1, "", str(e)


def receiver_status():
    """Receiver status. Includes the protocol id."""
    listening = port_open(config.grpc_port())
    addrs = []
    try:
        out = subprocess.run(["ss", "-ltnH", f"sport = :{config.grpc_port()}"], capture_output=True, text=True, timeout=5).stdout
        addrs = [line.split()[3] for line in out.splitlines() if len(line.split()) > 3]
    except Exception:
        pass
    return {"protocol": config.PROTOCOL, "port": config.grpc_port(), "listening": listening, "addresses": addrs,
            "localhost_only": bool(addrs) and all(a.startswith("127.0.0.1") or a.startswith("[::ffff:127.0.0.1]") or a == "[::1]:%d" % config.grpc_port() for a in addrs)}


def pipeline_probe():
    """Run Omega's orchestrator pipeline on a synthetic mesh and report what happens."""
    code = (
        "import json, numpy as np\n"
        "from omega_orchestrator import execute_pipeline\n"
        "v = np.zeros((12, 3), dtype=np.float32)\n"
        "res = {}\n"
        "try:\n"
        "    execute_pipeline(input_path=None, grpc_payload=v); res['grpc_call'] = 'ok'\n"
        "except Exception as e:\n"
        "    res['grpc_call'] = type(e).__name__ + ': ' + str(e)\n"
        "try:\n"
        "    execute_pipeline(grpc_payload=v); res['direct_call'] = 'ok'\n"
        "except Exception as e:\n"
        "    res['direct_call'] = type(e).__name__ + ': ' + str(e)\n"
        "print(json.dumps(res))\n"
    )
    rc, out, err = run(["-c", code])
    try:
        res = json.loads(out.splitlines()[-1])
    except Exception:
        res = {"error": (err or out)[-300:]}
    stubs = {}
    for rel in ("core/mps_compute.py", "core/sandbox_customizer.py", "fabrication/gcode_generator.py", "core/tda_inference.py"):
        try:
            stubs[rel] = (_omega() / rel).read_text().strip()
        except Exception:
            stubs[rel] = "missing"
    mlx = run(["-c", "import importlib.util as u; print(u.find_spec('mlx') is not None)"])[1] == "True"
    return {"orchestrator": res, "stub_files": stubs,
            "manifold": {"file": "src/manifolds/ternary_spatial_manifold.py", "requires": "mlx.core",
                         "mlx_available": mlx,
                         "status": "cannot run here: needs Apple MLX" if not mlx else "mlx importable"},
            "mesh_generator": "src/junioromega/mesh_generator.py returns vertices=None, faces=None (placeholder)"}


def synthetic_mesh(kind: str = "ellipsoid", n: int = 1220, seed: int = 7):
    """Deterministic synthetic point cloud. Not a real face, not sensor data."""
    rng = random.Random(seed)
    pts = []
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(n):
        y = 1 - (i / max(n - 1, 1)) * 2
        r = math.sqrt(max(0.0, 1 - y * y))
        th = ga * i
        x, z = math.cos(th) * r, math.sin(th) * r
        if kind == "ellipsoid":  # head-like ellipsoid with a nose bump, synthetic
            px, py, pz = x * 0.5, y * 0.7, z * 0.45
            if z > 0.6 and abs(y) < 0.25:
                pz += 0.12 * (z - 0.6)
        elif kind == "torus":
            a = 2 * math.pi * i / n
            b = 2 * math.pi * ((i * 13) % n) / n
            px, py, pz = (0.6 + 0.22 * math.cos(b)) * math.cos(a), 0.22 * math.sin(b), (0.6 + 0.22 * math.cos(b)) * math.sin(a)
        else:
            px, py, pz = x, y, z
        j = 0.004
        pts.append([px + rng.uniform(-j, j), py + rng.uniform(-j, j), pz + rng.uniform(-j, j)])
    return pts


def send_synthetic(kind: str = "ellipsoid", n: int = 1220):
    pts = synthetic_mesh(kind, n)
    _odata().mkdir(parents=True, exist_ok=True)
    last = _odata() / "last_received.json"
    before = last.stat().st_mtime if last.exists() else 0
    code = (
        "import json, sys, grpc\n"
        "from proto import facial_pb2, facial_pb2_grpc\n"
        "pts = json.loads(sys.stdin.read())\n"
        "flat = [c for p in pts for c in p]\n"
        "stub = facial_pb2_grpc.FacialServiceStub(grpc.insecure_channel('127.0.0.1:%d'))\n"
        "try:\n"
        "    r = stub.SendFacialMesh(facial_pb2.FacialMesh(vertices=flat), timeout=15)\n"
        "    print(json.dumps({'rpc': 'ok', 'status': r.status, 'gcode_path': r.gcode_path}))\n"
        "except grpc.RpcError as e:\n"
        "    print(json.dumps({'rpc': 'error', 'code': str(e.code()), 'details': e.details()}))\n"
    ) % config.grpc_port()
    try:
        p = subprocess.run([str(config.omega_python()), "-c", code], cwd=str(_omega()), env=_env(), input=json.dumps(pts),
                           capture_output=True, text=True, timeout=30)
        try:
            rpc = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            rpc = {"rpc": "error", "details": (p.stderr or p.stdout)[-300:]}
    except Exception as e:
        rpc = {"rpc": "error", "details": str(e)}
    rec = None
    for _ in range(20):
        if last.exists() and last.stat().st_mtime >= before and last.stat().st_mtime > 0:
            try:
                rec = json.loads(last.read_text())
                if rec.get("n_vertices") == len(pts):
                    break
            except Exception:
                pass
        time.sleep(0.1)
    received = rec.get("vertices") if rec else None
    same = bool(received) and len(received) == len(pts) and all(
        abs(a - b) < 1e-5 for pa, pb in zip(received, pts) for a, b in zip(pa, pb))
    return {
        "label": "synthetic test data",
        "mesh_kind": kind,
        "sent_vertices": len(pts),
        "receiver": receiver_status(),
        "rpc_result": rpc,
        "received_by_repo_servicer": rec is not None,
        "received_vertices_match_sent": same,
        "received_at": rec.get("received_at") if rec else None,
        "pipeline": rec.get("pipeline") if rec else None,
        "points": received if received else pts,
        "points_source": "vertices recorded from JuniorOmega core/grpc_receiver.py FacialPayloadServicer after it received the gRPC message"
                         if received else "sent points (receiver did not record)",
        "note": "Synthetic test data. The Swift client would send a TrueDepth mesh here; no real face data is used.",
    }


def cad_box():
    out = _odata() / "cad"
    out.mkdir(parents=True, exist_ok=True)
    fx = _omega() / "cad/legacy/fixtures"
    rc, stdout, err = run(["-m", "cad.legacy", "project", str(fx / "bracket_r12.dxf"),
                           str(fx / "bracket_r12.sidecar.txt"), str(out)])
    try:
        info = json.loads(stdout)
    except Exception:
        info = {"error": (err or stdout)[-300:]}
    verts, faces = [], []
    obj = out / "model.obj"
    if obj.exists():
        for line in obj.read_text().splitlines():
            p = line.split()
            if p and p[0] == "v":
                verts.append([float(x) for x in p[1:4]])
            elif p and p[0] == "f":
                faces.append([int(x.split("/")[0]) - 1 for x in p[1:]])
    return {"source": "JuniorOmega cad/legacy project export (cad.legacy.mesh.write_obj) on repo fixture bracket_r12.dxf + sidecar",
            "label": "repo fixture drawing (bracket), real Omega CAD output",
            "report": {k: info.get(k) for k in ("source", "units", "title", "revision", "solid", "pilot")} if isinstance(info, dict) else info,
            "vertices": verts, "faces": faces, "obj_written": obj.exists()}


def cub_mesh():
    if config.repo("FrameForge") is None:
        return {"error": "sibling repo FrameForge (scene source) not found; set JH_REPOS or place it next to JuniorHome",
                "vertices": [], "faces": []}
    d = config.data() / "scene-cub"
    gltf, binf = d / "fighter_cub.gltf", d / "fighter_cub.bin"
    if not gltf.exists():
        code = ("import sys; sys.path.insert(0, %r)\nfrom pathlib import Path\n"
                "from python.frameforge import mesh_emit\n"
                "mesh_emit.write_gltf(Path(%r) / 'fighter_cub.gltf', 'Ff_Cub', mesh_emit.COLORS['cub'])\n") % (str(_ff()), str(d))
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-c", code], cwd=str(_ff()), env=_env(), capture_output=True, timeout=30)
    if not (gltf.exists() and binf.exists()):
        return {"error": "cub mesh not generated"}
    import struct
    doc = json.loads(gltf.read_text())
    raw = binf.read_bytes()
    prim = doc["meshes"][0]["primitives"][0]
    pa = doc["accessors"][prim["attributes"]["POSITION"]]
    pv = doc["bufferViews"][pa["bufferView"]]
    off = pv.get("byteOffset", 0) + pa.get("byteOffset", 0)
    pos = struct.unpack_from("<%df" % (pa["count"] * 3), raw, off)
    ia = doc["accessors"][prim["indices"]]
    iv = doc["bufferViews"][ia["bufferView"]]
    ioff = iv.get("byteOffset", 0) + ia.get("byteOffset", 0)
    idx = struct.unpack_from("<%dI" % ia["count"], raw, ioff)
    verts = [list(pos[i * 3:i * 3 + 3]) for i in range(pa["count"])]
    faces = [list(idx[i * 3:i * 3 + 3]) for i in range(ia["count"] // 3)]
    color = doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    return {"source": "scene mesh from FrameForge python/frameforge/mesh_emit.py write_gltf (generated glTF, node Ff_Cub)",
            "vertices": verts, "faces": faces, "baseColorFactor": color}


def overview():
    return {
        "protocol": config.PROTOCOL,
        "pins": dict(config.PINS),
        "receiver": receiver_status(),
        "pipeline": pipeline_probe(),
        "omega_repo": str(_omega()),
        "visualizer_note": "Returns points, vertices and faces for the native app to draw (Omega's own ui_controller.py plot needs gradio + plotly and calls the stubbed pipeline).",
    }


def start_receiver() -> dict:
    """Start the JuniorOmega receiver (repo servicer, 127.0.0.1 only) if it is not already listening."""
    st = receiver_status()
    if st["listening"]:
        mine = _receiver_pid_is_ours()
        return {"started": False, "pid": None, "status": st, "managed": mine,
                "error": None if st["localhost_only"] else "port in use on a non-loopback address",
                "note": None if mine else "a receiver is already listening that this module did not start; its records may be in another data folder"}
    if config.repo("JuniorOmega") is None:
        return {"started": False, "pid": None, "status": st,
                "error": "sibling repo JuniorOmega not found; set JH_REPOS or place it next to JuniorHome"}
    logs = config.data() / "omega"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        log = open(logs / "receiver.log", "ab")
        env = dict(_env(), JH_REPOS=str(_omega().parent), JH_DATA_DIR=str(config.data()), JH_HOME=str(config.home()))
        p = subprocess.Popen([config.omega_python(), str(HERE / "omega_receiver.py")], cwd=str(_omega()), env=env,
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    except Exception as e:
        return {"started": False, "pid": None, "status": receiver_status(), "error": str(e)}
    deadline = time.time() + 15
    while time.time() < deadline and not port_open(config.grpc_port()):
        if p.poll() is not None:
            break
        time.sleep(0.2)
    st = receiver_status()
    err = None
    if not st["listening"]:
        try:
            err = (logs / "receiver.log").read_text()[-300:]
        except Exception:
            err = "receiver did not start"
    else:
        (logs / "receiver.pid").write_text(str(p.pid))
    return {"started": st["listening"], "pid": p.pid, "status": st, "error": err}


def _receiver_pid_is_ours() -> bool:
    pidf = config.data() / "omega" / "receiver.pid"
    try:
        pid = int(pidf.read_text().strip())
        return "omega_receiver.py" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="ignore")
    except Exception:
        return False


def stop_receiver() -> dict:
    """Stop a receiver started by start_receiver() (only if its command line is omega_receiver.py)."""
    pidf = config.data() / "omega" / "receiver.pid"
    stopped = False
    try:
        pid = int(pidf.read_text().strip())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="ignore")
        if "omega_receiver.py" in cmd:
            os.kill(pid, 15)
            stopped = True
    except Exception:
        pass
    pidf.unlink(missing_ok=True)
    return {"stopped": stopped}


def stonefield_series(n: int = 21) -> dict:
    """StoneField tick() over a sweep of hold_wear values, computed by JuniorHome's own code."""
    n = max(2, min(int(n), 201))
    lines = [
        "import json",
        "import packs.stonefield.field as f",
        "rows = []",
        "for i in range(%d):" % n,
        "    w = round(i / (%d - 1), 3)" % n,
        "    t = f.tick(w, 0.2, 0.6)",
        "    env = t.get('envelope') or {}",
        "    rows.append({'hold_wear': w, 'action': t.get('action'), 'wear': t.get('wear'), 'trit': env.get('trit'), 'margin': env.get('margin'), 'grade': (t.get('grade_hint') or {}).get('grade')})",
        "print(json.dumps(rows))",
    ]
    try:
        p = subprocess.run([sys.executable, "-c", chr(10).join(lines)], cwd=str(config.JH), env=config.env(),
                           capture_output=True, text=True, timeout=60)
        rows = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else []
        err = None if rows else p.stderr.strip()[-300:]
    except Exception as e:
        rows, err = [], str(e)
    return {"source": "packs/stonefield/field.py tick(hold_wear, 0.2, 0.6) for hold_wear 0..1",
            "inputs_note": "hold_wear swept by this module; traffic 0.2 and lidar 0.6 are the repo defaults",
            "rows": rows, "error": err}


def stock_series(n: int = 120, seed: int = 20261223) -> dict:
    from . import stock
    return stock.research(n, seed)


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
    _signal = "ports.osai.omega JuniorOmega visual layer adapter synthetic mesh protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.omega gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.omega",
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
