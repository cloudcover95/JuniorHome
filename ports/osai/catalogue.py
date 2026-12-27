"""Catalogue of adjacent cloudcover95 repos, with live import/compile probes.

Probes only import a module or byte-compile files; nothing is executed beyond
module import, and trading, daemon, wallet, keyboard/mouse and overnight code is
never imported or run.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import config

_CACHE = {"t": 0, "data": None}

# probe: ("import", module, [sys.path dirs relative to repo]) or ("compile",) or None
CATALOGUE = [
    {"repo": "JuniorHome", "what": "Local-first edge home hub; hosts the web UI, API, StoneField, KoiRig and JuniorClimbs.", "probe": None, "open": "home"},
    {"repo": "FrameForge", "what": "Scene source repo (scene / viewport traits): original-roster arena fighter studio: Python sim, web3d-grok 3D web slice, Cub skin catalog, Unreal/Blender folders.", "probe": None, "open": "scene"},
    {"repo": "FrameForge2D", "what": "Scene source repo: 2D web/itch kernel of FrameForge (branch fix/elev-white-screen-trit, which has the full site).", "probe": None, "open": "scene"},
    {"repo": "JuniorOmega", "what": "Spatial / mesh visualization and CAD layer; gRPC face-mesh receiver, legacy DXF-to-mesh CAD, SwiftUI TrueDepth scanner.", "probe": None, "open": "omega"},
    {"repo": "JuniorLLM", "what": "Local LLM ports, routers, guardrails, prompt templates and rails.", "probe": None, "open": "prompt"},
    {"repo": "JuniorStock", "what": "Paper research / quant code: stdlib forecasting trit indicators and winsor risk stats. Daemon uses random data.", "probe": None, "open": "stock"},
    {"repo": "JuniorClimbs", "what": "Climbing gym management web app (members, check-in, POS). Also bundled inside JuniorHome.", "probe": None, "open": "climbs"},
    {"repo": "JuniorCoach", "what": "Coaching layer for climbing/bouldering: training load, readiness, HR zones, timelines.",
     "probe": ("import", "backend.hr_zones", [""])},
    {"repo": "JuniorEngrTools", "what": "Engineering toolkit: calculators (bolts, pipes, acoustics...), inventory, maintenance.",
     "probe": ("import", "calculators.bolt_analysis", [""])},
    {"repo": "JuniorMemSys-Suite", "what": "Memory system: knowledge graph, memory benchmarks. Includes a macOS-built .so.",
     "probe": ("import", "junior_memsys_suite.core.knowledge_graph", [""])},
    {"repo": "JuniorPoker", "what": "Local Hold'em helper: equity, ICM, bubble factor, combos. RFID/HID needs a reader.",
     "probe": ("import", "juniorpoker.outs_equity", [""])},
    {"repo": "JuniorQuant", "what": "Quant / ternary calibration SDK. Includes macOS .so binaries.",
     "probe": ("import", "jc_quant.core.trit_spread_commit", ["src"])},
    {"repo": "JuniorFetch", "what": "Fetch / crawler and memory palace utilities.", "probe": ("import", "juniorfetch.core.tda_mesh", [""])},
    {"repo": "JuniorPiPython", "what": "Python BitNet ternary inference library for edge devices.", "probe": ("import", "bitnet.core.ternary", [""])},
    {"repo": "JuniorPiThon", "what": "Edge Python host for JuniorHome / JuniorLLM.", "probe": ("import", "juniorpithon.core.token_economy", ["src"])},
    {"repo": "JuniorPython-Suite", "what": "Python automation and workflow tools.", "probe": ("import", "core.pipeline", [""])},
    {"repo": "JuniorDrive", "what": "Robotics / sim-to-real routing on JuniorHome rails.", "probe": ("import", "core.router", [""])},
    {"repo": "AGI_SDK", "what": "Earlier central logic layer: ModelRouter, WorkflowEngine.", "probe": ("import", "core.ModelRouter", [""])},
    {"repo": "JuniorAGI_SDK", "what": "Central logic layer: WorkflowEngine, ModelRouter, coaching agents.", "probe": ("import", "core.ModelRouter", [""])},
    {"repo": "stocksnode", "what": "Financial engine / LLM sandbox node with receipt ledgers.", "probe": ("import", "src.jc_omni.distance_ladder", [""])},
    {"repo": "web3node", "what": "Trit-quant / receipt tooling; main development lives in JuniorHome web3node/.", "probe": ("compile",)},
    {"repo": "BitNet-mlx", "what": "MLX-native 1.58-bit ternary kernels for Apple Silicon.", "probe": ("compile",)},
    {"repo": "JuniorSOL", "what": "Solana-adjacent local ledger and trit receipts. Catalogue only; no wallets.", "probe": ("compile",)},
    {"repo": "JuniorSolana", "what": "Archive name of JuniorSOL.", "probe": ("compile",)},
    {"repo": "crispy-mouse", "what": "Mouse/keyboard control hub. Not run: keyboard/mouse-control code is excluded.", "probe": None, "skip": "excluded by limits (keyboard/mouse control)"},
    {"repo": "cloudcover95", "what": "Profile README repository.", "probe": None, "skip": "no code"},
    {"repo": "JuniorLive", "what": "Private: live trading parameters and broker wiring (GitHub README only).", "probe": None, "skip": "not copied; trading code excluded"},
    {"repo": "JuniorAssets", "what": "Private: legal, asset and compliance directories (GitHub README only).", "probe": None, "skip": "not copied"},
    {"repo": "bold-summit-wood-quiet", "what": "App-builder workspace (Vite/TypeScript web app template).", "probe": None, "skip": "not copied"},
]


def repo_dir(name):
    return config.repo(name)


def git_info(d: Path):
    def g(*a):
        try:
            return subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": g("rev-parse", "--short", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "date": g("log", "-1", "--format=%cd", "--date=iso")}


def probe(d: Path, p):
    if not p:
        return None
    if p[0] == "import":
        mod, paths = p[1], p[2]
        code = "import sys\n" + "".join(f"sys.path.insert(0, {str(d / x)!r})\n" for x in paths) + f"import {mod}\nprint('imported')"
        try:
            r = subprocess.run([sys.executable, "-c", code], cwd=str(d), env=config.env(), capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return {"probe": f"import {mod}", "status": "timeout"}
        if r.returncode == 0:
            return {"probe": f"import {mod}", "status": "imports"}
        err = (r.stderr.strip().splitlines() or [""])[-1][:220]
        st = "needs MLX / Mac" if "mlx" in err else "import fails"
        return {"probe": f"import {mod}", "status": st, "error": err}
    files = [f for f in d.rglob("*.py") if ".git" not in f.parts]
    bad = []
    for f in files:
        r = subprocess.run([sys.executable, "-m", "py_compile", str(f)], capture_output=True, text=True, env=config.env(), timeout=30)
        if r.returncode:
            bad.append(str(f.relative_to(d)))
    return {"probe": f"byte-compile {len(files)} Python files", "status": "all compile" if not bad else f"{len(bad)} fail to compile",
            "failing": bad[:8]}


def catalogue(refresh=False):
    if _CACHE["data"] and not refresh and time.time() - _CACHE["t"] < 300:
        return _CACHE["data"]
    out = []
    for c in CATALOGUE:
        d = repo_dir(c["repo"])
        row = {"repo": c["repo"], "what": c["what"], "local_copy": str(d) if d else None}
        if d:
            row.update(git_info(d))
            row["python_files"] = sum(1 for f in d.rglob("*.py") if ".git" not in f.parts)
        if c.get("skip"):
            row["runs_here"] = c["skip"]
        elif c.get("open"):
            row["runs_here"] = "wired into this app"
            row["open"] = c["open"]
        elif d and c.get("probe"):
            pr = probe(d, c["probe"])
            row["probe"] = pr
            row["runs_here"] = pr["status"] if pr else "not probed"
        else:
            row["runs_here"] = "no local copy"
        out.append(row)
    data = {"protocol": config.PROTOCOL, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "repos": out,
            "note": "Probes import one module or byte-compile files. 'imports' means the module loads; it does not mean every feature works. Status comes from the probe only."}
    _CACHE.update(t=time.time(), data=data)
    return data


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
    _signal = "ports.osai.catalogue adjacent repos import compile probes protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.catalogue gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.catalogue",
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
