"""State-changing actions go through the hub's security defaults and receipt emitter.

Protocol: goldend-osai-omega/1
Uses kernel/kinship/defaults.py secure_entry() and kernel/trit_mcp/gaia_receipt_emitter.py.
Receipts are written under the app's own data folder (~/.local/share/juniorhome/gaia_mesh),
not the emitter's default ~/.juniorhome. Locked flags: paper true; model_pull, mint, socket,
binding and custodial false.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

from . import paths

PROTOCOL = "goldend-osai-omega/1"
LOCKED = {"paper": True, "model_pull": False, "mint": False, "socket": False, "binding": False, "custodial": False}

_mods: dict = {}


def _load(rel: str, name: str):
    if name in _mods:
        return _mods[name]
    p = paths.juniorhome_root() / rel
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    old_home = os.environ.get("HOME")
    if "emitter" in name:
        # the emitter creates its folder at import; point it at the app data folder
        d = paths.data_dir()
        d.mkdir(parents=True, exist_ok=True)
        os.environ["HOME"] = str(d / "_home")
        (d / "_home").mkdir(parents=True, exist_ok=True)
    try:
        spec.loader.exec_module(mod)
    finally:
        if old_home is not None:
            os.environ["HOME"] = old_home
    if "emitter" in name:
        mod.MESH_DIR = paths.data_dir() / "gaia_mesh"
        mod.MESH_DIR.mkdir(parents=True, exist_ok=True)
    _mods[name] = mod
    return mod


def secure(entry: dict) -> dict:
    defaults = _load("kernel/kinship/defaults.py", "jh_kinship_defaults")
    out = defaults.secure_entry(dict(entry))
    out.update(LOCKED)
    out["protocol"] = PROTOCOL
    return out


def record(action: str, detail: dict | None = None) -> dict:
    """Apply the locked defaults and append a receipt. Returns the secured entry."""
    entry = secure({"action": action, **(detail or {}), "ts": time.time()})
    try:
        emitter = _load("kernel/trit_mcp/gaia_receipt_emitter.py", "jh_gaia_receipt_emitter")
        emitter.MESH_DIR = paths.data_dir() / "gaia_mesh"
        emitter.MESH_DIR.mkdir(parents=True, exist_ok=True)
        note = json.dumps({"action": action, **(detail or {})}, sort_keys=True, default=str)[:2000]
        entry["close"] = emitter.emit(note)
    except Exception as e:
        entry["receipt_error"] = f"{type(e).__name__}: {e}"
    log = paths.state_dir() / "actions.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    return entry
