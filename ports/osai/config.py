"""Folder settings for the osai ports module (JuniorHome local module core).

Protocol: goldend-osai-omega/1

Defaults (can be overridden with configure() or environment variables):
  run root  JH_RUNROOT   parent folder of JuniorHome
  repos     JH_REPOS     <run root>/repos, else the first sibling folder that holds a known repo
  data      JH_DATA_DIR  <run root>/launcher-data
  home      JH_HOME      <run root>/home-full   (HOME for repo subprocesses)

Sibling repos may sit in <run root>/repos/<name> or directly in <run root>/<name>.
No machine-specific paths are built in.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROTOCOL = "goldend-osai-omega/1"
PINS = {"paper": True, "model_pull": False, "mint": False, "socket": False, "binding": False, "custodial": False}

JH = Path(__file__).resolve().parents[2]
_OVERRIDE: dict = {}
KNOWN_REPOS = ("JuniorOmega", "JuniorLLM", "JuniorStock", "FrameForge", "FrameForge2D")


def configure(repos=None, data=None, home=None, runroot=None) -> dict:
    for k, v in (("repos", repos), ("data", data), ("home", home), ("runroot", runroot)):
        if v is not None:
            _OVERRIDE[k] = Path(v)
    return paths()


def runroot() -> Path:
    return Path(_OVERRIDE.get("runroot") or os.environ.get("JH_RUNROOT") or JH.parent)


def _explicit_repos():
    v = _OVERRIDE.get("repos") or os.environ.get("JH_REPOS")
    return Path(v) if v else None


def repo_bases() -> list:
    """Folders searched for sibling repos, in order."""
    bases = []
    ex = _explicit_repos()
    if ex is not None:
        bases.append(ex)
    bases += [runroot() / "repos", runroot(), JH.parent / "repos", JH.parent]
    for anc in JH.parents:
        bases += [anc / "repos", anc]
    out = []
    for b in bases:
        if b not in out:
            out.append(b)
    return out


def repos() -> Path:
    ex = _explicit_repos()
    if ex is not None:
        return ex
    for b in repo_bases():
        if any((b / n).is_dir() for n in KNOWN_REPOS):
            return b
    return runroot() / "repos"


def repo(name: str):
    """Folder of a sibling repo, or None when it is not present."""
    if name == "JuniorHome":
        return JH
    for b in repo_bases():
        if (b / name).is_dir():
            return b / name
    return None


def repo_or_missing(name: str) -> Path:
    """Folder of a sibling repo, or a path that does not exist when it is missing."""
    return repo(name) or (JH / ".missing-sibling-repo" / name)


def data() -> Path:
    return Path(_OVERRIDE.get("data") or os.environ.get("JH_DATA_DIR") or runroot() / "launcher-data")


def home() -> Path:
    return Path(_OVERRIDE.get("home") or os.environ.get("JH_HOME") or runroot() / "home-full")


def omega_python() -> str:
    for b in repo_bases():
        p = b / "venv-omega" / "bin" / "python"
        if p.exists():
            return str(p)
    return sys.executable


def grpc_port() -> int:
    return int(os.environ.get("JH_OMEGA_GRPC_PORT", "50051"))


def env(pythonpath: Path | None = None) -> dict:
    e = dict(os.environ, HOME=str(home()), PYTHONDONTWRITEBYTECODE="1")
    e.pop("RH_LIVE", None)
    if pythonpath is not None:
        e["PYTHONPATH"] = str(pythonpath)
    return e


def paths() -> dict:
    return {"protocol": PROTOCOL, "juniorhome": str(JH), "runroot": str(runroot()), "repos": str(repos()),
            "data": str(data()), "home": str(home()), "omega_python": omega_python(), "omega_grpc_port": grpc_port()}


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
    _signal = "ports.osai.config folder settings repos data home paths protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.config gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.config",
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
