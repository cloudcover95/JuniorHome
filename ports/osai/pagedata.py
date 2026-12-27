"""Data files that some JuniorHome pages fetch, produced by JuniorHome's own generators.

ui/tuner.html fetches /.juniorhome/os/tuner_dash.json, surfaces/web/home.html fetches
dash.json and surfaces/web/index.html fetches ticket.json. The generators write under
HOME/.juniorhome; the copies here go to <data>/page-data/home/. No values are invented:
the tuner tile uses the example row from web3node/tuner/dash.py's own __main__.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import subprocess
import sys

from . import config


def page_data_dir():
    return config.data() / "page-data" / "home"


def generate_page_data() -> dict:
    gen_home = page_data_dir()
    gen_home.mkdir(parents=True, exist_ok=True)
    lines = [
        "import sys, json, shutil",
        "from pathlib import Path",
        "sys.path.insert(0, 'web3node')",
        "import dash, surface_spin",
        "from tuner import dash as td",
        "o = Path(%r)" % str(gen_home),
        "d = dash.status()",
        "shutil.copy(Path.home() / '.juniorhome' / 'os' / 'dash.json', o / 'dash.json')",
        "t = surface_spin.spin('web')",
        "shutil.copy(Path.home() / '.juniorhome' / 'surfaces' / 'web' / 'ticket.json', o / 'ticket.json')",
        "# the repo's own __main__ example row for the tuner tile",
        "p = td.write({'rpm': 4500, 'power_hp': 120, 'afr': 14.7})",
        "(o / 'os').mkdir(parents=True, exist_ok=True)",
        "shutil.copy(p, o / 'os' / 'tuner_dash.json')",
        "print(json.dumps({'ok': True}))",
    ]
    try:
        p = subprocess.run([sys.executable, "-c", chr(10).join(lines)], cwd=str(config.JH), env=config.env(),
                           capture_output=True, text=True, timeout=60)
        rc, err = p.returncode, p.stderr.strip()
    except Exception as e:
        rc, err = -1, str(e)
    files = {n: (gen_home / n).is_file() for n in ("dash.json", "ticket.json", "os/tuner_dash.json")}
    return {"ok": rc == 0 and all(files.values()), "dir": str(gen_home), "files": files,
            "error": None if rc == 0 else err[-300:],
            "sources": {"dash.json": "web3node/dash.py status()", "ticket.json": "web3node/surface_spin.py spin('web')",
                        "os/tuner_dash.json": "web3node/tuner/dash.py write() with the example row from its __main__"}}


def page_data_file(rel: str):
    """Path of a generated file such as 'dash.json' or 'os/tuner_dash.json', generating it if missing."""
    f = (page_data_dir() / rel).resolve()
    if page_data_dir().resolve() not in f.parents:
        return None
    if not f.is_file():
        generate_page_data()
    return f if f.is_file() else None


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
    _signal = "ports.osai.pagedata page data generators dash ticket tuner protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.pagedata gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.pagedata",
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
