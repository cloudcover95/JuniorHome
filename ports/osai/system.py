"""system: read-only status of what JuniorOSai + JuniorLLM provide on this machine.

Protocol: goldend-osai-omega/1

Reports kernels (Python and C), the layer pick, gate/policy state, pins, the model slot,
and the vault/ledger systems. Receipt-only or placeholder parts say so.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys

from . import config, engine, slot, vault

PROTOCOL = config.PROTOCOL


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate_state() -> dict:
    """Policy pins from kernel/kinship/defaults.py and the web3node osai gate, read-only."""
    out = {}
    d = config.JH / "kernel" / "kinship" / "defaults.py"
    try:
        m = _load(d, "jh_kinship_defaults")
        out["defaults"] = dict(m.DEFAULTS)
        e = m.secure_entry({"model_pull": True, "mint": True})
        out["hard_locks_hold"] = e["model_pull"] is False and e["mint"] is False and e["socket"] is False
        out["defaults_source"] = "kernel/kinship/defaults.py"
    except Exception as ex:
        out["defaults_error"] = f"{type(ex).__name__}: {ex}"
    w = config.JH / "web3node"
    try:
        old = list(sys.path)
        sys.path.insert(0, str(w))
        try:
            g = _load(w / "osai_gate.py", "jh_osai_gate")
            out["osai_gate"] = g.gate()
        finally:
            sys.path[:] = old
        out["osai_gate_source"] = "web3node/osai_gate.py -> gated_pack.close (six_gate + winsor pack)"
    except Exception as ex:
        out["osai_gate_error"] = f"{type(ex).__name__}: {ex}"
    return out


def omega_stubs() -> dict:
    """Real JuniorOmega pipeline errors and stub files, via omega.pipeline_probe (read-only)."""
    if config.repo("JuniorOmega") is None:
        return {"available": False, "error": "JuniorOmega repo not found"}
    try:
        from . import omega
        r = omega.pipeline_probe()
    except Exception as ex:
        return {"available": False, "error": f"{type(ex).__name__}: {ex}"}
    stubs = {}
    for rel, src in (r.get("stub_files") or {}).items():
        lines = [l for l in (src or "").splitlines() if l.strip() and not l.strip().startswith("#")]
        stubs["JuniorOmega " + rel] = "stub: " + " / ".join(lines[-3:])[:160] if src != "missing" else "missing"
    return {"available": True, "orchestrator_errors": r.get("orchestrator"),
            "stub_files": stubs, "manifold": r.get("manifold"), "mesh_generator": r.get("mesh_generator")}


def status(gguf: str | None = None) -> dict:
    llm = config.repo("JuniorLLM")
    c = engine.build_c()
    kernels = []
    if llm is not None:
        for rel, what in (("junior_bitnet/i2s.py", "I2_S pack/unpack"), ("junior_bitnet/bitlinear.py", "BitLinear"),
                          ("junior_osai/kernels/bitplane.py", "bit-plane matvec (numpy)"),
                          ("junior_osai/kernels/front.py", "float -> ternary front"),
                          ("junior_osai/kernels/stack.py", "size-based layer pick t0/t1/t2"),
                          ("junior_bitnet/sidecar.py", "deprecated alias of edgepack")):
            kernels.append({"file": "JuniorLLM " + rel, "what": what, "present": (llm / rel).is_file()})
        native_so = (llm / "rails/linux/libjunior_bitplane.so").is_file()
    else:
        native_so = False
    try:
        import importlib.metadata
        npv = importlib.metadata.version("numpy") if importlib.util.find_spec("numpy") else None
    except Exception:
        npv = None
    layers = {
        "t0_python": "dense numpy matvec on ternary weights (< 512x512)",
        "t1_bitplane": "numpy bit-plane matvec (512x512 up to 1024x1024)",
        "t2_native": "C bit-plane via rails/linux/bitplane_ffi.py; falls back to t1 unless libjunior_bitplane.so sits next to the ffi",
    }
    return {
        "protocol": PROTOCOL,
        "pins": dict(config.PINS),
        "machine": {"cpu_count": os.cpu_count(), "python": sys.version.split()[0], "platform": platform.platform(),
                    "numpy": npv, "c_compiler": shutil.which("cc") or shutil.which("gcc")},
        "juniorllm": str(llm) if llm else None,
        "kernels": kernels,
        "c_path": {"built_by_app": c.get("built", {}), "errors": c.get("errors", {}),
                   "repo_native_so_present": native_so,
                   "note": "C libraries are compiled into the app data folder; the repo stack only loads rails/linux/libjunior_bitplane.so, "
                           "so its t2_native layer falls back to the numpy bit-plane unless that file exists"},
        "layers": layers,
        "gate": gate_state(),
        "model_slot": slot.status(gguf, with_sha=False),
        "vault": vault.overview(),
        "junioromega": omega_stubs(),
        "inference": {
            "in_house_text_generation": False,
            "note": "JuniorOSai status card (JuniorHome web3node/juniorosai.py) says: prototype - kernel+card, not a 2B checkpoint. "
                    "No in-house trained language-model weights ship. Ternary kernels are matrix building blocks, not a language model.",
        },
        "placeholders": [
            "JuniorHome kernel/harness/local_infer.py: routes/receipts only; returns no_local_envelope without an envelope",
            "JuniorLLM junior_aie/flywheel.py: LoRA job receipt only; no trainer",
            "JuniorLLM docs/TRAIN.md: 'trained false'",
            "JuniorLLM juniorllm/main.py CLI: needs typer; routes text, calls no model",
            "bitnet_net: local mint/transfer ledger demo; mint is pinned false, not used",
        ],
    }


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
    _signal = "ports.osai.system read-only status JuniorOSai JuniorLLM gate protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.system gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.system",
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
