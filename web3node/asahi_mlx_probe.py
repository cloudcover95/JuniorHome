#!/usr/bin/env python3
"""Asahi MLX probe.

Core function for ROADMAP Order #4 Asahi MLX — probe only from automations.
Additive, stdlib only. Probe never downloads, never launches models or UE5.

Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. No docker.sock. No wrappers on path.py / chain_record.py / record_block.py.

Local probe of MLX availability on Apple Silicon / Asahi. Reports only.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from typing import Iterable, List, Tuple

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
BIND = "127.0.0.1"
PORT = 0  # no listen

# One trit pack, same as other held path slices.
TRIT_PACK: Tuple[int, ...] = (1, 0, -1, 1, 0, -1)

_ENC = {0: 0, 1: 1, -1: 2}


def pack_trits(trits: Iterable[int]) -> bytes:
    """Pack trits into bytes. Stdlib only. No external deps."""
    acc = bits = 0
    out = bytearray()
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit must be -1, 0 or 1")
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


PACKED = pack_trits(TRIT_PACK)


def anticon() -> dict:
    """Shared legal floor. Rejects mint / socket / UE / model pull / non-loopback."""
    bad: List[str] = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if PORT != 0:
        bad.append("port")
    return {"ok": not bad, "reject": bad}


def reject_docker_sock(path: str) -> bool:
    """True if the path looks like docker.sock. Must reject."""
    if not path:
        return False
    p = path.lower().replace("\\", "/")
    return "docker.sock" in p or p.endswith("/var/run/docker.sock") or p.endswith("docker.sock")


def _mlx_importable() -> bool:
    """Local probe only. Never installs, never downloads."""
    try:
        import mlx  # type: ignore
        return True
    except Exception:
        return False


def asahi_mlx_probe(extra: str = "") -> dict:
    """Probe Asahi / MLX presence locally.

    Returns availability flags. Probe only — no model load, no download, no UE.
    """
    ac = anticon()
    if not ac["ok"]:
        return {"ok": False, "available": False, "anticon": ac, "reason": "floor"}

    if reject_docker_sock(extra):
        return {
            "ok": False,
            "available": False,
            "reason": "docker.sock rejected",
            "extra": extra,
        }

    is_darwin = sys.platform == "darwin"
    is_arm = platform.machine().lower() in ("arm64", "aarch64")
    mlx_ok = _mlx_importable()
    asahi_hint = is_darwin and is_arm  # Asahi / Apple Silicon local hint

    body = f"asahi_mlx|{RATE}|{POOL}|{extra}|{is_darwin}|{is_arm}|{mlx_ok}".encode() + PACKED
    tip = hashlib.sha256(body).hexdigest()

    return {
        "ok": True,
        "probe": "local",
        "available": mlx_ok and asahi_hint,
        "mlx_importable": mlx_ok,
        "darwin": is_darwin,
        "arm64": is_arm,
        "asahi_hint": asahi_hint,
        "download": False,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "bind": BIND,
        "anticon": ac,
        "tip": tip[:16],
        "trit_pack": list(TRIT_PACK),
        "note": "Asahi MLX probe only from automations; no download; no model; no UE; no docker.sock",
    }


def selftest() -> int:
    """Run local checks. Exit 0 on pass. No network. No UE. No downloads."""
    errors = []

    # Floor
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac}")

    # Constants
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT or SOCKET or UE5_LAUNCH or MODEL_PULL:
        errors.append("flags not false")

    # Trit pack
    try:
        p = pack_trits(TRIT_PACK)
        if not p:
            errors.append("empty pack")
    except Exception as e:
        errors.append(f"pack failed: {e}")

    # Probe
    r1 = asahi_mlx_probe()
    if not r1.get("ok") or r1.get("download") is not False or r1.get("model_pull") is not False:
        errors.append(f"bad probe: {r1}")
    if r1.get("ue5_launch"):
        errors.append("ue5_launch not false")

    # docker.sock rejection
    bad = asahi_mlx_probe(extra="/var/run/docker.sock")
    if bad.get("ok") or "docker.sock" not in str(bad.get("reason", "")):
        errors.append(f"docker.sock not rejected: {bad}")

    # Determinism (same inputs)
    r2 = asahi_mlx_probe()
    if r2.get("tip") != r1.get("tip"):
        errors.append("not deterministic")

    # Probe-only flags
    if r1.get("probe") != "local":
        errors.append("probe not local")

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, indent=2))
        return 1

    print(json.dumps({
        "ok": True,
        "selftest": "pass",
        "available": r1["available"],
        "mlx_importable": r1["mlx_importable"],
        "darwin": r1["darwin"],
        "arm64": r1["arm64"],
        "rate": RATE,
        "pool": POOL,
        "mint": False,
        "socket": False,
        "ue5_launch": False,
        "model_pull": False,
        "download": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv or "-t" in sys.argv:
        sys.exit(selftest())
    extra = sys.argv[1] if len(sys.argv) > 1 else ""
    out = asahi_mlx_probe(extra)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out.get("ok") else 1)
