#!/usr/bin/env python3
"""Advance UE5 launch gate that stays false (local watts seal 20261230_1328).

ROADMAP: UE5 launch gate stays false until conditions, never boots.
Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Never downloads. Probe only.
Additive. Cap 1 file. Does not wrap path/chain/record.
Dated 20261230_1328. Distinct by local watts seal; gate remains false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False  # must stay false
MODEL_PULL = False
RATE_POLL = False
PROBE_ONLY = True
NEVER_DOWNLOAD = True
BIND = "127.0.0.1"
WATTS_MIN = 80
ITEM = (
    "ROADMAP UE5 launch gate that stays false. "
    "Local watts seal. Rate 0.05. Pool held. "
    "Path held. Opt-in AntiCon. One trit pack. "
    "mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md UE5 launch gate"
ORDER = 5
SEAL_TAG = "local_watts_seal_20261230_1328"

_ENC = {0: 0, 1: 1, -1: 2}


def pack(trits) -> bytes:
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


PACK = pack(TRIT_PACK)


def anticon() -> dict:
    bad = []
    if not OPT_IN:
        bad.append("opt_in")
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if not PROBE_ONLY:
        bad.append("probe_only")
    if not NEVER_DOWNLOAD:
        bad.append("never_download")
    if BIND != "127.0.0.1":
        bad.append("bind")
    if POOL != "held":
        bad.append("pool")
    if RATE != 0.05:
        bad.append("rate")
    return {"ok": not bad, "reject": bad}


def reject_docker(path: str) -> bool:
    return "docker.sock" in path.lower() or "/var/run/docker" in path.lower()


def probe_watts() -> dict:
    """Probe local watts. Never boots UE. Never downloads. Seals on watts value.
    Gate remains false regardless of conditions.
    """
    result = {
        "probed": False,
        "watts": None,
        "mint": MINT,
        "socket_opened": False,
        "downloaded": False,
        "ue_booted": False,
        "watts_seal": None,
        "rejected": None,
        "seal": SEAL_TAG,
        "note": "UE5 launch gate local watts seal; stays false; no UE boot; never downloads",
    }
    try:
        raw = os.environ.get("JUNIOR_WATTS", "0")
        w = max(0, int(raw))
        result["probed"] = True
        result["watts"] = w
        material = f"watts|{w}|{SEAL_TAG}|no-ue-boot".encode() + PACK
        result["watts_seal"] = hashlib.sha256(material).hexdigest()[:16]
    except Exception as e:
        result["rejected"] = f"probe_error:{type(e).__name__}"
    return result


def launch_allowed(env_ue5: str | None = None, w: int | None = None) -> bool:
    """Conditions only. Never sets launch true."""
    if env_ue5 is None:
        env_ue5 = os.environ.get("JUNIOR_UE5", "")
    if w is None:
        w = probe_watts().get("watts") or 0
    return env_ue5 == "1" and w >= WATTS_MIN


def gate() -> dict:
    """Gate state. Launch hard-false. Conditions evaluated only."""
    ac = anticon()
    probe = probe_watts()
    allowed = launch_allowed()
    launch = False  # stays false
    tip = None
    if ac["ok"] and probe.get("probed"):
        body = f"ue5-gate|{RATE}|{POOL}|{allowed}".encode() + PACK
        tip = hashlib.sha256(body).hexdigest()[:16]
    return {
        "ok": ac["ok"] and not launch and probe.get("probed", False),
        "launch": launch,
        "allowed_by_conditions": allowed,
        "ue5_env": os.environ.get("JUNIOR_UE5") == "1",
        "watts": probe.get("watts"),
        "watts_min": WATTS_MIN,
        "default_surface": "FrameForge2D",
        "os_route_launch": False,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "anticon": ac,
        "probe": probe,
        "tip": tip,
        "note": "UE5 launch gate stays false; no UE boot; local watts seal; additive 20261230_1328",
    }


def close(prev: str, text: str) -> str:
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    g = gate()
    return {
        "ok": ac["ok"] and g.get("ok") and not g.get("launch"),
        "item": ITEM,
        "source": SOURCE,
        "named": "UE5 launch gate that stays false (local watts seal 20261230_1328)",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "probe_only": PROBE_ONLY,
        "never_download": NEVER_DOWNLOAD,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "gate": g,
        "note": "UE5 launch gate stays false; path held; no poll; no model; no UE; additive 20261230_1328",
    }


def selftest() -> int:
    """Run checks. Exit 0 on pass. No UE boot. No downloads."""
    errors = []
    ac = anticon()
    if not ac["ok"]:
        errors.append(f"anticon failed: {ac['reject']}")
    if RATE != 0.05:
        errors.append("rate not 0.05")
    if POOL != "held":
        errors.append("pool not held")
    if MINT is not False or SOCKET is not False or MODEL_PULL is not False or UE5_LAUNCH is not False:
        errors.append("flags not false")
    if not PROBE_ONLY or not NEVER_DOWNLOAD:
        errors.append("probe flags not true")

    # Probe
    r = probe_watts()
    if not r["probed"] or r["socket_opened"] or r["downloaded"] or r["ue_booted"] or r["mint"]:
        errors.append(f"probe failed: {r}")
    if not r.get("watts_seal") or len(r["watts_seal"]) != 16:
        errors.append(f"watts seal missing: {r}")
    if r.get("seal") != SEAL_TAG:
        errors.append("wrong seal tag")

    # docker reject
    if not reject_docker("/var/run/docker.sock"):
        errors.append("docker.sock not rejected")

    # Stability
    r1 = probe_watts()
    r2 = probe_watts()
    if r1["watts_seal"] != r2["watts_seal"]:
        errors.append("watts_seal not stable")

    # Gate stays false under all conditions
    old_ue5 = os.environ.pop("JUNIOR_UE5", None)
    old_w = os.environ.pop("JUNIOR_WATTS", None)
    try:
        g0 = gate()
        if g0["launch"] or g0["allowed_by_conditions"] or not g0["ok"]:
            errors.append(f"default not false: {g0}")

        os.environ["JUNIOR_UE5"] = "1"
        os.environ["JUNIOR_WATTS"] = "100"
        g1 = gate()
        if g1["launch"] or not g1["allowed_by_conditions"] or not g1["ok"]:
            errors.append(f"conditions met but launch not forced false: {g1}")

        os.environ["JUNIOR_WATTS"] = "10"
        g2 = gate()
        if g2["launch"] or g2["allowed_by_conditions"]:
            errors.append("env only not rejected")

        os.environ.pop("JUNIOR_UE5", None)
        os.environ["JUNIOR_WATTS"] = "200"
        g3 = gate()
        if g3["launch"] or g3["allowed_by_conditions"]:
            errors.append("watts only not rejected")
    finally:
        if old_ue5 is not None:
            os.environ["JUNIOR_UE5"] = old_ue5
        else:
            os.environ.pop("JUNIOR_UE5", None)
        if old_w is not None:
            os.environ["JUNIOR_WATTS"] = old_w
        else:
            os.environ.pop("JUNIOR_WATTS", None)

    # Tip
    out = advance()
    if not out["ok"] or not out["tip"]:
        errors.append("advance tip failed")

    if errors:
        print(json.dumps({"selftest": "FAIL", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "selftest": "PASS",
        "checks": 7,
        "rate": RATE,
        "socket": False,
        "mint": False,
        "never_download": True,
        "probe_only": True,
        "pool": POOL,
        "seal": SEAL_TAG,
        "launch": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UE5 launch gate that stays false (local watts seal 20261230_1328)"
    )
    parser.add_argument("--selftest", action="store_true", help="Run self-test and exit")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(selftest())
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
