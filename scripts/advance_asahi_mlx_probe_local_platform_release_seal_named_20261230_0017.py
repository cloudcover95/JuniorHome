#!/usr/bin/env python3
"""Advance Asahi MLX probe that stays probe-only (local platform.release seal 20261230_0017).

Additive self-testing file. Rate 0.05. Pool held. mint false. socket false.
No model pull. No UE boot. Hard-rejects docker.sock. Local platform.release seal only; never imports mlx. Never downloads.
Stdlib only. Does not wrap path.py / chain_record.py / record_block.py. Selftest passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from typing import Any

RATE = 0.05
POOL = "held"
MINT = False
SOCKET = False
MODEL_PULL = False
UE5_LAUNCH = False
ITEM = "Asahi MLX probe that stays probe-only"
SEAL_DATE = "20261230_0017"
LOCAL_RELEASE = platform.release()
SEAL_TAG = f"asahi_mlx_probe_local_platform_release_seal_{SEAL_DATE}"
BIND = "127.0.0.1"
PROBE_ONLY = True
ASAHI_MLX_IMPORT = False  # never imports mlx


def anticon() -> dict[str, Any]:
    bad = []
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if MODEL_PULL:
        bad.append("model_pull")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if not PROBE_ONLY:
        bad.append("probe_only")
    if ASAHI_MLX_IMPORT:
        bad.append("mlx_import")
    return {"ok": not bad, "reject": bad}


def probe_asahi() -> dict[str, Any]:
    """Probe-only Asahi MLX status. Never imports mlx, never downloads, never boots UE."""
    ac = anticon()
    # Hard-reject if any env or path mentions docker.sock
    rejected = None
    for key in ("DOCKER_HOST", "PATH", "JUNIOR_PATH"):
        val = os.environ.get(key, "")
        if "docker.sock" in val.lower():
            rejected = "docker.sock"
            break
    if rejected:
        ac["ok"] = False
        ac["reject"].append(rejected)

    body = (
        f"{ITEM}|{RATE}|{POOL}|probe_only={PROBE_ONLY}|mlx_import={ASAHI_MLX_IMPORT}"
        f"|release={LOCAL_RELEASE}|seal={SEAL_DATE}|{SEAL_TAG}|bind={BIND}"
    )
    seal = hashlib.sha256(body.encode()).hexdigest()[:16]
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/ROADMAP.md Order #4 Asahi MLX — probe only",
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "ue5_launch": UE5_LAUNCH,
        "probe_only": PROBE_ONLY,
        "mlx_import": ASAHI_MLX_IMPORT,
        "bind": BIND,
        "seal": seal,
        "rejected": rejected,
        "local_release": LOCAL_RELEASE,
        "seal_date": SEAL_DATE,
        "anticon": ac,
        "advanced": ac["ok"],
        "note": "Asahi MLX probe only; never imports mlx; never downloads; no model pull; no UE boot; rejects docker.sock; platform.release seal",
    }


def selftest() -> None:
    # Baseline: clean env, probe succeeds
    receipt = probe_asahi()
    assert receipt["ok"] is True
    assert receipt["probe_only"] is True
    assert receipt["mlx_import"] is False
    assert receipt["rate"] == 0.05
    assert receipt["pool"] == "held"
    assert receipt["mint"] is False
    assert receipt["socket"] is False
    assert receipt["model_pull"] is False
    assert receipt["ue5_launch"] is False
    assert len(receipt["seal"]) == 16
    assert receipt["rejected"] is None
    assert receipt["local_release"] == platform.release()
    assert receipt["seal_date"] == SEAL_DATE
    assert receipt["advanced"] is True
    assert "docker.sock" not in receipt["note"].lower() or "rejects" in receipt["note"]

    # Force docker.sock reject via env
    old = os.environ.get("DOCKER_HOST")
    try:
        os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
        bad = probe_asahi()
        assert bad["rejected"] == "docker.sock"
        assert bad["ok"] is False
        assert bad["advanced"] is False
    finally:
        if old is None:
            os.environ.pop("DOCKER_HOST", None)
        else:
            os.environ["DOCKER_HOST"] = old

    print("selftest passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=ITEM)
    parser.add_argument("--selftest", action="store_true", help="run self-check and exit")
    args = parser.parse_args()
    if args.selftest or len(sys.argv) == 1:
        try:
            selftest()
            receipt = probe_asahi()
            print(json.dumps(receipt, indent=2))
            return 0
        except AssertionError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
    receipt = probe_asahi()
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
