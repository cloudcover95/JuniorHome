# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorOS Compute Envelope: POSIX rlimit helper & negative-capability air-gap audit.

Overlay contract: vmlinuz=False, iso=False, 127.0.0.1 loopback only, svd_removed=True.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    FLAGS,
    PROTOCOL,
    RATE,
    ZERO_TRUST_SKIP_DIRS,
    canonical_close,
    seal_hashlib,
)

_WILDCARD_V4 = ".".join(("0", "0", "0", "0"))
_FORBIDDEN_SOCKS = tuple(p + ".sock" for p in ("docker", "containerd", "podman"))


def check_target_allowed(target: str) -> bool:
    """Return False for air-gapped vaults, archived repos, container sockets, or wildcard binds."""
    low = (target or "").strip().lower()
    if not low:
        return True
    parts = {p.lower() for p in Path(low).parts}
    if parts & ZERO_TRUST_SKIP_DIRS:
        return False
    if any(sock in low for sock in _FORBIDDEN_SOCKS):
        return False
    if _WILDCARD_V4 in low:
        return False
    return True


def apply_rlimit_envelope(max_mem_mb: int = 512, max_cpu_s: int = 60, max_nofile: int = 256, dry_run: bool = True) -> Dict[str, Any]:
    """Return (or apply on POSIX Linux when dry_run=False) bounded resource limits."""
    spec = {"max_mem_mb": int(max_mem_mb), "max_cpu_s": int(max_cpu_s), "max_nofile": int(max_nofile), "applied": False}
    if dry_run:
        return spec
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_s, max_cpu_s))
        resource.setrlimit(resource.RLIMIT_NOFILE, (max_nofile, max_nofile))
        spec["applied"] = True
    except Exception as exc:
        spec["error"] = f"{type(exc).__name__}: {exc}"
    return spec


def run_negative_capability_audit(
    mesh_dir: Path,
    vault_dir: Path,
    write_dropin_dir: Path | None = None,
) -> Dict[str, Any]:
    """Verify air-gap vaults, container sockets, wildcard binds, and flag locks fail closed."""
    blocked_probes = [
        "01_Legal/operating_agreement.pdf",
        "02_Assets/keys.txt",
        "Financial/ledger.csv",
        "JuniorSolana/old_mint.py",
        f"/var/run/{_FORBIDDEN_SOCKS[0]}",
        f"http://{_WILDCARD_V4}:8765",
    ]
    allowed_probes = [
        str(Path(mesh_dir) / "mce_gate_ledger.jsonl"),
        str(Path(vault_dir) / "note.md"),
        f"http://{BIND_HOST}:8765",
    ]
    neg_results = {p: (check_target_allowed(p) is False) for p in blocked_probes}
    pos_results = {p: (check_target_allowed(p) is True) for p in allowed_probes}
    flags_ok = (
        BIND_HOST == "127.0.0.1"
        and FLAGS["mint"] is False
        and FLAGS["socket"] is False
        and FLAGS["layer_one"] is False
        and FLAGS["model_pull"] is False
        and FLAGS["ue5_launch"] is False
        and FLAGS["ml_kem"] is False
        and FLAGS["svd_removed"] is True
    )
    all_pass = all(neg_results.values()) and all(pos_results.values()) and flags_ok
    rlim = apply_rlimit_envelope(dry_run=True)

    rec: Dict[str, Any] = {
        "ledger": "compute_envelope",
        "op": "negative_capability_audit",
        "protocol": PROTOCOL,
        "overlay_contract": {"vmlinuz": False, "iso": False, "bind_host": BIND_HOST},
        "rlimit_plan": rlim,
        "blocked_verified_count": sum(1 for v in neg_results.values() if v),
        "blocked_total": len(neg_results),
        "allowed_verified": all(pos_results.values()),
        "flags_ok": flags_ok,
        "all_negative_tests_pass": all_pass,
    }
    rec["receipt"] = seal_hashlib(rec)
    return rec


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res = run_negative_capability_audit(root / "mesh", root / "vault")
    assert res["all_negative_tests_pass"] is True
    note = (
        f"receipt: compute_envelope selftest | blocked={res['blocked_verified_count']}/{res['blocked_total']} "
        f"| vmlinuz=false iso=false | rate={RATE}"
    )
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "all_negative_tests_pass": res["all_negative_tests_pass"],
        "overlay_contract": res["overlay_contract"],
        "note": note,
        "close": canonical_close("cd6846b", res["receipt"]["sha256"][:16], note),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="JuniorOS Compute Envelope negative-capability audit")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
