#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Thin read-only Land/Sea/Trit placement envelope for JuniorHome.

Matches goldend compute_envelope placement without duplicating C kernels or
inventing benchmark numbers:
- L0 (stdlib I2_S, CPU) required for land + sea + home
- L1 (numpy, CPU) optional for land + sea
- trit_inference L3 (C11/NEON goldend_trit) owned by goldend
- Python stays reference; bench/landsea/kernel_c is optional parity accelerator only
- All capability/mutation/download flags false; no SVD; watts unmeasured; no M4 claims
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from typing import Any, Dict

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"

REFERENCE_IMPL = "python"
C_KERNEL_ROLE = "optional_parity_accelerator"
C_KERNEL_OWNER = "goldend"

LAYERS: Dict[str, Dict[str, Any]] = {
    "L0": {"impl": "stdlib I2_S", "always": True, "bound": "cpu"},
    "L1": {"impl": "numpy", "optional": True, "bound": "cpu"},
    "L2": {"impl": "mlx", "optional": True, "bound": "apple_silicon"},
    "L3": {"impl": "C11/NEON goldend_trit", "optional": True, "bound": "cpu_neon", "owner": "goldend"},
}

PLACEMENT: Dict[str, Dict[str, Any]] = {
    "land": {
        "default": "L0",
        "required": "L0",
        "optional": ["L1"],
        "c_kernel": False,
        "why": "kinematics, fine on CPU Python",
    },
    "sea": {
        "default": "L0",
        "required": "L0",
        "optional": ["L1"],
        "c_kernel": False,
        "registry_slot": False,
        "why": "hydro is heavier; still CPU, not a GPU path",
    },
    "trit_inference": {
        "default": "L0",
        "required": "L0",
        "optional": ["L3"],
        "c_kernel": True,
        "owner": "goldend",
        "why": "C kernel lives in goldend",
    },
    "home": {
        "default": "L0",
        "required": "L0",
        "optional": [],
        "c_kernel": False,
        "why": "session, not a kernel",
    },
}

FLAGS: Dict[str, bool] = {
    "mint": False,
    "socket": False,
    "fetch": False,
    "model_pull": False,
    "ue5_launch": False,
    "ml_kem": False,
    "use_svd": False,
    "hid_on_equity": False,
    "watts_measured": False,
    "home_is_linux_kernel_tree": False,
    "sea_registry_slot": False,
    "land_is_c_kernel": False,
    "sea_is_c_kernel": False,
    "bench_claimed": False,
    "m4_claimed": False,
}


def probe() -> Dict[str, bool]:
    """Read-only probe of which compute layers are importable on this host."""
    present: Dict[str, bool] = {"L0": True, "L1": False, "L2": False, "L3": False}
    try:
        import numpy  # noqa: F401
        present["L1"] = True
    except Exception:
        pass
    try:
        import mlx.core  # noqa: F401
        present["L2"] = True
    except Exception:
        pass
    try:
        from goldend import trit_native  # type: ignore[import-not-found]
        present["L3"] = bool(getattr(trit_native, "available", lambda: False)())
    except Exception:
        present["L3"] = False
    return present


def place(domain: str, present: Dict[str, bool] | None = None) -> Dict[str, Any]:
    """Resolve layer placement for one domain (accepts goldend alias 'trit_infer')."""
    key = "trit_inference" if domain == "trit_infer" else domain
    spec = PLACEMENT.get(key)
    if spec is None:
        raise KeyError(domain)
    have = dict(present) if present is not None else probe()
    chosen = spec["default"]
    for opt in spec["optional"]:
        if have.get(opt):
            chosen = opt
            break
    row: Dict[str, Any] = {
        "domain": key,
        "chosen": chosen,
        "default": spec["default"],
        "required": spec["required"],
        "optional": list(spec["optional"]),
        "present": have,
        "c_kernel": bool(spec["c_kernel"] and chosen == "L3"),
        "bound": LAYERS[chosen]["bound"],
        "why": spec["why"],
        "bench_claimed": False,
    }
    if "owner" in spec:
        row["owner"] = spec["owner"]
    if "registry_slot" in spec:
        row["registry_slot"] = spec["registry_slot"]
    return row


def build_placement_envelope() -> Dict[str, Any]:
    """Return the read-only Land/Sea/Trit placement report aligned with goldend compute_envelope."""
    have = probe()
    rows = {d: place(d, present=have) for d in PLACEMENT}
    note = "bench/landsea/envelope L0-L3 placement land+sea+trit_inference goldend_owned no_svd no_bench"
    close = hashlib.sha256(f"{PROTOCOL}|{RATE}|{note}".encode("utf-8")).hexdigest()[:16]
    return {
        "ok": True,
        "read_only": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "reference_impl": REFERENCE_IMPL,
        "c_kernel_role": C_KERNEL_ROLE,
        "c_kernel_owner": C_KERNEL_OWNER,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "home_is_linux_kernel_tree": False,
        "sea_registry_slot": False,
        "model_pull": False,
        "watts_measured": False,
        "hid_on_equity": False,
        "use_svd": False,
        "no_svd": True,
        "flags": dict(FLAGS),
        "flags_all_false": all(v is False for v in FLAGS.values()),
        "layers": LAYERS,
        "placement": rows,
        "land_cpu_bound": rows["land"]["bound"].startswith("cpu"),
        "sea_cpu_bound": rows["sea"]["bound"].startswith("cpu"),
        "scaling_bounds": "derived-or-unmeasured",
        "note": note,
        "close": close,
    }


def run() -> Dict[str, Any]:
    """Alias matching goldend.compute_envelope.run()."""
    return build_placement_envelope()


def selftest() -> Dict[str, Any]:
    row = build_placement_envelope()
    assert row["ok"] is True
    assert row["read_only"] is True
    assert row["protocol"] == "goldend-osai-omega/1"
    assert row["rate"] == 0.05
    assert row["bind"] == "127.0.0.1"
    assert row["reference_impl"] == "python"
    assert row["c_kernel_role"] == "optional_parity_accelerator"
    assert row["c_kernel_owner"] == "goldend"
    assert row["no_svd"] is True
    assert row["use_svd"] is False
    assert row["flags_all_false"] is True
    assert all(v is False for v in row["flags"].values())
    assert row["placement"]["land"]["required"] == "L0"
    assert row["placement"]["land"]["c_kernel"] is False
    assert row["placement"]["sea"]["required"] == "L0"
    assert "L1" in row["placement"]["sea"]["optional"]
    assert row["placement"]["sea"]["c_kernel"] is False
    assert row["placement"]["sea"]["registry_slot"] is False
    assert row["placement"]["trit_inference"]["default"] == "L0"
    assert "L3" in row["placement"]["trit_inference"]["optional"]
    assert row["placement"]["trit_inference"]["owner"] == "goldend"
    assert row["placement"]["home"]["c_kernel"] is False
    assert row["land_cpu_bound"] is True
    assert row["sea_cpu_bound"] is True
    return {"ok": True, "selftest": "PASS", "close": row["close"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Land/Sea/Trit placement envelope.")
    parser.add_argument("--selftest", action="store_true", help="Run read-only placement invariants selftest.")
    args = parser.parse_args(argv)
    out = selftest() if args.selftest else build_placement_envelope()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
