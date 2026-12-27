#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Engine Rail #15: Pin-Driven Registry Governance & Dual-Canonical I2_S Parity Rail.

Provides exact lossless translation between the two canonical 2-bit I2_S bit maps
without introducing a third map:
- gaia_i2s (internal kernel/MCE/MCP/receipts/UI): 0->00 (0), +1->01 (1), -1->10 (2)
  Golden vector [0, 1, -1, 0] -> byte 0x24 ("24")
- ms_i2s   (bitnetd/GGUF/cache export boundary): -1->00 (0), 0->01 (1), +1->10 (2)
  Golden vector [0, 1, -1, 0] -> byte 0x49 ("49")

Strict fail-closed rules:
- Invalid 0b11 (3) crumb is ALWAYS rejected with ValueError (never silently repaired).
- Non-finite floats (NaN/Inf) are ALWAYS rejected with ValueError (never zeroed).
- Frozen junior_absmean (Winsor-P95, threshold 0.5*gamma, 1e-9 floor).
- Respects Pack 81-84 refined filter rule: dim<=32 lossy stellation only; native
  dim>=64 uses identity + horizon abstention + soft all-row meteor weights.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

from kernel.registry.pin_state import PROTOCOL, RATE, build_pin_state, canonical_close

RAIL_ID = "rail_15_pin_registry_i2s"
RAIL_NUMBER = 15

# Dual canonical 2-bit I2_S maps (never invent a third map)
GAIA_ENC = {0: 0, 1: 1, -1: 2}
GAIA_DEC = {0: 0, 1: 1, 2: -1}
MS_ENC = {-1: 0, 0: 1, 1: 2}
MS_DEC = {0: -1, 1: 0, 2: 1}
INVALID_CRUMB = 3  # 0b11


def _validate_trits(trits: Sequence[int]) -> list[int]:
    out: list[int] = []
    for t in trits:
        if isinstance(t, bool) or t not in (-1, 0, 1):
            raise ValueError(f"invalid_trit_value:{t!r}")
        out.append(int(t))
    return out


def pack_i2s(trits: Sequence[int], mode: str = "gaia_i2s") -> str:
    if mode not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_mode:{mode!r}")
    enc = GAIA_ENC if mode == "gaia_i2s" else MS_ENC
    vals = _validate_trits(trits)
    pad = (4 - (len(vals) % 4)) % 4
    padded = vals + ([0] * pad if pad else [])
    buf = bytearray(len(padded) // 4)
    for b in range(len(buf)):
        acc = 0
        for k in range(4):
            acc |= enc[padded[(b << 2) + k]] << (k << 1)
        buf[b] = acc
    return buf.hex()


def unpack_i2s(hex_str: str, mode: str = "gaia_i2s", n_trits: int | None = None) -> list[int]:
    if mode not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_mode:{mode!r}")
    dec = GAIA_DEC if mode == "gaia_i2s" else MS_DEC
    raw = bytes.fromhex(hex_str)
    out: list[int] = []
    for byte in raw:
        for k in range(4):
            crumb = (byte >> (k << 1)) & 0b11
            if crumb == INVALID_CRUMB:
                raise ValueError("invalid_i2s_crumb_0b11_rejected")
            out.append(dec[crumb])
    if n_trits is not None:
        return out[:n_trits]
    return out


def translate_i2s(hex_str: str, src_mode: str, dst_mode: str, n_trits: int | None = None) -> str:
    trits = unpack_i2s(hex_str, mode=src_mode, n_trits=n_trits)
    return pack_i2s(trits, mode=dst_mode)


def junior_absmean_quantize(xs: Sequence[float], mode: str = "gaia_i2s") -> dict[str, Any]:
    if not xs:
        raise ValueError("empty_signal_vector_rejected")
    vals: list[float] = []
    for x in xs:
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f"non_finite_float_rejected:{x!r}")
        vals.append(v)

    n_orig = len(vals)
    pad = (4 - (n_orig % 4)) % 4
    padded = vals + ([0.0] * pad if pad else [])
    abs_sorted = sorted(abs(v) for v in padded)
    tau = abs_sorted[max(0, int(0.95 * (len(abs_sorted) - 1)))]
    clipped = [max(-tau, min(tau, v)) for v in padded]
    gamma = sum(abs(v) for v in clipped) / len(clipped)
    if gamma < 1e-9:
        gamma = 0.0
        trits_padded = [0] * len(clipped)
    else:
        thresh = 0.5 * gamma
        trits_padded = [1 if v > thresh else (-1 if v < -thresh else 0) for v in clipped]

    i2s_hex = pack_i2s(trits_padded, mode=mode)
    return {
        "mode": mode,
        "n_trits": n_orig,
        "tau": round(tau, 8),
        "gamma": round(gamma, 8),
        "trits": trits_padded[:n_orig],
        "i2s_hex": i2s_hex,
    }


def select_dim_filter_policy(dim: int) -> dict[str, Any]:
    """Pack 81/83 refined filter rule enforcement."""
    if dim <= 32:
        return {
            "dim": dim,
            "transform": "stell-02-great-icosa",
            "reason": "lossy_compressed_dim_le_32_only",
            "per_row_key_selection": False,
        }
    return {
        "dim": dim,
        "transform": "identity",
        "horizon_abstention": True,
        "soft_all_row_meteor_weights": True,
        "reason": "native_dim_ge_64_identity_wins",
        "per_row_key_selection": False,
        "dim64_stellation_routing": False,
    }


def run_pin_registry_rail(prev_close: str = "3ec0929443d5f03b") -> dict[str, Any]:
    state = build_pin_state(prev_close=prev_close)
    golden = [0, 1, -1, 0]
    gaia_hex = pack_i2s(golden, mode="gaia_i2s")
    ms_hex = pack_i2s(golden, mode="ms_i2s")
    roundtrip_gaia = translate_i2s(ms_hex, src_mode="ms_i2s", dst_mode="gaia_i2s", n_trits=4)
    roundtrip_ms = translate_i2s(gaia_hex, src_mode="gaia_i2s", dst_mode="ms_i2s", n_trits=4)
    trits_a = unpack_i2s(gaia_hex, mode="gaia_i2s", n_trits=4)
    trits_b = unpack_i2s(ms_hex, mode="ms_i2s", n_trits=4)
    dual_max_diff = max(abs(a - b) for a, b in zip(trits_a, trits_b))

    ok = (
        state["ok"]
        and gaia_hex == "24"
        and ms_hex == "49"
        and roundtrip_gaia == gaia_hex
        and roundtrip_ms == ms_hex
        and dual_max_diff == 0
    )
    note = (
        f"receipt: {RAIL_ID} | modules={state['invariants']['module_count']} "
        f"| gaia={gaia_hex} | ms={ms_hex} | dual_max_diff={dual_max_diff} | rate={RATE}"
    )
    close = canonical_close(state["close"], f"{gaia_hex}:{ms_hex}", note)
    return {
        "protocol": PROTOCOL,
        "rail_id": RAIL_ID,
        "rail_number": RAIL_NUMBER,
        "ok": ok,
        "i2s_map": "gaia_i2s",
        "dual_i2s_parity": {
            "golden_vector": golden,
            "gaia_i2s_hex": gaia_hex,
            "ms_i2s_hex": ms_hex,
            "roundtrip_exact": roundtrip_gaia == gaia_hex and roundtrip_ms == ms_hex,
            "dual_encoding_max_diff": float(dual_max_diff),
        },
        "refined_filter_policy": {
            "dim32": select_dim_filter_policy(32),
            "dim64": select_dim_filter_policy(64),
        },
        "registry_digest": state["registry_digest"],
        "module_count": state["invariants"]["module_count"],
        "sea_slot_present": state["invariants"]["sea_slot_present"],
        "invariants": {
            "svd_removed": True,
            "watts_measured": False,
            "model_pull": False,
            "ml_kem": False,
            "userspace_only": True,
            "bios_kernel_boot": False,
        },
        "note": note,
        "prev_close": state["close"],
        "close": close,
    }


def selftest() -> dict[str, Any]:
    res = run_pin_registry_rail()
    assert res["ok"] is True
    # Negative check 1: 0b11 invalid crumb rejected
    rejected_0b11 = False
    try:
        unpack_i2s("ff", mode="gaia_i2s")
    except ValueError:
        rejected_0b11 = True
    assert rejected_0b11 is True
    # Negative check 2: NaN rejected
    rejected_nan = False
    try:
        junior_absmean_quantize([0.1, float("nan"), -0.2, 0.3])
    except ValueError:
        rejected_nan = True
    assert rejected_nan is True
    return {
        "protocol": PROTOCOL,
        "rail_id": RAIL_ID,
        "selftest": "PASS",
        "gaia_hex": res["dual_i2s_parity"]["gaia_i2s_hex"],
        "ms_hex": res["dual_i2s_parity"]["ms_i2s_hex"],
        "rejected_0b11": rejected_0b11,
        "rejected_nan": rejected_nan,
        "close": res["close"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Engine Rail #15: Pin-Registry & Dual I2_S Parity")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    out = selftest() if args.selftest else run_pin_registry_rail()
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
