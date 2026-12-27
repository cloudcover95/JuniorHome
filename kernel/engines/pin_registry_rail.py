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



# ---------------------------------------------------------------------------
# Pack 87 base243 lossless ternary codec (5 trits/byte, 3**5 = 243) + manifest pin
# ---------------------------------------------------------------------------
# Digit map (same as web3node/trit5.py): 0 -> 0, +1 -> 1, -1 -> 2.
# byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4, little-endian in trit order.
# Valid bytes are strictly 0..242; 243..255 are non-canonical and ALWAYS rejected.
# A partial trailing group is zero-padded; the exact trit count is carried by the
# caller (n_trits) or, for the self-describing frame, by a 2-byte little-endian
# length prefix (same framing as web3node/trit5.py).

BASE243_TRITS_PER_BYTE = 5
BASE243_LIMIT = 243  # 3**5
BASE243_THEORETICAL_BPW = 8.0 / 5.0  # 1.6000
BASE243_DIGIT_ENC = {0: 0, 1: 1, -1: 2}
BASE243_DIGIT_DEC = {0: 0, 1: 1, 2: -1}


def pack_base243(trits: Sequence[int]) -> bytes:
    """Pack ternary values {-1, 0, +1} losslessly at 5 trits per byte."""
    vals = _validate_trits(trits)
    out = bytearray()
    for i in range(0, len(vals), BASE243_TRITS_PER_BYTE):
        acc = 0
        power = 1
        for d in vals[i : i + BASE243_TRITS_PER_BYTE]:
            acc += BASE243_DIGIT_ENC[d] * power
            power *= 3
        out.append(acc)
    return bytes(out)


def unpack_base243(data: bytes, n_trits: int | None = None) -> list[int]:
    """Unpack base243 bytes; any byte >= 243 is rejected (fail-closed)."""
    if isinstance(data, str):
        raw = bytes.fromhex(data)
    else:
        raw = bytes(data)
    groups = (len(raw) * BASE243_TRITS_PER_BYTE) if n_trits is None else int(n_trits)
    if groups < 0:
        raise ValueError("negative_n_trits_rejected")
    expected_bytes = (groups + BASE243_TRITS_PER_BYTE - 1) // BASE243_TRITS_PER_BYTE
    if n_trits is not None and expected_bytes != len(raw):
        raise ValueError(f"base243_length_mismatch:bytes={len(raw)}!=expected={expected_bytes}")
    out: list[int] = []
    for idx, byte in enumerate(raw):
        if byte >= BASE243_LIMIT:
            raise ValueError(f"base243_byte_out_of_range_rejected:{byte}@{idx}")
        b = byte
        for _ in range(BASE243_TRITS_PER_BYTE):
            out.append(BASE243_DIGIT_DEC[b % 3])
            b //= 3
    if n_trits is not None:
        return out[:n_trits]
    return out


def pack_base243_frame(trits: Sequence[int]) -> bytes:
    """Self-describing frame: 2-byte little-endian trit count + base243 payload."""
    vals = _validate_trits(trits)
    if len(vals) > 0xFFFF:
        raise ValueError("base243_frame_length_exceeds_u16")
    n = len(vals)
    return bytes([n & 0xFF, (n >> 8) & 0xFF]) + pack_base243(vals)


def unpack_base243_frame(frame: bytes) -> list[int]:
    raw = bytes.fromhex(frame) if isinstance(frame, str) else bytes(frame)
    if len(raw) < 2:
        raise ValueError("base243_frame_too_short")
    n = raw[0] | (raw[1] << 8)
    return unpack_base243(raw[2:], n_trits=n)


def base243_bpw(n_trits: int, framed: bool = False) -> float:
    """Bits per trit actually used by the base243 layout for n_trits."""
    if n_trits <= 0:
        raise ValueError("n_trits_must_be_positive")
    nbytes = (n_trits + BASE243_TRITS_PER_BYTE - 1) // BASE243_TRITS_PER_BYTE
    if framed:
        nbytes += 2
    return (8.0 * nbytes) / n_trits


def base243_roundtrip_check() -> dict[str, Any]:
    """Deterministic exhaustive + patterned lossless roundtrip self-check."""
    # Exhaustive: every 5-trit combination (all 243 canonical bytes).
    exhaustive_ok = True
    for value in range(BASE243_LIMIT):
        digits = []
        v = value
        for _ in range(5):
            digits.append(BASE243_DIGIT_DEC[v % 3])
            v //= 3
        packed = pack_base243(digits)
        if packed != bytes([value]) or unpack_base243(packed, n_trits=5) != digits:
            exhaustive_ok = False
            break
    # Patterned vectors of non-multiple-of-5 lengths, framed and unframed.
    lengths = (0, 1, 2, 3, 4, 5, 6, 7, 13, 64, 353, 1000)
    pattern_ok = True
    for n in lengths:
        vec = [((i * 7 + n) % 3) - 1 for i in range(n)]
        if unpack_base243(pack_base243(vec), n_trits=n) != vec:
            pattern_ok = False
        if unpack_base243_frame(pack_base243_frame(vec)) != vec:
            pattern_ok = False
    rejected = []
    for bad in range(BASE243_LIMIT, 256):
        try:
            unpack_base243(bytes([0, bad]), n_trits=10)
        except ValueError:
            rejected.append(bad)
    invalid_trit_rejected = False
    try:
        pack_base243([0, 2, -1])
    except ValueError:
        invalid_trit_rejected = True
    return {
        "codec": "base243",
        "trits_per_byte": BASE243_TRITS_PER_BYTE,
        "valid_byte_range": [0, BASE243_LIMIT - 1],
        "exhaustive_243_bytes_roundtrip_exact": exhaustive_ok,
        "pattern_lengths_checked": list(lengths),
        "pattern_roundtrip_exact": pattern_ok,
        "roundtrip_exact": exhaustive_ok and pattern_ok,
        "rejected_noncanonical_bytes": rejected,
        "noncanonical_243_255_all_rejected": rejected == list(range(BASE243_LIMIT, 256)),
        "invalid_trit_rejected": invalid_trit_rejected,
        "theoretical_bpw": round(BASE243_THEORETICAL_BPW, 4),
    }


def check_pack87_manifest(ref: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministic manifest-pin check against PACK87_MANIFEST_REF."""
    from kernel.registry.pin_state import PACK87_MANIFEST_REF

    pinned = dict(PACK87_MANIFEST_REF)
    candidate = dict(pinned if ref is None else ref)
    mismatches = sorted(k for k in set(pinned) | set(candidate) if pinned.get(k) != candidate.get(k))
    codec = base243_roundtrip_check()
    layout_ok = pinned.get("trit_layout_format") == "base243"
    bpw_ref = float(pinned.get("actual_bpw", 0.0))
    ok = (
        not mismatches
        and layout_ok
        and codec["roundtrip_exact"]
        and codec["noncanonical_243_255_all_rejected"]
        and pinned.get("roundtrip_exact") is True
        and pinned.get("svd_removed") is True
    )
    return {
        "ok": ok,
        "pinned_close": pinned["close"],
        "pinned_prev_close": pinned["prev_close"],
        "pinned_pack_sha256": pinned["pack_sha256"],
        "pinned_files": int(pinned["files"]),
        "trit_layout_format": pinned.get("trit_layout_format"),
        "i2s_mode": pinned.get("i2s_mode"),
        "manifest_matches_pin": not mismatches,
        "mismatched_fields": mismatches,
        "theoretical_bpw": round(BASE243_THEORETICAL_BPW, 4),
        "manifest_actual_bpw": bpw_ref,
        "bpw_overhead_vs_theoretical": round(bpw_ref - BASE243_THEORETICAL_BPW, 4),
        "base243_roundtrip": codec,
        "manifest_roundtrip_exact": pinned.get("roundtrip_exact"),
        "svd_removed": pinned.get("svd_removed"),
    }


def build_pin_registry_control_status() -> dict[str, Any]:
    """Read-only control-plane status shared by MCP, telemetry, compute_env and desktop.

    Exposes the live 25-slot pin_state, the Pack 87 manifest pin + base243 lossless
    roundtrip self-check, Engine Rail #15 dual I2_S parity (24/49), and the 6-runtime
    rail_dispatcher thermal-shedding probe (nominal vs >= 85.0 C).
    """
    from kernel.harness import rail_dispatcher
    from kernel.registry.pin_state import (
        BIND_HOST,
        CANONICAL_RUNTIMES,
        PACK87_MANIFEST_REF,
        UNMEASURED_CLAIMS,
        build_pin_state,
        stable_digest16,
    )

    state = build_pin_state()
    rail = run_pin_registry_rail()
    pack87 = check_pack87_manifest()
    nominal = rail_dispatcher.dispatch_rails(thermal_c=55.0)
    hot = rail_dispatcher.dispatch_rails(thermal_c=rail_dispatcher.THERMAL_SHED_C)
    at_threshold = rail_dispatcher.dispatch_rails(thermal_c=84.9)

    def _harness_view(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "thermal_c": d["thermal_c"],
            "thermal_shedding_active": d["thermal_shedding_active"],
            "admitted_count": d["admitted_count"],
            "shed_count": d["shed_count"],
            "admitted_rail_ids": [r["rail_id"] for r in d["admitted_rails"]],
            "shed_rail_ids": [r["rail_id"] for r in d["shed_rails"]],
            "essential_os_governance_admitted": sorted(
                r["rail_id"]
                for r in d["admitted_rails"]
                if r["runtime"] == "os" and not r["sheddable"]
            ),
            "runtime_counts": {
                rt: sum(1 for r in d["admitted_rails"] + d["shed_rails"] if r["runtime"] == rt)
                for rt in CANONICAL_RUNTIMES
            },
            "close": d["close"],
        }

    essential_hot = _harness_view(hot)["essential_os_governance_admitted"]
    harness_ok = (
        nominal["ok"]
        and hot["ok"]
        and not nominal["thermal_shedding_active"]
        and hot["thermal_shedding_active"]
        and not at_threshold["thermal_shedding_active"]
        and hot["shed_count"] > 0
        and "rail_15_pin_registry_i2s" in essential_hot
        and "rail_01_sovereign_bus" in essential_hot
        and set(_harness_view(nominal)["runtime_counts"]) == set(CANONICAL_RUNTIMES)
    )
    inv = state["invariants"]
    ok = bool(state["ok"] and rail["ok"] and pack87["ok"] and harness_ok)
    core = {
        "registry_digest": state["registry_digest"],
        "rail15_close": rail["close"],
        "pack87_close": pack87["pinned_close"],
        "nominal_close": nominal["close"],
        "hot_close": hot["close"],
    }
    digest = stable_digest16(core)
    note = (
        f"receipt: pin_registry_control_status | modules={inv['module_count']} "
        f"| pack87={pack87['pinned_close']} | base243_roundtrip={int(pack87['base243_roundtrip']['roundtrip_exact'])} "
        f"| gaia={rail['dual_i2s_parity']['gaia_i2s_hex']} | ms={rail['dual_i2s_parity']['ms_i2s_hex']} "
        f"| hot_shed={hot['shed_count']} | rate={RATE}"
    )
    close = canonical_close(hot["close"], digest, note)
    slot25 = [m for m in state["modules"] if m["slot"] == 25]
    slot17 = [m for m in state["modules"] if m["slot"] == 17]
    return {
        "protocol": PROTOCOL,
        "ok": ok,
        "read_only": True,
        "kind": "read_only_pin_registry_control_status",
        "bind": BIND_HOST,
        "rate": RATE,
        "pin_state": {
            "registry_path": state["registry_path"],
            "registry_digest": state["registry_digest"],
            "module_count": inv["module_count"],
            "slot5_slug": inv["slot5_slug"],
            "slot17_slug": slot17[0]["slug"] if slot17 else None,
            "slot25_slug": slot25[0]["slug"] if slot25 else None,
            "slot25_state": slot25[0]["state"] if slot25 else None,
            "sea_slot_present": inv["sea_slot_present"],
            "slot26": inv["slot26"],
            "slot26_slug": inv.get("slot26_slug"),
            "slot27_slug": inv.get("slot27_slug"),
            "slot28_slug": inv.get("slot28_slug"),
            "pinned_triad_slots": inv.get("pinned_triad_slots"),
            "runtime_counts": state["runtime_counts"],
            "modules": state["modules"],
            "federation_peers": state["federation_peers"],
            "close": state["close"],
        },
        "pack87": pack87,
        "pack87_manifest_ref": dict(PACK87_MANIFEST_REF),
        "engine_rail_15": {
            "rail_id": rail["rail_id"],
            "rail_number": rail["rail_number"],
            "ok": rail["ok"],
            "dual_i2s_parity": rail["dual_i2s_parity"],
            "refined_filter_policy": rail["refined_filter_policy"],
            "close": rail["close"],
        },
        "rail_harness": {
            "runtimes": list(CANONICAL_RUNTIMES),
            "thermal_shed_c": rail_dispatcher.THERMAL_SHED_C,
            "nominal": _harness_view(nominal),
            "below_threshold_84_9c": _harness_view(at_threshold),
            "at_threshold_85_0c": _harness_view(hot),
            "ok": harness_ok,
        },
        "unmeasured_claims": dict(UNMEASURED_CLAIMS),
        "invariants": {
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "watts_measured": False,
            "model_pull": False,
            "ml_kem": False,
            "svd_removed": True,
            "sea_slot_present": inv["sea_slot_present"],
        },
        "status_digest": digest,
        "note": note,
        "prev_close": hot["close"],
        "close": close,
    }


def build_rail_harness_status() -> dict[str, Any]:
    """Read-only 6-runtime rail_dispatcher status for GET /api/harness/rails."""
    st = build_pin_registry_control_status()
    return {
        "protocol": st["protocol"],
        "ok": st["ok"],
        "read_only": True,
        "route": "/api/harness/rails",
        "bind": st["bind"],
        "rail_harness": st["rail_harness"],
        "pin_registry_digest": st["pin_state"]["registry_digest"],
        "module_count": st["pin_state"]["module_count"],
        "engine_rail_15_dual_i2s": st["engine_rail_15"]["dual_i2s_parity"],
        "pack87_close": st["pack87"]["pinned_close"],
        "base243_roundtrip_exact": st["pack87"]["base243_roundtrip"]["roundtrip_exact"],
        "invariants": st["invariants"],
        "close": st["close"],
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
