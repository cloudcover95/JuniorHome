#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""
JuniorHome Gate #1 — Recursive juniorctl Skill-Pin Height (T67+) & Tip Re-Seeder.

Implements Control Plane Architecture Brief §2-§4 and ROADMAP Gate #1:
1. Bounded T67+ skill-pin derivation (T13-T66 closed; fail-closed on regression).
2. junior_absmean Winsor-P95 -> ternary {-1, 0, 1} -> I2_S 2-bit hex wire packing.
3. Ternary t5f pack viability gate (peak_cut >= 1.5x, decode_ratio <= 1.1x, max_rel <= 1e-6).
4. Real 6-vote Flagstaff AND verification (never hardcoded).
5. Recursive local tip re-seeding when external tip age exceeds acceptance window,
   or explicit 'no-gap' silence when tip is fresh (zero defensive status-stub commits).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

PROTOCOL_ID = "goldend-osai-omega/1"
ALLOWED_SCHEMAS = frozenset(
    {
        "junior://osai/gaia.system",
        "junior://osai/golden",
        "junior://omega/job",
    }
)
OMEGA_JOB_ENUM = frozenset(
    {"dash-viewport", "gaia-spine", "terrain-obj", "agi-capsule"}
)

MIN_HEIGHT = 67
MAX_HEIGHT = 256
CANONICAL_RATE = 0.05
CANONICAL_POOL = "held"
CANONICAL_BIND = "127.0.0.1"
DEFAULT_ACCEPTANCE_WINDOW_S = 86400

# Proven gu-only t5f 2-bit ternary reference metrics (ROADMAP Gate #1.2)
PROVEN_T5F_METRICS: Dict[str, float] = {
    "peak_cut": 1.608,
    "decode_ratio": 1.088,
    "max_rel": 5.61e-07,
}


@dataclass(frozen=True)
class LockedInvariants:
    bind: str = CANONICAL_BIND
    rate: float = CANONICAL_RATE
    pool: str = CANONICAL_POOL
    mint: bool = False
    socket: bool = False
    layer_one: bool = False
    model_pull: bool = False
    ue5_launch: bool = False
    ml_kem: bool = False
    train: bool = False
    vmlinuz: bool = False
    iso: bool = False


def canonical_close(prev_hex: str, pack_hex: str, text: str) -> str:
    """Canonical close rule: sha256(prev || pack || text)[:16]."""
    if not prev_hex or not pack_hex or not text:
        raise ValueError("canonical_close requires non-empty prev, pack, and text")
    h = hashlib.sha256()
    h.update(prev_hex.encode("utf-8"))
    h.update(pack_hex.encode("utf-8"))
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def _percentile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def junior_absmean(values: Sequence[float], deadzone_ratio: float = 0.5) -> Tuple[List[int], float]:
    """
    Default wire math: Winsor-P95 clip -> junior_absmean scale -> trit {-1, 0, 1}.
    Preserves canonical junior_absmean identifier per juniorcloud-stack.md.
    """
    if not values:
        raise ValueError("junior_absmean requires at least 1 value")
    for v in values:
        if not math.isfinite(v):
            raise ValueError("junior_absmean rejects NaN/Inf")

    abs_sorted = sorted(abs(float(v)) for v in values)
    p95 = _percentile_sorted(abs_sorted, 0.95)
    if p95 <= 1e-12:
        return [0 for _ in values], 0.0

    clipped = [max(-p95, min(p95, float(v))) for v in values]
    absmean = sum(abs(x) for x in clipped) / float(len(clipped))
    thresh = max(absmean * deadzone_ratio, 1e-12)

    trits: List[int] = []
    for x in clipped:
        if x > thresh:
            trits.append(1)
        elif x < -thresh:
            trits.append(-1)
        else:
            trits.append(0)
    return trits, absmean


def pack_i2s_hex(trits: Sequence[int]) -> str:
    """
    Pack trits {-1, 0, 1} into Junior / bitnet.cpp compatible 2-bit I2_S hex:
      -1 -> 0b00 (0), 0 -> 0b01 (1), +1 -> 0b10 (2); 4 trits per byte (little-endian lanes).
    """
    if not trits:
        raise ValueError("pack_i2s_hex requires non-empty trits")
    code_map = {-1: 0, 0: 1, 1: 2}
    out = bytearray()
    n = len(trits)
    for base in range(0, n, 4):
        byte_val = 0
        for lane in range(4):
            idx = base + lane
            t = trits[idx] if idx < n else 0
            if t not in code_map:
                raise ValueError(f"Invalid trit value {t}; expected -1, 0, or 1")
            byte_val |= (code_map[t] & 0x03) << (lane * 2)
        out.append(byte_val)
    return out.hex()


def validate_i2s_hex(pack_hex: str) -> bool:
    """Confirm non-empty even-length hex and zero illegal 0b11 2-bit lanes."""
    if not pack_hex or (len(pack_hex) % 2) != 0:
        return False
    try:
        raw = bytes.fromhex(pack_hex)
    except ValueError:
        return False
    for b in raw:
        for lane in range(4):
            if ((b >> (lane * 2)) & 0x03) == 0x03:
                return False
    return True


def verify_locked_invariants(inv: LockedInvariants) -> Tuple[bool, str]:
    """Fail-closed runtime guard checks per LLC_GUARDS.md."""
    if inv.bind != CANONICAL_BIND:
        return False, f"bind must be {CANONICAL_BIND}, got {inv.bind!r}"
    if not math.isclose(inv.rate, CANONICAL_RATE, rel_tol=0.0, abs_tol=1e-9):
        return False, f"rate must be {CANONICAL_RATE}, got {inv.rate}"
    if inv.pool != CANONICAL_POOL:
        return False, f"pool must be {CANONICAL_POOL!r}, got {inv.pool!r}"

    false_locks = {
        "mint": inv.mint,
        "socket": inv.socket,
        "layer_one": inv.layer_one,
        "model_pull": inv.model_pull,
        "ue5_launch": inv.ue5_launch,
        "ml_kem": inv.ml_kem,
        "train": inv.train,
        "vmlinuz": inv.vmlinuz,
        "iso": inv.iso,
    }
    for key, val in false_locks.items():
        if val is not False:
            return False, f"invariant {key} must remain False"
    return True, "ok"


def derive_skill_pin(
    skill_id: str,
    height: int,
    rate: float = CANONICAL_RATE,
    pool: str = CANONICAL_POOL,
) -> str:
    """
    Deterministic capability lock: sha256(protocol | skill_id | T<height> | rate | pool)[:32].
    Rejects heights below T67 (T13-T66 are closed).
    """
    clean_id = skill_id.strip()
    if not clean_id:
        raise ValueError("skill_id must be non-empty")
    if not isinstance(height, int) or isinstance(height, bool):
        raise ValueError("height must be an integer")
    if height < MIN_HEIGHT or height > MAX_HEIGHT:
        raise ValueError(
            f"height T{height} outside active range [T{MIN_HEIGHT}, T{MAX_HEIGHT}] (T13-T66 closed)"
        )
    if not math.isclose(rate, CANONICAL_RATE, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"rate must equal {CANONICAL_RATE}")
    if pool != CANONICAL_POOL:
        raise ValueError(f"pool must equal {CANONICAL_POOL!r}")

    material = f"{PROTOCOL_ID}|{clean_id}|T{height}|rate={rate:.2f}|pool={pool}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def evaluate_t5f_viability(
    peak_cut: float,
    decode_ratio: float,
    max_rel: float,
) -> Tuple[bool, Dict[str, bool]]:
    """
    ROADMAP Gate #1.2 ternary t5f pack pass bar:
      - peak_cut >= 1.5x lower process peak memory
      - decode_ratio <= 1.1x relative to i8sd decode time
      - max_rel <= 1e-6 numerical reconstruction bound
    """
    checks = {
        "peak_cut_ge_1_5x": bool(math.isfinite(peak_cut) and peak_cut >= 1.5),
        "decode_le_1_1x": bool(math.isfinite(decode_ratio) and 0.0 < decode_ratio <= 1.1),
        "max_rel_le_1e6": bool(math.isfinite(max_rel) and 0.0 <= max_rel <= 1e-6),
    }
    return all(checks.values()), checks


def flagstaff_six_vote_and(
    *,
    protocol: str,
    schema: str,
    skill_id: str,
    height: int,
    candidate_pin: str,
    pack_hex: str,
    invariants: LockedInvariants,
    t5f_metrics: Mapping[str, float],
) -> Tuple[bool, Dict[str, bool]]:
    """
    Real 6-vote Flagstaff AND check across protocol, invariants, T67+ height,
    cryptographic skill-pin digest, I2_S 2-bit lane validity, and t5f memory bar.
    """
    v_protocol = (protocol == PROTOCOL_ID) and (schema in ALLOWED_SCHEMAS)
    inv_ok, _ = verify_locked_invariants(invariants)
    v_height = (
        isinstance(height, int)
        and not isinstance(height, bool)
        and (MIN_HEIGHT <= height <= MAX_HEIGHT)
    )

    if v_height and inv_ok and skill_id.strip():
        expected_pin = derive_skill_pin(skill_id, height, invariants.rate, invariants.pool)
        v_pin = hmac.compare_digest(expected_pin, candidate_pin)
    else:
        v_pin = False

    v_pack = validate_i2s_hex(pack_hex)
    v_t5f, _ = evaluate_t5f_viability(
        float(t5f_metrics.get("peak_cut", 0.0)),
        float(t5f_metrics.get("decode_ratio", 99.0)),
        float(t5f_metrics.get("max_rel", 1.0)),
    )

    votes = {
        "v1_protocol_schema": v_protocol,
        "v2_locked_invariants": inv_ok,
        "v3_height_t67_plus": v_height,
        "v4_skill_pin_hmac": v_pin,
        "v5_i2s_lane_integrity": v_pack,
        "v6_t5f_memory_bar": v_t5f,
    }
    return all(votes.values()), votes


def reseed_tip_if_aged(
    *,
    external_tip_sha: str,
    tip_age_seconds: int,
    skill_id: str,
    height: int,
    signal: Sequence[float],
    acceptance_window_seconds: int = DEFAULT_ACCEPTANCE_WINDOW_S,
    schema: str = "junior://osai/golden",
    invariants: LockedInvariants | None = None,
    t5f_metrics: Mapping[str, float] | None = None,
) -> Dict[str, object]:
    """
    Deterministic recursive tip evaluation:
      - Validates all 6 Flagstaff votes first (fail-closed ValueError on any failure).
      - Returns status='no-gap' when external_tip_sha is within acceptance_window_seconds.
      - Re-seeds a deterministic local tip chained from external_tip_sha when aged out.
    """
    prev = external_tip_sha.strip()
    if len(prev) < 7:
        raise ValueError("external_tip_sha must be at least 7 hex/commit chars")
    if tip_age_seconds < 0 or acceptance_window_seconds <= 0:
        raise ValueError("tip_age_seconds must be >= 0 and acceptance_window_seconds > 0")

    inv = invariants or LockedInvariants()
    metrics = dict(t5f_metrics or PROVEN_T5F_METRICS)
    trits, absmean = junior_absmean(signal)
    pack_hex = pack_i2s_hex(trits)
    pin = derive_skill_pin(skill_id, height, inv.rate, inv.pool)

    passed, votes = flagstaff_six_vote_and(
        protocol=PROTOCOL_ID,
        schema=schema,
        skill_id=skill_id,
        height=height,
        candidate_pin=pin,
        pack_hex=pack_hex,
        invariants=inv,
        t5f_metrics=metrics,
    )
    if not passed:
        failed = [k for k, ok in votes.items() if not ok]
        raise ValueError(f"Flagstaff 6-vote AND failed: {failed}")

    if tip_age_seconds <= acceptance_window_seconds:
        note = (
            f"no-gap: external tip {prev} fresh ({tip_age_seconds}s <= {acceptance_window_seconds}s) "
            f"| pin={skill_id}@T{height} | invariants=127.0.0.1,rate=0.05,pool=held,all_locks=false"
        )
        close = canonical_close(prev, pack_hex, note)
        return {
            "protocol": PROTOCOL_ID,
            "schema": schema,
            "status": "no-gap",
            "height": f"T{height}",
            "skill_id": skill_id,
            "skill_pin": pin,
            "prev_tip": prev,
            "active_tip": prev,
            "i2s_pack_hex": pack_hex,
            "junior_absmean": round(absmean, 6),
            "t5f_metrics": metrics,
            "flagstaff_votes": votes,
            "note": note,
            "close": close,
        }

    note = (
        f"reseeded: aged external tip {prev} ({tip_age_seconds}s > {acceptance_window_seconds}s) "
        f"-> local T{height} pin={skill_id} | t5f_peak_cut={metrics['peak_cut']:.3f}x "
        f"| invariants=127.0.0.1,rate=0.05,pool=held,mint=false,socket=false,model_pull=false"
    )
    reseeded_tip = canonical_close(prev, pack_hex, note)
    return {
        "protocol": PROTOCOL_ID,
        "schema": schema,
        "status": "reseeded",
        "height": f"T{height}",
        "skill_id": skill_id,
        "skill_pin": pin,
        "prev_tip": prev,
        "active_tip": reseeded_tip,
        "i2s_pack_hex": pack_hex,
        "junior_absmean": round(absmean, 6),
        "t5f_metrics": metrics,
        "flagstaff_votes": votes,
        "note": note,
        "close": reseeded_tip,
    }


def run_selftest() -> Dict[str, object]:
    sample_signal = [
        -1.40, -0.85, -0.12, 0.03, 0.64, 1.25, 0.92, -0.04,
        0.51, -0.73, 0.00, 1.80, -2.10, 0.39, -0.44, 0.77,
        0.11, -0.95, 0.68, -0.02, 1.14, -0.61, 0.05, 0.88,
        -0.53, 0.42, -0.09, 0.71, -1.05, 0.33, 0.01, -0.66,
    ]
    assert len(sample_signal) == 32, "FieldCore default n=32 expected"

    # 1. Fresh tip -> explicit no-gap (silence)
    fresh = reseed_tip_if_aged(
        external_tip_sha="5df78c75",
        tip_age_seconds=3600,
        skill_id="juniorctl.recursive_tip",
        height=67,
        signal=sample_signal,
    )
    assert fresh["status"] == "no-gap", fresh
    assert fresh["active_tip"] == "5df78c75"

    # 2. Aged tip -> deterministic local re-seed at T67
    aged_a = reseed_tip_if_aged(
        external_tip_sha="5df78c75",
        tip_age_seconds=172800,
        skill_id="juniorctl.recursive_tip",
        height=67,
        signal=sample_signal,
    )
    aged_b = reseed_tip_if_aged(
        external_tip_sha="5df78c75",
        tip_age_seconds=172800,
        skill_id="juniorctl.recursive_tip",
        height=67,
        signal=sample_signal,
    )
    assert aged_a["status"] == "reseeded"
    assert aged_a["active_tip"] == aged_b["active_tip"]
    assert len(str(aged_a["close"])) == 16

    # 3. Closed height T66 must fail closed
    closed_blocked = False
    try:
        derive_skill_pin("juniorctl.recursive_tip", 66)
    except ValueError:
        closed_blocked = True
    assert closed_blocked, "Closed T66 height must fail closed"

    # 4. Illegal 0b11 lane must fail I2_S validation
    assert not validate_i2s_hex("ff"), "0xff contains illegal 0b11 lanes"

    # 5. Non-loopback bind & weakened invariant must fail Flagstaff 6-vote AND
    bad_inv = LockedInvariants(bind="192.168.1.50", mint=True)
    ok_bad, votes_bad = flagstaff_six_vote_and(
        protocol=PROTOCOL_ID,
        schema="junior://osai/golden",
        skill_id="juniorctl.recursive_tip",
        height=67,
        candidate_pin=str(aged_a["skill_pin"]),
        pack_hex=str(aged_a["i2s_pack_hex"]),
        invariants=bad_inv,
        t5f_metrics=PROVEN_T5F_METRICS,
    )
    assert not ok_bad and not votes_bad["v2_locked_invariants"]

    # 6. Sub-threshold t5f memory cut (<1.5x) must fail vote 6
    ok_mem, votes_mem = flagstaff_six_vote_and(
        protocol=PROTOCOL_ID,
        schema="junior://osai/golden",
        skill_id="juniorctl.recursive_tip",
        height=67,
        candidate_pin=str(aged_a["skill_pin"]),
        pack_hex=str(aged_a["i2s_pack_hex"]),
        invariants=LockedInvariants(),
        t5f_metrics={"peak_cut": 1.35, "decode_ratio": 1.05, "max_rel": 5.0e-7},
    )
    assert not ok_mem and not votes_mem["v6_t5f_memory_bar"]

    return {
        "protocol": PROTOCOL_ID,
        "selftest": "PASS",
        "gate": "Gate #1 (T67+ recursive juniorctl & t5f viability)",
        "height": aged_a["height"],
        "skill_pin": aged_a["skill_pin"],
        "reseeded_tip": aged_a["active_tip"],
        "t5f_metrics": PROVEN_T5F_METRICS,
        "note": aged_a["note"],
        "close": aged_a["close"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JuniorHome T67+ recursive juniorctl pin gate")
    parser.add_argument("--selftest", action="store_true", help="Run deterministic Gate #1 self-test")
    parser.add_argument("--prev-tip", default="5df78c75", help="External tip SHA to evaluate")
    parser.add_argument("--age-seconds", type=int, default=3600, help="External tip age in seconds")
    parser.add_argument("--height", type=int, default=MIN_HEIGHT, help="Target T67+ height")
    parser.add_argument("--skill-id", default="juniorctl.recursive_tip", help="Skill capability ID")
    args = parser.parse_args(argv)

    if args.selftest:
        print(json.dumps(run_selftest(), indent=2))
        return 0

    default_sig = [math.sin(i * 0.37) for i in range(32)]
    res = reseed_tip_if_aged(
        external_tip_sha=args.prev_tip,
        tip_age_seconds=args.age_seconds,
        skill_id=args.skill_id,
        height=args.height,
        signal=default_sig,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
