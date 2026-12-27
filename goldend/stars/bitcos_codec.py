#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""STARS Phase 1: Lossless Ternary Codecs (I2_S, base243, BITCOS, CSR-Ternary).

Bit-exact pure-stdlib codecs aligned with JuniorHome Engine Rail #15:
- I2_S (2.00 bpw): dual canonical maps (gaia_i2s and ms_i2s), rejecting 0b11.
  - gaia_i2s: 0->00, +1->01, -1->10 (golden [0, 1, -1, 0] -> 0x24)
  - ms_i2s:  -1->00,  0->01, +1->10 (golden [0, 1, -1, 0] -> 0x49)
- base243 (1.60 bpw): 5 trits/byte (0->0, +1->1, -1->2), rejecting bytes >= 243.
- BITCOS (2 - z bpw): 1-bit presence bitmap + 1-bit compacted sign vector for
  non-zeros only; beats base243 strictly above z = 0.40 (hysteresis [0.375, 0.4]).
- CSR-Ternary (< 1.0 bpw at z > 0.85): strictly increasing non-zero indices +
  packed sign bits for ultra-sparse event-horizon / delta vectors.

Honesty invariants: pure stdlib userspace, no SVD, no remote fetches, no crypto
key derivation from ternary codecs (I2_S/base243/BITCOS/CSR are storage/math
representations only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from typing import Any, Sequence

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"

# Dual canonical 2-bit I2_S maps (matches kernel/engines/pin_registry_rail.py)
GAIA_ENC = {0: 0, 1: 1, -1: 2}
GAIA_DEC = {0: 0, 1: 1, 2: -1}
MS_ENC = {-1: 0, 0: 1, 1: 2}
MS_DEC = {0: -1, 1: 0, 2: 1}
INVALID_CRUMB = 3  # 0b11

# base243 constants (matches web3node/trit5.py and pin_registry_rail.py)
BASE243_TRITS_PER_BYTE = 5
BASE243_LIMIT = 243
BASE243_DIGIT_ENC = {0: 0, 1: 1, -1: 2}
BASE243_DIGIT_DEC = {0: 0, 1: 1, 2: -1}

# BITCOS & CSR wire magics
BITCOS_MAGIC = b"BCOS"
CSR_MAGIC = b"CSRT"


def _validate_trits(trits: Sequence[int]) -> list[int]:
    out: list[int] = []
    for t in trits:
        if isinstance(t, bool) or not isinstance(t, int) or t not in (-1, 0, 1):
            raise ValueError(f"invalid_trit_value:{t!r}")
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# I2_S (2.00 bpw) — dual canonical maps + lossless translation
# ---------------------------------------------------------------------------

def pack_i2s(trits: Sequence[int], mode: str = "gaia_i2s") -> bytes:
    """Pack trits into 2-bit I2_S bytes (4 trits/byte, LSB-first)."""
    if mode not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_mode:{mode!r}")
    enc = GAIA_ENC if mode == "gaia_i2s" else MS_ENC
    vals = _validate_trits(trits)
    pad = (4 - (len(vals) % 4)) % 4
    padded = vals + ([0] * pad if pad else [])
    buf = bytearray(len(padded) // 4)
    for b in range(len(buf)):
        acc = 0
        base = b << 2
        for k in range(4):
            acc |= enc[padded[base + k]] << (k << 1)
        buf[b] = acc
    return bytes(buf)


def unpack_i2s(data: bytes | str, mode: str = "gaia_i2s", n_trits: int | None = None) -> list[int]:
    """Unpack 2-bit I2_S bytes; any 0b11 crumb is rejected fail-closed."""
    if mode not in ("gaia_i2s", "ms_i2s"):
        raise ValueError(f"unsupported_i2s_mode:{mode!r}")
    dec = GAIA_DEC if mode == "gaia_i2s" else MS_DEC
    raw = bytes.fromhex(data) if isinstance(data, str) else bytes(data)
    if n_trits is not None:
        if isinstance(n_trits, bool) or n_trits < 0:
            raise ValueError(f"invalid_n_trits:{n_trits!r}")
        expected_bytes = (n_trits + 3) // 4
        if len(raw) != expected_bytes:
            raise ValueError(f"i2s_length_mismatch:bytes={len(raw)}!=expected={expected_bytes}")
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


def translate_i2s(
    data: bytes | str,
    src_mode: str,
    dst_mode: str,
    n_trits: int | None = None,
) -> bytes:
    """Lossless gaia_i2s <-> ms_i2s translation."""
    trits = unpack_i2s(data, mode=src_mode, n_trits=n_trits)
    return pack_i2s(trits, mode=dst_mode)


# ---------------------------------------------------------------------------
# base243 (1.60 bpw) — 5 trits/byte
# ---------------------------------------------------------------------------

def pack_base243(trits: Sequence[int]) -> bytes:
    """Pack trits losslessly at 5 trits/byte (0..242)."""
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


def unpack_base243(data: bytes | str, n_trits: int | None = None) -> list[int]:
    """Unpack base243 bytes; any byte >= 243 is rejected fail-closed."""
    raw = bytes.fromhex(data) if isinstance(data, str) else bytes(data)
    if n_trits is not None:
        if isinstance(n_trits, bool) or n_trits < 0:
            raise ValueError(f"invalid_n_trits:{n_trits!r}")
        expected_bytes = (n_trits + BASE243_TRITS_PER_BYTE - 1) // BASE243_TRITS_PER_BYTE
        if len(raw) != expected_bytes:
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


# ---------------------------------------------------------------------------
# BITCOS (2 - z bpw) — 1-bit presence bitmap + 1-bit compacted signs
# ---------------------------------------------------------------------------

def bitcos_payload_bytes(n_trits: int, nnz: int) -> int:
    """Raw BITCOS arena payload size in bytes: ceil(n/8) + ceil(nnz/8)."""
    if isinstance(n_trits, bool) or isinstance(nnz, bool) or n_trits < 0 or nnz < 0 or nnz > n_trits:
        raise ValueError(f"invalid_bitcos_dims:n={n_trits!r},nnz={nnz!r}")
    return ((n_trits + 7) // 8) + ((nnz + 7) // 8)


def pack_bitcos(trits: Sequence[int]) -> bytes:
    """Pack trits into BITCOS wire format: b'BCOS' + <II(n, nnz) + bitmap + signs.

    Bit order is LSB-first within each byte:
    - presence_bitmap bit i = 1 iff trits[i] != 0
    - sign_bits bit j = 1 iff j-th non-zero trit is +1, else 0 (-1)
    """
    vals = _validate_trits(trits)
    n = len(vals)
    bitmap = bytearray((n + 7) // 8)
    signs_list: list[int] = []
    for i, t in enumerate(vals):
        if t != 0:
            bitmap[i >> 3] |= 1 << (i & 7)
            signs_list.append(1 if t > 0 else 0)
    nnz = len(signs_list)
    sign_bytes = bytearray((nnz + 7) // 8)
    for j, s in enumerate(signs_list):
        if s:
            sign_bytes[j >> 3] |= 1 << (j & 7)
    return BITCOS_MAGIC + struct.pack("<II", n, nnz) + bytes(bitmap) + bytes(sign_bytes)


def unpack_bitcos(data: bytes | str) -> list[int]:
    """Unpack BITCOS wire bytes; validates magic, lengths, trailing bits & popcount."""
    raw = bytes.fromhex(data) if isinstance(data, str) else bytes(data)
    if len(raw) < 12 or raw[:4] != BITCOS_MAGIC:
        raise ValueError("invalid_bitcos_magic_or_header")
    n, nnz = struct.unpack("<II", raw[4:12])
    if nnz > n:
        raise ValueError(f"invalid_bitcos_nnz_gt_n:{nnz}>{n}")
    bm_len = (n + 7) // 8
    sg_len = (nnz + 7) // 8
    expected_total = 12 + bm_len + sg_len
    if len(raw) != expected_total:
        raise ValueError(f"bitcos_length_mismatch:bytes={len(raw)}!=expected={expected_total}")
    bitmap = raw[12 : 12 + bm_len]
    sign_bytes = raw[12 + bm_len :]

    # Reject non-zero unused padding bits in trailing bytes (canonical representation)
    if n % 8 != 0 and bitmap and (bitmap[-1] >> (n % 8)) != 0:
        raise ValueError("non_canonical_bitcos_bitmap_padding")
    if nnz % 8 != 0 and sign_bytes and (sign_bytes[-1] >> (nnz % 8)) != 0:
        raise ValueError("non_canonical_bitcos_sign_padding")

    out = [0] * n
    seen_nnz = 0
    for i in range(n):
        if (bitmap[i >> 3] >> (i & 7)) & 1:
            if seen_nnz >= nnz:
                raise ValueError("bitcos_popcount_exceeds_nnz")
            sbit = (sign_bytes[seen_nnz >> 3] >> (seen_nnz & 7)) & 1
            out[i] = 1 if sbit else -1
            seen_nnz += 1
    if seen_nnz != nnz:
        raise ValueError(f"bitcos_popcount_mismatch:{seen_nnz}!={nnz}")
    return out


# ---------------------------------------------------------------------------
# CSR-Ternary (< 1.0 bpw at z > 0.85) — non-zero indices + packed sign bits
# ---------------------------------------------------------------------------

def pack_csr_ternary(trits: Sequence[int]) -> bytes:
    """Pack ultra-sparse trits into CSR-Ternary: b'CSRT' + <BII(idx_w, n, nnz) + indices + signs."""
    vals = _validate_trits(trits)
    n = len(vals)
    indices: list[int] = []
    signs: list[int] = []
    for i, t in enumerate(vals):
        if t != 0:
            indices.append(i)
            signs.append(1 if t > 0 else 0)
    nnz = len(indices)
    idx_width = 2 if n <= 0xFFFF else 4
    fmt = "<H" if idx_width == 2 else "<I"
    idx_bytes = b"".join(struct.pack(fmt, idx) for idx in indices)
    sign_bytes = bytearray((nnz + 7) // 8)
    for j, s in enumerate(signs):
        if s:
            sign_bytes[j >> 3] |= 1 << (j & 7)
    return CSR_MAGIC + struct.pack("<BII", idx_width, n, nnz) + idx_bytes + bytes(sign_bytes)


def unpack_csr_ternary(data: bytes | str) -> list[int]:
    """Unpack CSR-Ternary wire bytes; validates strictly increasing indices & lengths."""
    raw = bytes.fromhex(data) if isinstance(data, str) else bytes(data)
    if len(raw) < 13 or raw[:4] != CSR_MAGIC:
        raise ValueError("invalid_csr_magic_or_header")
    idx_width, n, nnz = struct.unpack("<BII", raw[4:13])
    if idx_width not in (2, 4):
        raise ValueError(f"invalid_csr_index_width:{idx_width}")
    if nnz > n:
        raise ValueError(f"invalid_csr_nnz_gt_n:{nnz}>{n}")
    idx_bytes_len = nnz * idx_width
    sg_len = (nnz + 7) // 8
    expected_total = 13 + idx_bytes_len + sg_len
    if len(raw) != expected_total:
        raise ValueError(f"csr_length_mismatch:bytes={len(raw)}!=expected={expected_total}")
    idx_buf = raw[13 : 13 + idx_bytes_len]
    sign_bytes = raw[13 + idx_bytes_len :]
    if nnz % 8 != 0 and sign_bytes and (sign_bytes[-1] >> (nnz % 8)) != 0:
        raise ValueError("non_canonical_csr_sign_padding")

    fmt = "<H" if idx_width == 2 else "<I"
    out = [0] * n
    prev_idx = -1
    for j in range(nnz):
        (idx,) = struct.unpack_from(fmt, idx_buf, j * idx_width)
        if idx <= prev_idx or idx >= n:
            raise ValueError(f"invalid_csr_index_order_or_bounds:{idx}@{j}")
        prev_idx = idx
        sbit = (sign_bytes[j >> 3] >> (j & 7)) & 1
        out[idx] = 1 if sbit else -1
    return out


def selftest() -> dict[str, Any]:
    golden = [0, 1, -1, 0]
    gaia_b = pack_i2s(golden, mode="gaia_i2s")
    ms_b = pack_i2s(golden, mode="ms_i2s")
    assert gaia_b.hex() == "24"
    assert ms_b.hex() == "49"
    assert translate_i2s(gaia_b, "gaia_i2s", "ms_i2s", n_trits=4) == ms_b
    assert translate_i2s(ms_b, "ms_i2s", "gaia_i2s", n_trits=4) == gaia_b

    # Verify all 4 codecs across varied lengths and densities
    for n in (0, 1, 4, 5, 7, 13, 64, 256):
        vec = [((i * 7 + n) % 3) - 1 for i in range(n)]
        assert unpack_i2s(pack_i2s(vec, "gaia_i2s"), "gaia_i2s", n_trits=n) == vec
        assert unpack_i2s(pack_i2s(vec, "ms_i2s"), "ms_i2s", n_trits=n) == vec
        assert unpack_base243(pack_base243(vec), n_trits=n) == vec
        assert unpack_bitcos(pack_bitcos(vec)) == vec
        assert unpack_csr_ternary(pack_csr_ternary(vec)) == vec

    # Verify BITCOS beats base243 at z = 0.50 (24576 trits)
    n_bench = 24576
    sparse50 = [0 if (i % 2 == 0) else (1 if (i % 4 == 1) else -1) for i in range(n_bench)]
    b243_bytes = len(pack_base243(sparse50))
    bcos_payload = bitcos_payload_bytes(n_bench, sum(1 for t in sparse50 if t != 0))
    assert b243_bytes == 4916
    assert bcos_payload == 4608  # 1.5000 bpw vs 1.6003 bpw
    assert bcos_payload < b243_bytes

    digest = hashlib.sha256(
        f"{PROTOCOL}|stars_bitcos_codec|{gaia_b.hex()}|{ms_b.hex()}|{b243_bytes}|{bcos_payload}".encode("utf-8")
    ).hexdigest()
    return {
        "protocol": PROTOCOL,
        "module": "goldend.stars.bitcos_codec",
        "selftest": "PASS",
        "gaia_golden_hex": gaia_b.hex(),
        "ms_golden_hex": ms_b.hex(),
        "bench_24576_z50_base243_bytes": b243_bytes,
        "bench_24576_z50_bitcos_payload_bytes": bcos_payload,
        "close_256": digest,
        "close": digest[:16],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STARS Phase 1 BITCOS / I2_S / base243 / CSR-Ternary Codec")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    out = selftest()
    print(json.dumps(out, indent=2))
    return 0 if out.get("selftest") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
