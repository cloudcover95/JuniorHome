"""Pack ternary states and compare compression.

stdlib zlib is always available. zstandard is used when installed
(BitNet-mlx / lake hosts). Packed trits beat raw float32 JSON every time.
"""
from __future__ import annotations

import zlib
from typing import Any

import numpy as np

try:
    import zstandard as zstd  # type: ignore

    HAVE_ZSTD = True
except ImportError:
    HAVE_ZSTD = False


I2S_ENC = {"ms": {-1: 0, 0: 1, 1: 2}, "gaia": {0: 0, 1: 1, -1: 2}}
I2S_DEC = {m: {c: t for t, c in e.items()} for m, e in I2S_ENC.items()}


def pack_trits(matrix: Any, mode: str = "ms") -> bytes:
    """2 bits per trit, four per byte, LSB-first. mode 'ms' default; 'gaia' matches gaia_bus/MCP."""
    if mode not in I2S_ENC:
        raise ValueError(f"unknown i2s mode {mode!r}")
    flat = np.rint(_as_np(matrix)).astype(np.int8).clip(-1, 1).reshape(-1)
    e = I2S_ENC[mode]
    codes = np.where(flat < 0, e[-1], np.where(flat == 0, e[0], e[1])).astype(np.uint8)
    pad = (-codes.size) % 4
    if pad:
        codes = np.concatenate([codes, np.full(pad, e[0], dtype=np.uint8)])
    packed = codes[0::4] | (codes[1::4] << 2) | (codes[2::4] << 4) | (codes[3::4] << 6)
    header = np.array([flat.size], dtype=np.uint32).tobytes()
    return header + packed.tobytes()


def zlib_compress(blob: bytes, level: int = 9) -> bytes:
    return zlib.compress(blob, level)


def zstd_compress(blob: bytes, level: int = 10) -> bytes:
    if not HAVE_ZSTD:
        raise RuntimeError("zstandard not installed")
    return zstd.ZstdCompressor(level=level).compress(blob)


def compare(matrix: Any) -> dict[str, Any]:
    raw = _as_np(matrix).astype(np.float32).tobytes()
    packed = pack_trits(matrix)
    row = {
        "float32_bytes": len(raw),
        "trit_pack_bytes": len(packed),
        "zlib_on_pack": len(zlib_compress(packed)),
        "zlib_on_float32": len(zlib_compress(raw)),
        "zstd_available": HAVE_ZSTD,
    }
    if HAVE_ZSTD:
        row["zstd_on_pack"] = len(zstd_compress(packed))
        row["zstd_on_float32"] = len(zstd_compress(raw))
        row["winner"] = min(
            ("zlib_on_pack", row["zlib_on_pack"]),
            ("zstd_on_pack", row["zstd_on_pack"]),
            key=lambda item: item[1],
        )[0]
    else:
        row["winner"] = "zlib_on_pack"
        row["note"] = "zstandard missing — zlib on packed trits is the portable winner"
    return row


def _as_np(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "tolist"):
        return np.array(matrix.tolist(), dtype=np.float64)
    return np.asarray(matrix, dtype=np.float64)


def unpack_trits(blob: bytes, mode: str = "ms") -> np.ndarray:
    """Inverse of pack_trits for the given rail mode."""
    if mode not in I2S_DEC:
        raise ValueError(f"unknown i2s mode {mode!r}")
    n = int(np.frombuffer(blob[:4], dtype=np.uint32)[0])
    packed = np.frombuffer(blob[4:], dtype=np.uint8)
    codes = np.empty(packed.size * 4, dtype=np.uint8)
    for k in range(4):
        codes[k::4] = (packed >> (2 * k)) & 3
    dec = I2S_DEC[mode]
    lut = np.array([dec.get(c, 0) for c in range(4)], dtype=np.int8)
    return lut[codes[:n]]


def translate_packed(blob: bytes, src: str, dst: str) -> bytes:
    """Re-encode a packed blob between rails ('gaia' <-> 'ms'), values preserved."""
    if src == dst:
        if src not in I2S_ENC:
            raise ValueError(f"unknown i2s mode {src!r}")
        return bytes(blob)
    return pack_trits(unpack_trits(blob, src), mode=dst)


def pack_hex(matrix: Any, mode: str = "ms") -> str:
    """Packed payload hex (no length header), matching UI/gaia hex strings."""
    return pack_trits(matrix, mode=mode)[4:].hex()
