#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""STARS (Stellation Ternary Architecture & Runtime Suite) — Phase 1 Core.

Additive pure-stdlib Adaptive Trit-Pack Core (I2_S, base243, BITCOS, CSR-Ternary)
and exact energy upper-bound pruning under goldend-osai-omega/1.
"""
from __future__ import annotations

import importlib
from typing import Any

_CODEC_EXPORTS = frozenset({
    "BASE243_DIGIT_DEC",
    "BASE243_DIGIT_ENC",
    "BASE243_LIMIT",
    "BASE243_TRITS_PER_BYTE",
    "BIND",
    "GAIA_DEC",
    "GAIA_ENC",
    "MS_DEC",
    "MS_ENC",
    "PROTOCOL",
    "RATE",
    "bitcos_payload_bytes",
    "pack_base243",
    "pack_bitcos",
    "pack_csr_ternary",
    "pack_i2s",
    "translate_i2s",
    "unpack_base243",
    "unpack_bitcos",
    "unpack_csr_ternary",
    "unpack_i2s",
})

_ROUTER_EXPORTS = frozenset({
    "BINARY_OPAQUE_EXTS",
    "CSR_SPARSE_Z",
    "FORBIDDEN_PATH_TOKENS",
    "HYSTERESIS_HIGH_Z",
    "HYSTERESIS_LOW_Z",
    "assert_safe_stars_path",
    "compute_zero_density",
    "exact_energy_bound_search",
    "is_binary_opaque",
    "pack_adaptive",
    "select_layout",
    "stars_phase1_status",
    "trit_dot",
    "trit_energy",
    "unpack_adaptive",
})

__all__ = sorted(_CODEC_EXPORTS | _ROUTER_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _CODEC_EXPORTS:
        mod = importlib.import_module("goldend.stars.bitcos_codec")
        return getattr(mod, name)
    if name in _ROUTER_EXPORTS:
        mod = importlib.import_module("goldend.stars.trit_layout_router")
        return getattr(mod, name)
    raise AttributeError(f"module 'goldend.stars' has no attribute {name!r}")
