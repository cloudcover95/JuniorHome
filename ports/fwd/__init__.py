"""ports.fwd: portable C99 BitNet b1.58 ternary transformer forward pass.

Protocol: goldend-osai-omega/1
"""
from .ref import (
    PROTOCOL,
    ModelConfig,
    quantize_weights_ternary,
    pack_i2s,
    unpack_i2s,
    forward_ref,
)
from .engine import build_c_lib, CForwardEngine

__all__ = [
    "PROTOCOL",
    "ModelConfig",
    "quantize_weights_ternary",
    "pack_i2s",
    "unpack_i2s",
    "forward_ref",
    "build_c_lib",
    "CForwardEngine",
]
