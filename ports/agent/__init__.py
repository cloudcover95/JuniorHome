# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""ports.agent: Systems-native JuniorHome observe-act, Calc fast-path, and agy_local SDK module."""

from . import agy_local, calc, envelope, observe_act

__protocol__ = "goldend-osai-omega/1"
__all__ = ["__protocol__", "envelope", "calc", "observe_act", "agy_local"]
