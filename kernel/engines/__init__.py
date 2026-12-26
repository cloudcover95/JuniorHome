# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Unified engine rails registry for JuniorHome full-stack compression."""

__protocol__ = "goldend-osai-omega/1"

ENGINE_RAILS = {
    "drive_adapter": "kernel.engines.drive_adapter",
    "fetch_adapter": "kernel.engines.fetch_adapter",
    "python_adapter": "kernel.engines.python_adapter",
    "omni_svd_tda": "kernel.engines.omni_svd_tda",
    "omega_spatial_rail": "kernel.engines.omega_spatial_rail",
    "fsd_drive_rail": "kernel.engines.fsd_drive_rail",
    "coach_swarm_rail": "kernel.engines.coach_swarm_rail",
}

__all__ = ["__protocol__", "ENGINE_RAILS"]
