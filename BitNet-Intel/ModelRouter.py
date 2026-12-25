# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""BitNet-Intel ModelRouter — lists JuniorLLM ports and 45 W task routing."""

PORTS = [
    {"name": "JuniorBitNetFieldCore", "quant": "ternary-1.58", "download_gb": 0.0},
    {"name": "JuniorAstra", "quant": "n/a", "download_gb": 0.0},
    {"name": "JuniorBitNetDraft", "quant": "ternary-1.58", "download_gb": 0.0},
    {"name": "JuniorGaia", "quant": "ternary-1.58", "download_gb": 0.0, "mesh": "omega-stub"},
    {"name": "JuniorFable", "quant": "n/a", "download_gb": 0.0},
]


class ModelRouter:
    def __init__(self):
        self.hardware_profiles = {
            "apple_silicon": {"preferred_precision": "ternary", "max_model_size": "70B"},
            "jetson": {"preferred_precision": "int4", "max_model_size": "30B"},
            "pi5": {"preferred_precision": "int4", "max_model_size": "7B"},
        }

    def list_ports(self):
        return list(PORTS)

    def route(self, task_type, hardware="apple_silicon"):
        t = (task_type or "").lower()
        profile = self.hardware_profiles.get(hardware, self.hardware_profiles["apple_silicon"])
        name = "JuniorGaia" if any(k in t for k in ("gaia", "companion", "portrait")) else "JuniorAstra"
        return {"port": name, "profile": profile, "ue5_launch": False, "omega_mesh": "stub"}

    def route_45w(self, task_type, ram_gb=16.0, has_api=True):
        """Route tasks across Calc fast-path, serial GUI fallback, agy_local, and 4B brain."""
        t = (task_type or "").lower()
        if any(k in t for k in ("calc", "sheet", "xlsx", "ods", "csv", "formula", "excel")):
            return {"target": "ports.agent.calc", "vision_tokens": 0, "budget_ms": 100.0, "envelope_w": 45.0}
        if any(k in t for k in ("gui", "click", "cursor", "screen")) and not has_api:
            return {"target": "ports.agent.observe_act", "hz_range": [0.3, 1.0], "envelope_w": 45.0}
        if any(k in t for k in ("4b", "gguf", "train", "bpe", "fwd", "brain", "memsys", "fetch")):
            return {"target": "ports.brain.brain_4b", "precision": "TQ2_0", "envelope_w": 45.0}
        model = "qwen3.5:9b" if ram_gb >= 12.0 else "junior-bitnet-4b-tq2"
        return {
            "target": "ports.agent.agy_local",
            "model": model,
            "alt_12b": "gemma4:12b",
            "base_url": "http://127.0.0.1:11434/v1",
            "model_pull": False,
            "envelope_w": 45.0,
        }
