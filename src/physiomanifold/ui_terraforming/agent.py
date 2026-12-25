# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Offline-first JuniorHome OS UI Terraforming Agent (model_pull=False).

Never auto-downloads Hugging Face or GGUF weights. Loads a local MLX model ONLY
if JUNIOR_MLX_MODEL points to an existing local directory on disk; otherwise
delegates deterministically to kernel.ui.desktop_server.synthesize_sandbox_response.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

PROTOCOL = "goldend-osai-omega/1"
MODEL_PULL = False


class TerraformingAgent:
    """Local AGI Frontend Synthesizer strictly honoring model_pull=False."""

    def __init__(self, model_path: str | None = None):
        env_path = os.environ.get("JUNIOR_MLX_MODEL", "").strip()
        self.model_path = model_path or env_path
        self.model = None
        self.tokenizer = None
        self.backend = "offline_deterministic_compiler"
        self._load_local_only()

    def _load_local_only(self) -> None:
        if not self.model_path:
            return
        local_dir = Path(self.model_path).expanduser()
        if not local_dir.is_dir():
            logging.info("JUNIOR_MLX_MODEL not present locally (%s); using offline compiler.", local_dir)
            return
        try:
            from mlx_lm import load  # optional local Apple Silicon dependency

            self.model, self.tokenizer = load(str(local_dir))
            self.backend = "mlx_local"
            logging.info("Loaded local MLX model from %s (model_pull=False).", local_dir)
        except Exception as exc:
            logging.warning("Local MLX load skipped (%s); using offline compiler.", exc)

    def generate_board(self, system_context: str, component_request: str) -> str:
        if self.model is not None and self.tokenizer is not None:
            from mlx_lm import generate

            prompt = (
                "System: Output compact offline HTML/CSS/JS component without external URLs.\n"
                f"Context: {system_context}\n"
                f"Request: {component_request}\nComponent:"
            )
            response = generate(self.model, self.tokenizer, prompt=prompt, max_tokens=512, verbose=False)
            return str(response).replace("```html", "").replace("```", "").strip()

        from kernel.ui.desktop_server import synthesize_sandbox_response

        res: Dict[str, Any] = synthesize_sandbox_response(component_request)
        return (
            "<div class='jc-card'>"
            f"<div class='jc-card-title'>{res.get('status', 'NODE: Ready')}</div>"
            f"<pre>{res.get('code', '')}</pre>"
            f"<div class='jc-card-foot'>protocol={PROTOCOL} · model_pull=false · close={res.get('close', '')}</div>"
            "</div>"
        )
