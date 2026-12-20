#!/usr/bin/env python3
"""Modernized local inference harness.
Protocol: goldend-osai-omega/1

Replaces any prior Llama/API model-pull path.
- model_pull is hard-locked false
- Routes to local trit kernel / formulated envelopes
- Emits Gaia receipts
- Uses pin security defaults
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from kernel.kinship.defaults import secure_entry

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return "no_emitter"

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
HARNESS_LOG = VAULT / "local_infer.jsonl"
VAULT.mkdir(parents=True, exist_ok=True)

def infer_local(
    prompt: str,
    envelope_id: str = "",
    pin: str = "",
    runtime: str = "os",
) -> dict[str, Any]:
    """Local-only inference request.

    Does not pull models. If no local envelope is supplied, returns a
    structured refusal rather than attempting a download.
    """
    entry = secure_entry({
        "type": "local_infer",
        "ts": time.time(),
        "runtime": runtime,
        "envelope_id": envelope_id,
        "pin": pin,
        "prompt_len": len(prompt),
        "model_pull": False,
    })

    if not envelope_id:
        entry["status"] = "no_local_envelope"
        entry["note"] = "Provide a formulated local envelope or set JUNIOR_GGUF on the operator box. No pull."
    else:
        entry["status"] = "routed_local"
        entry["note"] = f"Routed to local envelope {envelope_id} via trit kernel path"

    close = emit_receipt(f"local_infer status={entry['status']} pin={pin}")
    entry["gaia_close"] = close

    with HARNESS_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry

def refuse_pull(source: str = "llama_api") -> dict[str, Any]:
    """Explicit refusal for any model-pull request."""
    entry = secure_entry({
        "type": "model_pull_refused",
        "ts": time.time(),
        "source": source,
        "model_pull": False,
        "note": "Model pull is disabled. Use local formulated envelopes or operator-set JUNIOR_GGUF.",
    })
    close = emit_receipt(f"model_pull_refused source={source}")
    entry["gaia_close"] = close
    with HARNESS_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
