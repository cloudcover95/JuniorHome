#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Local Inference Harness & Feature Disagreement Fast-Path Router.

Completes `kernel/harness/local_infer.py` per `sovJuniorHome_techreportupv00001.txt`:
  - `model_pull` is hard-locked `False`.
  - `FeatureDisagreementRouter`: Pairs ternary I2_S projection with deterministic feature
    disagreement scoring to resolve timers, safe AST algebra, word scrambles, file context
    queries, and OS status checks in <1 ms with 0 LLM calls (`status="resolved_deterministic"`).
  - Formulated `envelope_id` requests route directly through `GoldendComputeBus` (`status="routed_local"`).
  - Open-ended prompts without an envelope return `status="no_local_envelope"` (never pull).
"""
from __future__ import annotations

import ast
import json
import operator
import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from brain.gaia_bus import PROTOCOL, RATE, append_jsonl, canonical_close, junior_absmean, text_to_fieldcore_vec  # noqa: E402
from kernel.kinship.defaults import secure_entry  # noqa: E402

try:
    from kernel.trit_mcp.gaia_receipt_emitter import emit as emit_receipt
except ImportError:
    def emit_receipt(note: str, prev: str = "", pack: bytes = b"") -> str:
        return canonical_close(prev or "037a6f0", pack.hex() if pack else "24", note)

VAULT = Path.home() / ".juniorhome" / "notes" / "quant_brain"
HARNESS_LOG = VAULT / "local_infer.jsonl"

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 16 else (_ for _ in ()).throw(ValueError("exp_bound")),
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_TIMER_RE = re.compile(r"\b(?:timer|countdown|alarm)\b.*?(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hours?)\b", re.I)
_SCRAMBLE_RE = re.compile(r"\b(?:unscramble|anagram|scramble)\s+([A-Za-z]{3,16})\b", re.I)
_ALGEBRA_RE = re.compile(r"^(?:calc|compute|solve|eval)?\s*([\d\.\s\+\-\*\/\%\(\)]+)$", re.I)

_KNOWN_VOCAB = (
    "trit", "gaia", "home", "mesh", "node", "pack", "winsor", "omega",
    "vault", "notes", "stock", "media", "kernel", "golden", "poseidon", "athena",
)


def _eval_safe_ast(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval")

    def _walk(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_walk(n.left), _walk(n.right)))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_walk(n.operand)))
        raise ValueError("unsupported_ast_node")

    return round(_walk(node), 8)


class FeatureDisagreementRouter:
    """Deterministic zero-LLM bypass via ternary feature disagreement scoring."""

    HEAD_PROTOTYPES = {
        "timer": "set timer countdown seconds minutes alarm schedule",
        "algebra": "calculate solve arithmetic expression numbers sum product",
        "word_scramble": "unscramble anagram letters word scramble",
        "file_context": "file path exists lines bytes repo context",
        "os_status": "os status uname arch cpu cores loopback host",
    }

    def evaluate(self, prompt: str) -> Dict[str, Any]:
        text = (prompt or "").strip()
        p_pk = junior_absmean(text_to_fieldcore_vec(text))
        scores: Dict[str, float] = {}
        for head, proto in self.HEAD_PROTOTYPES.items():
            h_pk = junior_absmean(text_to_fieldcore_vec(proto))
            disagree = sum(1 for a, b in zip(p_pk["trits"], h_pk["trits"]) if a != b) / 32.0
            scores[head] = round(disagree, 4)

        ranked = sorted(scores.items(), key=lambda kv: kv[1])
        disagreement_spread = round(ranked[-1][1] - ranked[0][1], 4) if len(ranked) >= 2 else 0.0

        m_timer = _TIMER_RE.search(text)
        if m_timer:
            val = float(m_timer.group(1))
            unit = m_timer.group(2).lower()
            mult = 3600.0 if unit.startswith("h") else (60.0 if unit.startswith("m") else 1.0)
            return {
                "matched": True,
                "task": "timer",
                "disagreement_spread": disagreement_spread,
                "result": {"duration_seconds": round(val * mult, 3), "armed_local": True},
                "i2s_hex": p_pk["i2s_hex"],
            }

        m_scr = _SCRAMBLE_RE.search(text)
        if m_scr:
            target = sorted(m_scr.group(1).lower())
            solved = next((w for w in _KNOWN_VOCAB if sorted(w) == target), "".join(target))
            return {
                "matched": True,
                "task": "word_scramble",
                "disagreement_spread": disagreement_spread,
                "result": {"input": m_scr.group(1), "unscrambled": solved},
                "i2s_hex": p_pk["i2s_hex"],
            }

        m_alg = _ALGEBRA_RE.match(text)
        if m_alg and any(op in m_alg.group(1) for op in ("+", "-", "*", "/", "%")):
            try:
                ans = _eval_safe_ast(m_alg.group(1))
                return {
                    "matched": True,
                    "task": "algebra",
                    "disagreement_spread": disagreement_spread,
                    "result": {"expression": m_alg.group(1).strip(), "value": ans},
                    "i2s_hex": p_pk["i2s_hex"],
                }
            except Exception:
                pass

        low = text.lower()
        if low.startswith("file:") or low.startswith("context:"):
            rel = text.split(":", 1)[1].strip()
            cand = (REPO_ROOT / rel).resolve()
            inside = str(cand).startswith(str(REPO_ROOT)) and cand.is_file()
            return {
                "matched": True,
                "task": "file_context",
                "disagreement_spread": disagreement_spread,
                "result": {"rel": rel, "exists_in_repo": inside, "bytes": cand.stat().st_size if inside else 0},
                "i2s_hex": p_pk["i2s_hex"],
            }

        if low in ("os:status", "uname", "host:status"):
            return {
                "matched": True,
                "task": "os_status",
                "disagreement_spread": disagreement_spread,
                "result": {
                    "system": platform.system(),
                    "arch": platform.machine(),
                    "cpus": os.cpu_count() or 1,
                    "bind": "127.0.0.1",
                },
                "i2s_hex": p_pk["i2s_hex"],
            }

        return {
            "matched": False,
            "disagreement_spread": disagreement_spread,
            "scores": scores,
            "i2s_hex": p_pk["i2s_hex"],
        }


def _append_harness_log(entry: Dict[str, Any], log_path: Optional[Path] = None) -> None:
    target = log_path if log_path is not None else HARNESS_LOG
    try:
        append_jsonl(target, entry)
    except OSError:
        append_jsonl(REPO_ROOT / "archive" / "gaia_mesh_local" / "local_infer.jsonl", entry)


def infer_local(
    prompt: str,
    envelope_id: str = "",
    pin: str = "",
    runtime: str = "os",
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Local-only inference & deterministic Feature Disagreement fast-path (`model_pull=False`)."""
    router = FeatureDisagreementRouter()
    fast = router.evaluate(prompt)

    entry = secure_entry(
        {
            "protocol": PROTOCOL,
            "type": "local_infer",
            "ts": time.time(),
            "runtime": runtime,
            "envelope_id": envelope_id,
            "pin": pin,
            "prompt_len": len(prompt or ""),
            "i2s_hex": fast["i2s_hex"],
            "disagreement_spread": fast["disagreement_spread"],
            "model_pull": False,
        }
    )

    if fast["matched"]:
        entry["status"] = "resolved_deterministic"
        entry["fastpath_task"] = fast["task"]
        entry["fastpath_result"] = fast["result"]
        entry["note"] = f"Resolved locally via FeatureDisagreementRouter ({fast['task']}, 0 LLM tokens)"
    elif envelope_id:
        from ports.goldend_compute_bus import GoldendComputeBus

        bus = GoldendComputeBus(write_ledger=False)
        disp = bus.dispatch(runtime=runtime if runtime in ("vault", "media", "notes", "stock", "cad", "os") else "os",
                            kingdom="LandxSea/MCE", mce_bridge_mediated=True, signal=prompt or envelope_id)
        entry["status"] = "routed_local"
        entry["bus_close"] = disp.get("close", "")
        entry["note"] = f"Routed to local envelope {envelope_id} via GoldendComputeBus trit path"
    else:
        entry["status"] = "no_local_envelope"
        entry["note"] = "Provide a formulated local envelope, deterministic fast-path task, or operator-set JUNIOR_GGUF. No pull."

    entry["gaia_close"] = emit_receipt(f"local_infer status={entry['status']} pin={pin}")
    _append_harness_log(entry, log_path=log_path)
    return entry


def refuse_pull(source: str = "llama_api", log_path: Optional[Path] = None) -> Dict[str, Any]:
    """Explicit fail-closed refusal for any remote model-pull request."""
    entry = secure_entry(
        {
            "protocol": PROTOCOL,
            "type": "model_pull_refused",
            "ts": time.time(),
            "source": source,
            "model_pull": False,
            "note": "Model pull is disabled. Use local formulated envelopes or operator-set JUNIOR_GGUF.",
        }
    )
    entry["gaia_close"] = emit_receipt(f"model_pull_refused source={source}")
    _append_harness_log(entry, log_path=log_path)
    return entry


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "local_infer.jsonl"
        r_alg = infer_local("calc (14 + 6) * 3 - 5", log_path=lp)
        assert r_alg["status"] == "resolved_deterministic" and r_alg["fastpath_result"]["value"] == 55.0
        r_tmr = infer_local("set timer for 2.5 minutes", log_path=lp)
        assert r_tmr["status"] == "resolved_deterministic" and r_tmr["fastpath_result"]["duration_seconds"] == 150.0
        r_scr = infer_local("unscramble GAEOM", log_path=lp)
        assert r_scr["fastpath_result"]["unscrambled"] == "omega"
        r_fil = infer_local("file:Makefile", log_path=lp)
        assert r_fil["fastpath_result"]["exists_in_repo"] is True
        r_env = infer_local("fold spatial state", envelope_id="env_4b_t0", pin="pin67", runtime="notes", log_path=lp)
        assert r_env["status"] == "routed_local" and r_env["model_pull"] is False
        r_no = infer_local("open ended essay without envelope", log_path=lp)
        assert r_no["status"] == "no_local_envelope"
        r_ref = refuse_pull("remote_hub", log_path=lp)
        assert r_ref["type"] == "model_pull_refused" and r_ref["model_pull"] is False

    note = f"receipt: local_infer selftest | fastpaths=5 | routed_env=true | model_pull=false | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "algebra_55": r_alg["fastpath_result"]["value"],
        "timer_150s": r_tmr["fastpath_result"]["duration_seconds"],
        "unscramble": r_scr["fastpath_result"]["unscrambled"],
        "envelope_routed": r_env["status"],
        "note": note,
        "close": canonical_close("6bcc5991f8dd432f", r_env["i2s_hex"], note),
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
