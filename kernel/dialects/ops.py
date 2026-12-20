#!/usr/bin/env python3
"""Dialect op constructors.
Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

from typing import Any

from kernel.dialects.identity import make_identity

def goldend_receipt(close: str, note: str, rate: float = 0.05) -> dict[str, Any]:
    return {
        "identity": make_identity("goldend", "receipt", ["close", "note"], {"rate": rate, "mint": False}),
        "close": close,
        "note": note,
        "rate": rate,
        "mint": False,
        "socket": False,
        "model_pull": False,
    }

def home_workflow(runtime: str, pin: str = "") -> dict[str, Any]:
    return {
        "identity": make_identity("home", "workflow", ["runtime"], {"pin": pin}),
        "runtime": runtime,
        "pin": pin,
    }

def home_infer(envelope_id: str) -> dict[str, Any]:
    return {
        "identity": make_identity("home", "infer", ["envelope_id"], {}),
        "envelope_id": envelope_id,
    }

def trit_i2s_gemv(name: str, in_f: int, out_f: int, quant: str = "winsor_p95") -> dict[str, Any]:
    return {
        "identity": make_identity("trit", "i2s_gemv", ["a", "x"], {"in": in_f, "out": out_f, "quant": quant}),
        "name": name,
        "in": in_f,
        "out": out_f,
        "quant": quant,
    }

def tritvec_search(query_hex: str, k: int = 5) -> dict[str, Any]:
    return {
        "identity": make_identity("tritvec", "search", ["query"], {"k": k}),
        "query": query_hex,
        "k": k,
    }

def osai_close(prev: str, pack_hex: str, text: str) -> dict[str, Any]:
    return {
        "identity": make_identity("osai", "close", ["prev", "pack", "text"], {}),
        "prev": prev,
        "pack": pack_hex,
        "text": text,
    }
