# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Declarative Compute-Head Registry & Governor-Aware Task Resolver (Python 3.9+ safe)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import HOME_ROOT, PROTOCOL, RATE, canonical_close  # noqa: E402

DEFAULT_CONFIG = HOME_ROOT / "config" / "compute_heads.toml"
GOV_RANK = {"LOW_POWER_SURVIVAL": 0, "THERMAL_GUARD": 1, "NOMINAL": 2}
_HEAVY_CAD_TASKS = {"cad_refine", "cad_to_print", "slice_goo", "stage_sdcp_v3"}


def _parse_toml_scalar(raw: str) -> Any:
    s = raw.strip()
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    if s.startswith("'") and s.endswith("'"):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_parse_toml_scalar(part) for part in inner.split(",") if part.strip()]
    return s


def _parse_toml_stdlib_fallback(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    cur: Dict[str, Any] = root
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("[") and ln.endswith("]"):
            keys = [k.strip() for k in ln[1:-1].split(".") if k.strip()]
            cur = root
            for k in keys:
                cur = cur.setdefault(k, {})
            continue
        if "=" in ln:
            k, v = ln.split("=", 1)
            cur[k.strip()] = _parse_toml_scalar(v)
    return root


def load_head_registry(config_path: Path = DEFAULT_CONFIG) -> Dict[str, Any]:
    cfg = Path(config_path)
    if not cfg.is_file():
        raise FileNotFoundError(f"missing compute_heads registry: {cfg}")
    raw_text = cfg.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]

        data = tomllib.loads(raw_text)
    except ModuleNotFoundError:
        data = _parse_toml_stdlib_fallback(raw_text)
    if data.get("svd_policy") != "removed":
        raise ValueError("chronus_veto: compute_heads.toml must declare svd_policy = 'removed'")
    if data.get("bind_host") != "127.0.0.1":
        raise ValueError("chronus_veto: compute_heads.toml must bind strictly to 127.0.0.1")
    return data


def resolve_head_for_task(
    task_kind: str,
    governor_state: str = "NOMINAL",
    requested_svd: bool = False,
    config_path: Path = DEFAULT_CONFIG,
) -> Dict[str, Any]:
    if requested_svd:
        return {"ok": False, "error": "chronus_veto: SVD removed; pure trit-pack scoring only"}
    if governor_state not in GOV_RANK:
        return {"ok": False, "error": f"unknown_governor_state: {governor_state}"}

    reg = load_head_registry(config_path)
    cur_rank = GOV_RANK[governor_state]
    matched: List[Tuple[str, Dict[str, Any]]] = []
    blocked: List[Dict[str, str]] = []

    for head_id, spec in reg.get("heads", {}).items():
        if task_kind in spec.get("tasks", []):
            req_state = str(spec.get("min_governor", "NOMINAL"))
            if cur_rank >= GOV_RANK.get(req_state, 2):
                matched.append((head_id, spec))
            else:
                blocked.append({"head": head_id, "required_governor": req_state})

    if matched:
        chosen_id, chosen_spec = matched[0]
        return {
            "ok": True,
            "protocol": PROTOCOL,
            "task_kind": task_kind,
            "governor_state": governor_state,
            "selected_head": chosen_id,
            "degraded_to_fallback": False,
            "spec": chosen_spec,
            "blocked_by_envelope": blocked,
        }

    if task_kind in _HEAVY_CAD_TASKS:
        return {
            "ok": False,
            "protocol": PROTOCOL,
            "task_kind": task_kind,
            "governor_state": governor_state,
            "error": f"envelope_throttled: {task_kind} requires NOMINAL governor",
            "blocked_by_envelope": blocked,
        }

    return {
        "ok": True,
        "protocol": PROTOCOL,
        "task_kind": task_kind,
        "governor_state": governor_state,
        "selected_head": "bitnet_mlx_t2",
        "degraded_to_fallback": True,
        "spec": reg["heads"]["bitnet_mlx_t2"],
        "blocked_by_envelope": blocked,
    }


def selftest() -> Dict[str, Any]:
    reg = load_head_registry()
    head_count = len(reg.get("heads", {}))
    assert head_count == 8
    r_cad_surv = resolve_head_for_task("cad_to_print", "LOW_POWER_SURVIVAL")
    assert r_cad_surv["ok"] is False
    r_plan_surv = resolve_head_for_task("structured_plan", "LOW_POWER_SURVIVAL")
    assert r_plan_surv["ok"] is True and r_plan_surv["selected_head"] == "bitnet_mlx_t2" and r_plan_surv["degraded_to_fallback"] is True
    r_svd = resolve_head_for_task("trit_rank", "NOMINAL", requested_svd=True)
    assert r_svd["ok"] is False
    r_temp = resolve_head_for_task("durable_workflow", "LOW_POWER_SURVIVAL")
    assert r_temp["ok"] is True and r_temp["selected_head"] == "temporal_durable"
    r_ap = resolve_head_for_task("trigger_action_flow", "LOW_POWER_SURVIVAL")
    assert r_ap["ok"] is True and r_ap["selected_head"] == "activepieces_flows"

    note = f"receipt: compute_head_registry selftest | heads={head_count} | tripack=true | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "head_count": head_count,
        "heads": sorted(reg["heads"].keys()),
        "cad_throttled_low_power": True,
        "plan_degraded_to_t2": True,
        "svd_veto_ok": True,
        "note": note,
        "close": canonical_close("cd6846b", f"{head_count:04x}", note),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorHome Compute-Head Registry")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(selftest(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
