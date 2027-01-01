#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Package sync of JuniorStock engine/advisor_byom.py.

Bring-your-own-model advisor surface (stage151, 2026-12-31).

JuniorCloud ships the tool, never the call: descriptive fields in
(sovereign velocity/acceleration/z-score/phase/polyp, consensus
agreement, coral b0/b1, trit I2_S display), the operator's own
model decides locally, operator direction trit out. No default
model, no shipped thresholds mapping fields to a direction, no
unique/personalized calls, no advice, no broker execution.
Registry32 variables are shown in every packet (name, value,
default, label default|candidate|sealed, source) with the resolved
snapshot sealed by variables_close; sealed changes raise in
arch_registry. JuniorGuard Flagstaff pore must ALLOW (6-vote AND,
v1_-v6_) before an operator model is invoked; missing votes
abstain, any false denies, model not invoked either way.
Records are close-linked sha256 close_256 + prev_close with caller
source+timestamp (Chronos canonical, no wall clock in seal),
operator_call_local_only=true, advice=false, executed=false,
shipped_calls=false, flags sealed false in registry32. Outcome
scoring keeps abstained/unscored in denominators; no track-record
claim without the outcome ledger. Paper tracking only, caps
250/1000 sealed. This module does no I/O. MIT.
Primary: JuniorStock slot10; JuniorHome is package sync.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Callable, Dict, List, Optional

try:
    from kernel.ui.arch_registry import (
        REGISTRY, VariableViolation, chronos_stamp, flagstaff_pore,
        mem_ledger_record, resolve_vars, snapshot_close)
    from kernel.ui.profit_oracle_tracking import (
        GENESIS_PREV, PaperLedger, score_outcomes, verify_chain)
except ImportError:  # flat import when module dir is on sys.path
    from arch_registry import (  # type: ignore
        REGISTRY, VariableViolation, chronos_stamp, flagstaff_pore,
        mem_ledger_record, resolve_vars, snapshot_close)
    from profit_oracle_tracking import (  # type: ignore
        GENESIS_PREV, PaperLedger, score_outcomes, verify_chain)

AUDIT_DATE = "2026-12-31"
SCHEMA = "juniorstock-advisor-byom/1"
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\- ]{0,79}$")
_OPERATOR_KEYS = {"model_id", "model_version", "direction_trit",
                   "confidence_milli", "rationale_label"}


class OperatorModelViolation(RuntimeError):
    pass


def registry32_shown(overrides: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    """All 32 controlled variables, shown with labels and sources."""
    snap = resolve_vars(overrides)
    shown = [{"name": name, "value": snap[name], "default": default,
               "label": label, "source": source}
             for name, (default, _allowed, label, source)
             in REGISTRY.items()]
    return {"registry_size": len(shown), "variables": shown,
             "variables_close": snapshot_close(snap)}


def descriptive_packet(symbol: str, closes: List[float], source: str,
                       timestamp: str,
                       overrides: Optional[Dict[str, Any]] = None,
                       votes: Optional[Dict[str, Any]] = None
                       ) -> Dict[str, Any]:
    """Descriptive fields in; contains no direction recommendation
    from JuniorCloud (direction_trit in the descriptive record is
    the velocity-sign field, labelled descriptive_only)."""
    descriptive = mem_ledger_record(symbol, closes, source, timestamp,
                                    overrides, votes)
    return {"schema": SCHEMA, "kind": "descriptive_packet",
             "symbol": symbol.upper(), "source": source,
             "chronos": chronos_stamp(timestamp),
             "descriptive": descriptive,
             "registry32": registry32_shown(overrides),
             "pore": descriptive["pore"],
             "descriptive_only": True, "advice": False,
             "shipped_calls": False, "executed": False}


def _validate_operator_output(out: Any) -> Dict[str, Any]:
    if not isinstance(out, dict):
        raise OperatorModelViolation("operator model must return dict")
    if set(out) != _OPERATOR_KEYS:
        raise OperatorModelViolation(
            f"operator output keys must be {sorted(_OPERATOR_KEYS)}")
    for key in ("model_id", "model_version", "rationale_label"):
        if not isinstance(out[key], str) or not _LABEL.match(out[key]):
            raise OperatorModelViolation(f"{key} label invalid")
    direction = out["direction_trit"]
    if isinstance(direction, bool) or direction not in (-1, 0, 1):
        raise OperatorModelViolation("direction_trit must be -1|0|1")
    conf = out["confidence_milli"]
    if isinstance(conf, bool) or not isinstance(conf, int) \
            or not 0 <= conf <= 1000:
        raise OperatorModelViolation("confidence_milli must be 0..1000")
    return dict(out)


def _seal(record: Dict[str, Any]) -> Dict[str, Any]:
    record["close_256"] = hashlib.sha256(json.dumps(
        record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    record["close"] = record["close_256"][:16]
    return record


def run_operator_model(packet: Dict[str, Any],
                       model: Optional[Callable[[Dict[str, Any]],
                                                Dict[str, Any]]] = None,
                       prev_close: str = GENESIS_PREV,
                       paper: Optional[PaperLedger] = None,
                       paper_notional: Optional[float] = None
                       ) -> Dict[str, Any]:
    """Invoke the operator's own model locally, or abstain.

    model=None abstains (no shipped default). Pore must ALLOW or
    the model is not invoked. The operator direction is recorded
    as the operator's, local only; nothing executes.
    """
    if packet.get("schema") != SCHEMA \
            or packet.get("kind") != "descriptive_packet":
        raise OperatorModelViolation("not an advisor descriptive packet")
    descriptive = packet["descriptive"]
    pore = packet["pore"]
    operator_call = None
    model_invoked = False
    if model is None:
        status, reason = "abstain", "no operator model supplied"
    elif pore["pore"] != "ALLOW":
        status, reason = "abstain", f"pore {pore['pore']}"
    elif descriptive["status"] != "described":
        status, reason = "abstain", descriptive["reason"]
    else:
        operator_call = _validate_operator_output(
            model(copy.deepcopy(packet)))
        model_invoked = True
        if operator_call["direction_trit"] == 0:
            status, reason = "abstain", "operator direction trit 0"
        else:
            status, reason = "described", None
    paper_result = None
    if paper is not None and paper_notional is not None \
            and status == "described":
        paper_result = paper.record(packet["symbol"], paper_notional)
    record: Dict[str, Any] = {
        "schema": SCHEMA, "kind": "operator_record",
        "symbol": packet["symbol"], "source": packet["source"],
        "chronos": packet["chronos"], "status": status,
        "reason": reason, "model_invoked": model_invoked,
        "operator_call": operator_call,
        "direction_trit": (operator_call["direction_trit"]
                           if operator_call else 0),
        "reference_close": descriptive["reference_close"],
        "descriptive_close": descriptive["close_256"],
        "variables_close": packet["registry32"]["variables_close"],
        "registry_size": packet["registry32"]["registry_size"],
        "pore": pore, "paper": paper_result,
        "operator_call_local_only": True, "shipped_calls": False,
        "descriptive_only": True, "advice": False, "executed": False,
        "audit_date": AUDIT_DATE, "evidence": "measured-here",
        "prev_close": prev_close,
    }
    return _seal(record)


def score_operator_outcomes(records: List[Dict[str, Any]],
                            realized_close: Dict[str, Optional[float]]
                            ) -> Dict[str, Any]:
    """Hit/coverage/abstention for operator records; denominators
    keep abstained and unscored records, never dropped silently."""
    return score_outcomes(records, realized_close)


__all__ = ["SCHEMA", "OperatorModelViolation", "VariableViolation",
           "registry32_shown", "descriptive_packet",
           "run_operator_model", "score_operator_outcomes",
           "verify_chain", "PaperLedger", "GENESIS_PREV"]
