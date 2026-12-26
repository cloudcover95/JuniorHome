# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Registry-remainder + non-registry-tree bridge into tri-packing + hash-seal.

Audit: which pin:live registry modules have an in-tree JuniorHome binding,
which are remainder (keyword/sibling-only), which in-tree trees are not in
the registry. Bridge: every remainder module and every non-registry tree
(app, blender_ext, cad, catalog, junioros, native, packs, surfaces,
trit_mcp; runtime=os, pin_status=pin:probe-only) gets the same deterministic
inference pass — text_to_fieldcore_vec -> Winsor-P95 junior_absmean I2_S
pack -> stellation vault smash (10 stellations, TOP3 triad) -> web3node
viewports -> Goldend receipt, rate=0.05, close=canonical_close(prev,
pack_hex, structured note). "Minting" here is receipt close sealing only:
FLAGS mint/socket/fetch/model_pull stay False, no chain, no network,
loopback doctrine unchanged. compute_stack_status() summarises the
tri_pack_status() surface plus JuniorMCE pillars and envelope/governor
presence with write_ledger=False everywhere; it deliberately does not call
tri_pack_status() itself, because that probes Temporal/Activepieces over
loopback sockets, which would break the no-network rule.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST, FLAGS, HOME_ROOT, PROTOCOL, RATE, canonical_close,
    junior_absmean, text_to_fieldcore_vec,
)
from brain.stellation_gravity import TOP3_TRIAD, run_vault_smash  # noqa: E402
from web3node.inference_viewports import compute_web3node_viewports  # noqa: E402

GENESIS = "0" * 16
NON_REGISTRY_TREES = ("app", "blender_ext", "cad", "catalog", "junioros",
                      "native", "packs", "surfaces", "trit_mcp")


def audit_registry(home_root: Path = HOME_ROOT) -> Dict[str, Any]:
    reg = json.loads((home_root / "catalog" / "repos.json").read_text(encoding="utf-8"))
    rows = []
    for entry in reg["repos"]:
        tokens = str(entry.get("dir", "")).split()
        binding = [t for t in tokens if (home_root / t).exists()]
        rows.append({**entry, "binding_files": binding,
                     "bound_in_tree": bool(binding)})
    live = [r for r in rows if r["pin_status"] == "pin:live"]
    remainder = [r for r in live if not r["bound_in_tree"]]
    return {
        "protocol": reg["protocol"],
        "registry_count": len(rows),
        "core": reg["core"],
        "live_count": len(live),
        "bound_live": [r["name"] for r in live if r["bound_in_tree"]],
        "remainder_live": [r["name"] for r in remainder],
        "remainder": remainder,
        "non_live": [{"name": r["name"], "pin_status": r["pin_status"]}
                     for r in rows if r["pin_status"] != "pin:live"],
        "non_registry_trees": [t for t in NON_REGISTRY_TREES
                               if (home_root / t).is_dir()],
        "companion_overlays": reg.get("companion_overlays", []),
        "rows": rows,
    }


def bridge_module(entry: Dict[str, Any], prev: str = GENESIS) -> Dict[str, Any]:
    """One deterministic tri-pack inference pass + Goldend hash-seal receipt.

    Registry entries carry slot/image/dir; non-registry trees synthesise
    slot="tree:<name>", image="tree", dir="<name>" so the pass, the
    structured note, and the canonical_close seal are identical in shape.
    """
    signal_text = (f"{entry['name']} {entry['runtime']} "
                   f"{entry.get('image', 'tree')} "
                   f"{entry['pin_status']} {entry.get('dir', '')}")
    vec = text_to_fieldcore_vec(signal_text)
    pack = junior_absmean(vec)
    smash = run_vault_smash(vec, prev_tip=prev)
    viewports = compute_web3node_viewports(vec, write_ledger=False)
    # Structured note, unchanged for registry entries (preserves the
    # documented remainder chain tip); trees differ only by slot=tree:<name>.
    note = (f"tri_pack_bridge {entry['name']} slot={entry.get('slot')} "
            f"runtime={entry['runtime']} i2s={pack['i2s_hex']}")
    close = canonical_close(prev, pack["i2s_hex"], note)
    return {
        "name": entry["name"], "slot": entry.get("slot"),
        "dir": entry.get("dir", ""),
        "runtime": entry["runtime"], "pin_status": entry["pin_status"],
        "pack": {"i2s_hex": pack["i2s_hex"], "scale": pack["scale"],
                 "energy": pack["energy"], "active": pack["active"],
                 "n": pack["n"], "tier": pack["tier"]},
        "stellations": {
            "clones": len(smash.get("stellation_clones", {})),
            "top3_triad": list(TOP3_TRIAD),
            "matrix_modes_i2s": {m: v["i2s_hex"]
                                 for m, v in smash["matrix_modes"].items()},
        },
        "viewports": {"ok": viewports["ok"],
                      "keys": viewports["viewport_keys"],
                      "svd_removed": viewports["svd_removed"]},
        "receipt": {
            "protocol": PROTOCOL, "wire": "junior://osai/gaia.system",
            "rate": RATE, "note": note, "prev": prev,
            "pack_hex": pack["i2s_hex"], "i2s_hex": pack["i2s_hex"],
            "model_pull": False, "train": False,
            "flags": dict(FLAGS), "close": close,
        },
    }


def bridge_remainder(home_root: Path = HOME_ROOT) -> Dict[str, Any]:
    audit = audit_registry(home_root)
    prev, bridged = GENESIS, []
    for entry in audit["remainder"]:
        result = bridge_module(entry, prev=prev)
        bridged.append(result)
        prev = result["receipt"]["close"]
    return {
        "protocol": PROTOCOL, "rate": RATE, "flags": dict(FLAGS),
        "live_count": audit["live_count"],
        "bound_live": audit["bound_live"],
        "remainder_live": audit["remainder_live"],
        "non_registry_trees": audit["non_registry_trees"],
        "bridged": bridged, "chain_tip": prev,
        "chain_verified": verify_chain(bridged),
    }


def bridge_non_registry_trees(home_root: Path = HOME_ROOT) -> Dict[str, Any]:
    """Same deterministic pass for the 9 in-tree trees absent from the registry.

    Each present tree is bridged as runtime=os, pin_status=pin:probe-only
    (probe/seal only, never built or launched), chained in
    NON_REGISTRY_TREES order from GENESIS. py_files is reported metadata
    only; it is not part of the signal, note, or seal.
    """
    prev, bridged, missing = GENESIS, [], []
    for tree in NON_REGISTRY_TREES:
        tree_dir = home_root / tree
        if not tree_dir.is_dir():
            missing.append(tree)
            continue
        entry = {"name": tree, "slot": f"tree:{tree}", "runtime": "os",
                 "image": "tree", "pin_status": "pin:probe-only",
                 "dir": tree}
        result = bridge_module(entry, prev=prev)
        result["tree"] = tree
        result["py_files"] = sum(
            1 for p in tree_dir.rglob("*.py") if "__pycache__" not in p.parts)
        bridged.append(result)
        prev = result["receipt"]["close"]
    return {
        "protocol": PROTOCOL, "rate": RATE, "flags": dict(FLAGS),
        "runtime": "os", "pin_status": "pin:probe-only",
        "trees": [b["tree"] for b in bridged],
        "missing_trees": missing,
        "bridged": bridged, "chain_tip": prev,
        "chain_verified": verify_chain(bridged),
    }


def compute_stack_status(home_root: Path = HOME_ROOT) -> Dict[str, Any]:
    """Tri-pack + JuniorMCE + envelope/governor status, no network.

    Summarises the tri_pack_status() surface (protocol/bind_host/rate/flags,
    JuniorMCE module+pillars, Temporal/Activepieces presence, MCP toolkit
    count, pieces) without calling it: tri_pack_status() probes both
    services over loopback sockets, so presence here is import/file based
    and reachable stays None with probe_skipped=True. JuniorMCE pillars are
    evaluated on throwaway temp mesh/vault dirs and every callee gets
    write_ledger=False (hub, MCE contract, governor; envelope audit gets
    write_dropin_dir=None), so nothing is written and no socket is opened.
    """
    from brain.mce_contract import evaluate_mce_contract
    from junioros.compute_envelope import run_negative_capability_audit
    from junioros.thermal_power_governor import evaluate_thermal_power_envelope
    from ports.workflows import tri_pack_orchestrator
    from ports.workflows.activepieces_trit_flows import ActivepiecesTritHub

    hub = ActivepiecesTritHub(write_ledger=False)
    with tempfile.TemporaryDirectory() as td:
        mesh_dir, vault_dir = Path(td) / "gaia_mesh", Path(td) / "vault"
        mesh_dir.mkdir(parents=True)
        vault_dir.mkdir(parents=True)
        mce = evaluate_mce_contract(mesh_dir, vault_dir, write_ledger=False)
        envelope = run_negative_capability_audit(
            mesh_dir, vault_dir, write_dropin_dir=None)
    governor = evaluate_thermal_power_envelope(write_ledger=False)
    pillars = {name: {"ok": bool(p["ok"]), **{k: v for k, v in p.items()
                                              if k != "ok"}}
               for name, p in mce["pillars"].items()}
    votes = mce["flagstaff_6_votes"]
    ok = (all(p["ok"] for p in pillars.values())
          and bool(mce["flagstaff_and_pass"])
          and bool(envelope["all_negative_tests_pass"])
          and callable(tri_pack_orchestrator.tri_pack_status)
          and all(FLAGS[k] is False
                  for k in ("mint", "socket", "fetch", "model_pull")))
    note = (f"tri_pack_bridge compute_stack pillars="
            f"{','.join(f'{k}:{int(v['ok'])}' for k, v in pillars.items())} "
            f"votes={sum(votes.values())}/{len(votes)} "
            f"envelope={int(envelope['all_negative_tests_pass'])} "
            f"governor={governor['governor_state']} "
            f"pieces={len(hub.pieces)} mcp_tools={len(hub.as_mcp_tools())} "
            f"network=0 rate={RATE}")
    return {
        "protocol": PROTOCOL, "rate": RATE, "flags": dict(FLAGS),
        "network": False, "write_ledger": False, "ok": ok,
        "tri_pack": {
            "source": "ports.workflows.tri_pack_orchestrator.tri_pack_status",
            "called": False, "probe_skipped": True,
            "reason": "tri_pack_status probes loopback sockets; no-network",
            "bind_host": BIND_HOST,
            "juniormce": {"module": "brain.mce_contract",
                          "pillars": ["mesh", "compute", "envelope"]},
            "temporal": {
                "module": "ports.workflows.temporal_trit_durable",
                "present": (home_root / "ports" / "workflows"
                            / "temporal_trit_durable.py").is_file(),
                "probe_skipped": True, "reachable": None},
            "activepieces": {
                "module": "ports.workflows.activepieces_trit_flows",
                "present": (home_root / "ports" / "workflows"
                            / "activepieces_trit_flows.py").is_file(),
                "probe_skipped": True, "reachable": None},
            "mcp_toolkit_count": len(hub.as_mcp_tools()),
            "pieces": sorted(hub.pieces.keys()),
        },
        "juniormce": {
            "module": "brain.mce_contract", "pillars": pillars,
            "flagstaff_6_votes": votes,
            "votes_passed": sum(1 for v in votes.values() if v),
            "flagstaff_and_pass": bool(mce["flagstaff_and_pass"]),
            "ledgers_registered": mce["ledgers_registered"],
            "close": mce["close"],
        },
        "envelope": {
            "module": "junioros.compute_envelope", "present": True,
            "all_negative_tests_pass": envelope["all_negative_tests_pass"],
            "blocked_verified_count": envelope["blocked_verified_count"],
            "blocked_total": envelope["blocked_total"],
            "allowed_verified": envelope["allowed_verified"],
            "flags_ok": envelope["flags_ok"],
            "overlay_contract": envelope["overlay_contract"],
            "rlimit_plan": envelope["rlimit_plan"],
        },
        "governor": {
            "module": "junioros.thermal_power_governor", "present": True,
            "governor_state": governor["governor_state"],
            "envelope": governor["envelope"],
            "svd_removed": governor["svd_removed"],
        },
        "note": note,
        "close": canonical_close(mce["close"],
                                 envelope["receipt"]["sha256"][:16], note),
    }


def verify_chain(bridged: List[Dict[str, Any]]) -> bool:
    prev = GENESIS
    for item in bridged:
        receipt = item["receipt"]
        if receipt["prev"] != prev:
            return False
        if receipt["close"] != canonical_close(prev, receipt["pack_hex"],
                                               receipt["note"]):
            return False
        if receipt["rate"] != RATE or RATE != 0.05:
            return False
        if any(receipt["flags"].get(k) is not False
               for k in ("mint", "socket", "fetch", "model_pull")):
            return False
        prev = receipt["close"]
    return True


def _assert_flags_locked(flags: Dict[str, Any]) -> None:
    for key in ("mint", "socket", "fetch", "model_pull"):
        assert flags[key] is False, f"flag {key} must stay False"


def selftest() -> Dict[str, Any]:
    result = bridge_remainder()
    trees = bridge_non_registry_trees()
    stack = compute_stack_status()
    assert RATE == 0.05 and PROTOCOL == "goldend-osai-omega/1"
    for section in (result, trees, stack):
        assert section["rate"] == 0.05
        _assert_flags_locked(section["flags"])
    assert result["chain_verified"], "remainder hash-seal chain must verify"
    assert trees["chain_verified"], "non-registry hash-seal chain must verify"
    assert trees["trees"] == list(NON_REGISTRY_TREES), trees["trees"]
    assert trees["missing_trees"] == []
    assert bridge_non_registry_trees()["chain_tip"] == trees["chain_tip"], \
        "non-registry chain tip must be deterministic"
    for bridged in (result["bridged"], trees["bridged"]):
        assert all(b["viewports"]["ok"] for b in bridged)
        assert all(b["stellations"]["clones"] == 10 for b in bridged)
        for b in bridged:
            _assert_flags_locked(b["receipt"]["flags"])
            assert b["receipt"]["rate"] == 0.05
            assert len(b["receipt"]["close"]) == 16
    assert all(b["runtime"] == "os" and b["pin_status"] == "pin:probe-only"
               for b in trees["bridged"])
    assert stack["ok"] and stack["network"] is False
    assert stack["write_ledger"] is False
    assert stack["tri_pack"]["called"] is False
    assert stack["tri_pack"]["probe_skipped"] is True
    assert stack["tri_pack"]["temporal"]["present"]
    assert stack["tri_pack"]["activepieces"]["present"]
    assert stack["tri_pack"]["temporal"]["reachable"] is None
    assert stack["tri_pack"]["activepieces"]["reachable"] is None
    pillars = stack["juniormce"]["pillars"]
    assert set(pillars) == {"mesh", "compute", "envelope"}
    assert all(p["ok"] for p in pillars.values())
    assert stack["juniormce"]["flagstaff_and_pass"]
    assert stack["juniormce"]["votes_passed"] == 6
    assert stack["envelope"]["present"]
    assert stack["envelope"]["all_negative_tests_pass"]
    assert stack["governor"]["present"] and stack["governor"]["governor_state"]
    assert len(stack["close"]) == 16
    return {"ok": True, "live_count": result["live_count"],
            "bound_live": len(result["bound_live"]),
            "remainder_live": result["remainder_live"],
            "bridged": len(result["bridged"]),
            "chain_tip": result["chain_tip"],
            "chain_verified": result["chain_verified"],
            "non_registry_trees": trees["trees"],
            "non_registry_bridged": len(trees["bridged"]),
            "non_registry_py_files": {b["tree"]: b["py_files"]
                                      for b in trees["bridged"]},
            "non_registry_chain_tip": trees["chain_tip"],
            "non_registry_chain_verified": trees["chain_verified"],
            "compute_stack": {
                "ok": stack["ok"], "network": stack["network"],
                "write_ledger": stack["write_ledger"],
                "pillars_ok": {k: v["ok"] for k, v in pillars.items()},
                "votes_passed": stack["juniormce"]["votes_passed"],
                "ledgers_registered": stack["juniormce"]["ledgers_registered"],
                "envelope_pass": stack["envelope"]["all_negative_tests_pass"],
                "envelope_blocked": (f"{stack['envelope']['blocked_verified_count']}"
                                     f"/{stack['envelope']['blocked_total']}"),
                "governor_state": stack["governor"]["governor_state"],
                "pieces": stack["tri_pack"]["pieces"],
                "mcp_toolkit_count": stack["tri_pack"]["mcp_toolkit_count"],
                "close": stack["close"],
            },
            "flags": {k: FLAGS[k] for k in
                      ("mint", "socket", "fetch", "model_pull")},
            "rate": RATE, "protocol": PROTOCOL}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--trees", action="store_true",
                        help="bridge the 9 non-registry trees")
    parser.add_argument("--stack", action="store_true",
                        help="compute-stack status (no network)")
    args = parser.parse_args(argv)
    if args.selftest:
        out: Dict[str, Any] = selftest()
    elif args.trees:
        out = bridge_non_registry_trees()
    elif args.stack:
        out = compute_stack_status()
    else:
        out = bridge_remainder()
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
