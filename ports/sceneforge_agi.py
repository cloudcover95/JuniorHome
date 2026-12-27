#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""SceneForge local generative AGI: deterministic scene-graph synthesis (Phase 1 + Phase 2).

SceneForge is the scene-interpolation surface named by bench/landsea/identity.py
("scene interpolation is SceneForge, not arena game"); the FrameForge arena core stays untouched.

Grounding (all in-repo, stdlib only):
  - ports/scene/kernel.json          FrameForge2D scene catalogue (stages, platforms, blast zone, 60 Hz)
  - ports/goldend_agi_workflow.py    goldend trit-pack bridge + local AGI DAG (ledger receipts)
  - ports/landsea_bridge.py          Touring x SeaCraft shoreline coord_handoff (terrain/shoreline coupling)
  - kernel/engines/omega_spatial_rail.py  terrain-obj dry-run job validation (launch=false)
  - web3node/inference_viewports.py  5 viewports: rotations, state, phase, integrity, match
  - ports/brain/obsidian_ledger.py   close = sha256(prev||pack||payload)[:16]

Pipeline: prompt -> goldend trit-pack -> ternary-conditioned scene graph (stage, platforms,
shoreline split, terrain profile) -> spatial constraint verification -> 5-viewport seal ->
omega terrain-obj dry-run -> hash-chained ledger receipt.

Invariants: 127.0.0.1, rate=0.05, userspace_only=true, bios_kernel_boot=false, paper_only=true,
model_pull=false, ue5_launch=false, ml_kem=false. No network, no model downloads, no JS.
CLI: --generate [--prompt P] [--seed S] [--ledger PATH] | --roadmap | --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports import goldend_local_infer  # noqa: E402
from ports import goldend_agi_workflow as agi  # noqa: E402
from ports import landsea_bridge  # noqa: E402
from ports.brain import obsidian_ledger  # noqa: E402
from kernel.engines import omega_spatial_rail  # noqa: E402

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
GENESIS = "0" * 16
DEFAULT_PROMPT = "SceneForge shoreline scene Touring overland SeaCraft coast goldend"
SCENE_KERNEL = REPO_ROOT / "ports" / "scene" / "kernel.json"
VIEWPORTS = ("rotations", "state", "phase", "integrity", "match")
PALETTE = {"base": "greyscale", "land": "maroon+gold", "sea": "purple+violet+cyan"}

ROADMAP_PHASES = (
    {"phase": 1, "name": "deterministic scene-graph + trit-pack conditioning", "status": "runnable",
     "modules": ["ports/scene/kernel.json", "ports/goldend_local_infer.py", "ports/sceneforge_agi.py"]},
    {"phase": 2, "name": "local AGI scene DAG + hash-chained ledger receipts", "status": "runnable",
     "modules": ["ports/goldend_agi_workflow.py", "ports/brain/obsidian_ledger.py", "ports/sceneforge_agi.py"]},
    {"phase": 3, "name": "home-console canvas / 5-viewport preview + FrameForge/JuniorLand/JuniorSea federation",
     "status": "planned", "modules": ["ui/desktop.html", "ui/deck.html", "kernel/ui/desktop_server.py",
                                      "web3node/inference_viewports.py", "ports/landsea_bridge.py"]},
    {"phase": 4, "name": "JuniorGOOS edge-native acceleration", "status": "planned",
     "modules": ["ports/compute_env.py", "scripts/build_linux_packages.py", "config/image_profiles/"]},
)


def _envelope() -> Dict[str, Any]:
    return {
        "protocol": PROTOCOL, "rate": RATE, "bind": BIND_HOST,
        "userspace_only": True, "bios_kernel_boot": False, "paper_only": True,
        "model_pull": False, "ue5_launch": False, "ml_kem": False,
    }


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def seal16(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:16]


def load_scene_catalogue(path: Path = SCENE_KERNEL) -> Dict[str, Any]:
    """Read the shipped FrameForge2D scene catalogue (data only, no code execution)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def trit_condition(prompt: str) -> Dict[str, Any]:
    """goldend Winsor-P95 ternary conditioning of the prompt (32-dim FieldCore vector)."""
    vec = goldend_local_infer.text_to_fieldcore_vec(prompt, 32)
    trits, scale, gaia = goldend_local_infer.winsor_p95_quantize_matrix(vec)
    trits = [int(t) for t in trits]
    return {"trits": trits, "scale": round(float(scale), 6), "pack_hex": gaia.hex(),
            "pos": trits.count(1), "neg": trits.count(-1), "zero": trits.count(0)}


def _seed_int(prompt: str, seed: Optional[int]) -> int:
    base = hashlib.sha256(prompt.encode("utf-8")).digest()
    if seed is not None:
        base = hashlib.sha256(base + str(int(seed)).encode("utf-8")).digest()
    return int.from_bytes(base[:8], "big")


def synthesize_scene_graph(prompt: str = DEFAULT_PROMPT, seed: Optional[int] = None,
                           catalogue: Optional[Dict[str, Any]] = None,
                           shoreline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deterministic procedural scene graph conditioned on goldend trits + LandvsSea shoreline."""
    cat = catalogue or load_scene_catalogue()
    cond = trit_condition(prompt)
    trits: List[int] = cond["trits"]
    s = _seed_int(prompt, seed)
    stage_ids = sorted(cat["stages"])
    stage_idx = (s + sum(1 for t in trits if t != 0)) % len(stage_ids)
    stage = cat["stages"][stage_ids[stage_idx]]
    bz = cat["bz"]
    width = float(bz["right"] - bz["left"])

    shore = shoreline if shoreline is not None else landsea_bridge.shoreline_handoff(prefer_federated=True)
    ch = shore.get("coord_handoff", {})
    t_tick = int(ch.get("touring_capture_tick", 484))
    s_tick = int(ch.get("seacraft_capture_tick", 561))
    # Shoreline split: land share of the capture-tick budget, nudged by trit balance (+/-5%).
    land_share = t_tick / float(t_tick + s_tick)
    balance = (cond["pos"] - cond["neg"]) / float(max(1, len(trits)))
    land_share = min(0.9, max(0.1, land_share + 0.05 * balance))
    shore_x = round(bz["left"] + width * land_share, 3)

    nodes: List[Dict[str, Any]] = [
        {"id": "stage", "kind": "stage", "stage_id": stage["id"], "season": stage.get("season"),
         "palette": {"bg": stage.get("bg"), "far": stage.get("far"), "plat": stage.get("plat")}},
        {"id": "blast_zone", "kind": "bounds", **{k: bz[k] for k in ("left", "right", "top", "bottom")}},
    ]
    edges: List[Dict[str, str]] = []
    for p in cat["platforms"]:
        nodes.append({"id": "platform:" + p["id"], "kind": "platform", "x": p["x"], "y": p["y"],
                      "w": p["w"], "h": p["h"], "solid": bool(p.get("solid"))})
        edges.append({"from": "stage", "to": "platform:" + p["id"], "rel": "contains"})
    nodes.append({"id": "shoreline", "kind": "shoreline", "x": shore_x,
                  "land_share": round(land_share, 6), "land_domain": "x<shore_x", "sea_domain": "x>=shore_x",
                  "touring_capture_tick": t_tick, "seacraft_capture_tick": s_tick,
                  "terminal_speed_ms": ch.get("terminal_speed_ms"), "handoff_mode": shore.get("mode")})
    edges.append({"from": "stage", "to": "shoreline", "rel": "splits"})

    # Terrain profile: interpolate catalogue platform heights with trit offsets across 9 samples.
    samples: List[Dict[str, Any]] = []
    plats = cat["platforms"]
    for i in range(9):
        x = round(bz["left"] + width * i / 8.0, 3)
        base_y = 0.0
        for p in plats:
            if abs(x - float(p["x"])) <= float(p["w"]) / 2.0 + 1e-9:
                base_y = max(base_y, float(p["y"]) + float(p["h"]))
        tri = trits[i % len(trits)] if trits else 0
        land_side = x < shore_x
        y = base_y + (tri * 1.5 if land_side else tri * 0.5)
        if not land_side:
            y = min(y, -0.5)  # sea surface sits below the waterline datum
        samples.append({"x": x, "y": round(y, 3), "trit": tri, "domain": "land" if land_side else "sea"})
    nodes.append({"id": "terrain", "kind": "terrain_profile", "samples": samples,
                  "interpolation": "trit-conditioned piecewise, land relief 1.5 / sea relief 0.5"})
    edges.append({"from": "shoreline", "to": "terrain", "rel": "conditions"})

    graph = {
        "schema": "juniorhome.sceneforge.scene_graph/1",
        "prompt": prompt, "seed": seed, "hz": cat.get("hz", 60),
        "stage_id": stage["id"], "nodes": nodes, "edges": edges,
        "conditioning": {k: cond[k] for k in ("pack_hex", "scale", "pos", "neg", "zero")},
        "palette_roles": PALETTE,
    }
    graph["scene_close"] = seal16({k: v for k, v in graph.items() if k != "scene_close"})
    return graph


def verify_spatial_constraints(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Check platforms inside blast zone, shoreline inside bounds, terrain samples in range, DAG-free ids."""
    by_id = {n["id"]: n for n in graph["nodes"]}
    bz = by_id["blast_zone"]
    errors: List[str] = []
    for n in graph["nodes"]:
        if n["kind"] == "platform":
            if not (bz["left"] <= n["x"] - n["w"] / 2.0 and n["x"] + n["w"] / 2.0 <= bz["right"]):
                errors.append("platform_outside_blast_zone_x:" + n["id"])
            if not (bz["bottom"] <= n["y"] - n["h"] and n["y"] + n["h"] <= bz["top"]):
                errors.append("platform_outside_blast_zone_y:" + n["id"])
    shore = by_id["shoreline"]
    if not (bz["left"] < shore["x"] < bz["right"]):
        errors.append("shoreline_outside_bounds")
    terr = by_id["terrain"]["samples"]
    for smp in terr:
        if not (bz["bottom"] <= smp["y"] <= bz["top"]):
            errors.append("terrain_sample_outside_bounds")
        if (smp["domain"] == "land") != (smp["x"] < shore["x"]):
            errors.append("terrain_domain_mismatch")
    ids = set(by_id)
    for e in graph["edges"]:
        if e["from"] not in ids or e["to"] not in ids:
            errors.append("dangling_edge:" + e["from"] + "->" + e["to"])
    if len(ids) != len(graph["nodes"]):
        errors.append("duplicate_node_id")
    return {"ok": not errors, "errors": errors, "node_count": len(graph["nodes"]),
            "edge_count": len(graph["edges"]), "terrain_samples": len(terr)}


def seal_viewports(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic 5-viewport seal (web3node viewport keys) over scene-graph projections."""
    by_id = {n["id"]: n for n in graph["nodes"]}
    proj = {
        "rotations": [n for n in graph["nodes"] if n["kind"] == "platform"],
        "state": {"stage": by_id["stage"], "conditioning": graph["conditioning"]},
        "phase": by_id["terrain"],
        "integrity": {"edges": graph["edges"], "bounds": by_id["blast_zone"]},
        "match": by_id["shoreline"],
    }
    seals = {k: seal16(proj[k]) for k in VIEWPORTS}
    return {"viewports": list(VIEWPORTS), "seals": seals, "viewport_close": seal16(seals)}


def omega_terrain_dryrun(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the terrain profile as a junior://omega/job terrain-obj dry-run (launch=false)."""
    terr = next(n for n in graph["nodes"] if n["id"] == "terrain")
    verts = [(sm["x"], sm["y"], 0.0) for sm in terr["samples"]]
    res = omega_spatial_rail.run_job({"schema": "junior://omega/job", "kind": "terrain-obj",
                                      "launch": False, "ue5_launch": False, "vertices": verts})
    return {"ok": bool(res.get("ok")), "kind": "terrain-obj", "launch": False,
            "gcode_lines": (res.get("gcode") or {}).get("line_count"), "close": res.get("close", "")}


def generate_scene(prompt: str = DEFAULT_PROMPT, seed: Optional[int] = None,
                   prefer_federated: bool = True, run_agi_dag: bool = True,
                   ledger_path: Optional[Path] = None) -> Dict[str, Any]:
    """Full SceneForge pass: condition -> synthesize -> verify -> seal -> ledger."""
    shore = landsea_bridge.shoreline_handoff(prefer_federated=prefer_federated)
    g1 = synthesize_scene_graph(prompt, seed, shoreline=shore)
    g2 = synthesize_scene_graph(prompt, seed, shoreline=shore)
    deterministic = g1["scene_close"] == g2["scene_close"]
    constraints = verify_spatial_constraints(g1)
    vp = seal_viewports(g1)
    omega = omega_terrain_dryrun(g1)

    dag: Dict[str, Any] = {"ran": False}
    if run_agi_dag:
        d = agi.run_goldend_agi_dag(workflow="goldend_agi_quick", prompt=prompt,
                                    prefer_federated=prefer_federated)
        dag = {"ran": True, "ok": d["ok"], "mode": d["mode"], "executed_nodes": d["executed_nodes"],
               "ledger_verified": d["ledger"]["verified"], "close": d["close"]}

    steps = [
        ("trit_condition", g1["conditioning"]["pack_hex"], "scene_close=" + g1["scene_close"]),
        ("scene_graph", g1["scene_close"], f"stage={g1['stage_id']}|nodes={len(g1['nodes'])}"),
        ("spatial_constraints", g1["scene_close"], "ok=" + str(constraints["ok"])),
        ("viewport_seal", vp["viewport_close"], "viewports=5"),
        ("omega_terrain_dryrun", g1["scene_close"], "close=" + omega["close"]),
        ("shoreline_coupling", str(shore.get("composite_close", GENESIS)),
         "mode=" + str(shore.get("mode")) + "|winner=" + str(shore.get("coord_handoff", {}).get("winner"))),
    ]
    if dag["ran"]:
        steps.append(("goldend_agi_dag", g1["conditioning"]["pack_hex"], "close=" + dag["close"]))
    rows: List[Dict[str, Any]] = []
    prev = GENESIS
    for i, (name, pack, detail) in enumerate(steps):
        payload = f"sceneforge|step={name}|{detail}"
        if ledger_path is not None:
            row = obsidian_ledger.append_inference_ledger_entry(
                Path(ledger_path), pack_hex=pack, payload=payload, compute_profile="portable_python",
                backend="stdlib", hardware_envelope={"power_cap_w": 45.0}, model_stage="micro_gate",
                group="scene", meta={"step": name})
        else:
            row = obsidian_ledger.build_inference_ledger_entry(
                seq=i, prev_close=prev, pack_hex=pack, payload=payload, compute_profile="portable_python",
                backend="stdlib", hardware_envelope={"power_cap_w": 45.0}, model_stage="micro_gate",
                group="scene", meta={"step": name})
        prev = row["close"]
        rows.append(row)
    chain = obsidian_ledger.verify_inference_chain(rows)

    ok = bool(deterministic and constraints["ok"] and omega["ok"] and chain["ok"]
              and (not dag["ran"] or (dag["ok"] and dag["ledger_verified"])))
    close = hashlib.sha256((g1["scene_close"] + vp["viewport_close"] + chain["head"]).encode()).hexdigest()[:16]
    return {
        **_envelope(),
        "ok": ok,
        "surface": "SceneForge",
        "prompt": prompt,
        "seed": seed,
        "deterministic": deterministic,
        "scene_graph": g1,
        "constraints": constraints,
        "viewports": vp,
        "omega_terrain": omega,
        "landsea": {"mode": shore.get("mode"), "composite_close": shore.get("composite_close"),
                    "winner": shore.get("coord_handoff", {}).get("winner")},
        "goldend_agi_dag": dag,
        "ledger": {"entries": len(rows), "head": chain["head"], "verified": chain["ok"], "rows": rows},
        "close": close,
    }


def roadmap_contract() -> Dict[str, Any]:
    """Machine-readable SceneForge phased plan (mirrors docs/ROADMAP.md)."""
    return {**_envelope(), "surface": "SceneForge", "phases": [dict(p) for p in ROADMAP_PHASES],
            "roadmap_doc": "docs/ROADMAP.md"}


def run_selftest() -> Dict[str, Any]:
    a = generate_scene()
    b = generate_scene(prompt="SceneForge alpine ridge to sea", seed=7)
    c = generate_scene(prompt="SceneForge alpine ridge to sea", seed=7)
    other = generate_scene(prompt="SceneForge alpine ridge to sea", seed=8, run_agi_dag=False)
    tampered = json.loads(json.dumps(a["ledger"]["rows"]))
    tampered[-1]["payload"] += "x"
    tamper_detected = not obsidian_ledger.verify_inference_chain(tampered)["ok"]
    ok = bool(a["ok"] and b["ok"] and c["ok"] and b["scene_graph"]["scene_close"] == c["scene_graph"]["scene_close"]
              and tamper_detected and len(a["viewports"]["seals"]) == 5)
    return {**_envelope(), "ok": ok, "deterministic": a["deterministic"],
            "seed_replay_equal": b["scene_graph"]["scene_close"] == c["scene_graph"]["scene_close"],
            "seed_variation_close": other["scene_graph"]["scene_close"],
            "constraints_ok": a["constraints"]["ok"], "ledger_verified": a["ledger"]["verified"],
            "tamper_detected": tamper_detected, "landsea_mode": a["landsea"]["mode"],
            "agi_dag_mode": a["goldend_agi_dag"].get("mode"), "close": a["close"]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SceneForge local generative AGI (goldend-osai-omega/1)")
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--standalone", action="store_true", help="do not use federated goldend/land/sea packages")
    ap.add_argument("--roadmap", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.roadmap:
        out = roadmap_contract()
    elif a.selftest or not a.generate:
        out = run_selftest()
    else:
        out = generate_scene(a.prompt, a.seed, prefer_federated=not a.standalone,
                             ledger_path=Path(a.ledger) if a.ledger else None)
        out = {k: v for k, v in out.items()}
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
