# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Causal Architecture Graph builder across the 22 canonical Gaia Mesh JSONL ledgers."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    DEFAULT_MESH,
    LEDGER_REGISTRY,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    seal_hashlib,
)


def build_causal_architecture_graph(
    mesh_dir: Path = DEFAULT_MESH,
    vault_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(mesh_dir)
    nodes: List[Dict[str, Any]] = []
    known_ids: Set[str] = {"genesis", "037a6f0", "cd6846b", "f459a71", "6f1c4f0"}
    pending_edges: List[Tuple[str, str, str]] = []
    files_scanned = 0

    if root.is_dir():
        for fp in sorted(root.glob("*.jsonl")):
            files_scanned += 1
            meta = LEDGER_REGISTRY.get(fp.name, {"kingdom": "local", "runtime": "os", "folder": "extra"})
            for idx, raw in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines()):
                s = raw.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                sha16 = str((rec.get("receipt") or {}).get("sha256", ""))[:16]
                cl = str(rec.get("close", ""))
                arc = str(rec.get("arc_key", ""))
                nid = f"{fp.stem}:{idx}"
                nodes.append({"id": nid, "ledger": fp.name, "kingdom": meta["kingdom"], "runtime": meta["runtime"], "sha16": sha16})
                for tok in (sha16, cl, arc):
                    if tok:
                        known_ids.add(tok)
                for pkey in ("parent_arc_key", "parent_sha256", "prev_close"):
                    pv = rec.get(pkey)
                    if isinstance(pv, str) and pv:
                        pending_edges.append((pv, nid, pkey))

    edges: List[Dict[str, str]] = []
    orphans: List[Dict[str, str]] = []
    for src, dst, kind in pending_edges:
        if src in known_ids or src[:16] in known_ids:
            edges.append({"from": src[:16], "to": dst, "kind": kind})
        else:
            orphans.append({"from": src[:16], "to": dst, "kind": kind})

    md_path: Optional[str] = None
    if vault_dir is not None:
        vdir = Path(vault_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        lines = [
            "---",
            f"protocol: {PROTOCOL}",
            "tags: [proto:goldend-osai-omega-1, mesh:gaia-jsonl, pq:hashlib-now-mlkem-false]",
            "---",
            "# JuniorHome Causal Architecture Graph",
            "",
            "```mermaid",
            "flowchart LR",
        ]
        for ed in edges[:40]:
            s_id = ed["from"].replace(":", "_").replace("-", "_")
            d_id = ed["to"].replace(":", "_").replace("-", "_")
            lines.append(f'  "{s_id}" --> "{d_id}"')
        if not edges:
            lines.append('  "genesis" --> "juniormce_gate"')
        lines.append("```")
        out_md = vdir / "00_Architecture_Graph.md"
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        md_path = str(out_md)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "protocol": PROTOCOL,
        "ledgers_registered": len(LEDGER_REGISTRY),
        "files_scanned": files_scanned,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "orphaned_refs_count": len(orphans),
        "orphans": orphans,
        "obsidian_graph_md": md_path,
        "bench_pipe_ms_per_note": round(elapsed_ms / max(1, len(nodes)), 4),
    }


def selftest() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        md = root / "mesh"
        vd = root / "vault"
        r1 = {"ledger": "web3node_mce", "parent_arc_key": "genesis", "arc_key": "abc123"}
        r1["receipt"] = seal_hashlib(r1)
        r2 = {"ledger": "web3node_mce", "parent_arc_key": "abc123", "arc_key": "def456"}
        r2["receipt"] = seal_hashlib(r2)
        append_jsonl(md / "web3node_mce_ledger.jsonl", r1)
        append_jsonl(md / "web3node_mce_ledger.jsonl", r2)
        ok_g = build_causal_architecture_graph(md, vd)
        assert ok_g["orphaned_refs_count"] == 0 and ok_g["edge_count"] == 2
        assert ok_g["obsidian_graph_md"] and Path(ok_g["obsidian_graph_md"]).is_file()

        r_bad = {"ledger": "web3node_mce", "parent_arc_key": "missing_parent", "arc_key": "ghi789"}
        r_bad["receipt"] = seal_hashlib(r_bad)
        append_jsonl(md / "web3node_mce_ledger.jsonl", r_bad)
        bad_g = build_causal_architecture_graph(md, None)
        assert bad_g["orphaned_refs_count"] == 1

    note = f"receipt: architecture_graph selftest | nodes={ok_g['node_count']} | edges={ok_g['edge_count']} | orphan_detected=true | rate={RATE}"
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "ledgers_registered": ok_g["ledgers_registered"],
        "edge_count": ok_g["edge_count"],
        "orphan_detected": True,
        "note": note,
        "close": canonical_close("cd6846b", "0002", note),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="JuniorHome 22-ledger causal architecture graph")
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    ap.add_argument("--vault-dir", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    print(json.dumps(build_causal_architecture_graph(args.mesh_dir, args.vault_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
