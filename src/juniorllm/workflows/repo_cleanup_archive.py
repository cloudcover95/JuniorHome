#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorLLM repo-cleanup & JuniorAssets archive-roadmap workflow (executable).

Audits a ``cloudcover95`` repository for stray assets, private / host-specific
data, tracked binaries and non-functional clutter, and roadmaps each candidate
for archive into the private ``cloudcover95/JuniorAssets`` repository.

Integration against the JuniorHome architecture:
  - 28-slot pin registry via ``kernel.registry.pin_state.load_pin_state()``
    (slot 5 JuniorMemSys, slot 17 JuniorDrive, slot 25 JuniorSolana
    ARCHIVED_BLOCKED, slots 26-28 JuniorLand / JuniorSea / goldend, plus
    non-slot ``pin:probe-only`` federation peers).
  - Layered carrier ``kernel.engines.carrier_layer``: each candidate's
    deterministic metadata signature ``repo|category|rel_path`` is encoded as a
    ``gaia_i2s`` hex key and a ``CarrierFrame`` with a canonical
    ``obsidian_ledger`` receipt ``sha256(prev||pack||note)[:16]``.
  - ``src.juniorllm.memory.memory_backend.JuniorLLMMemoryBackend`` read-only
    ``MemoryRecord`` items; recall goes through ``query_topk`` ->
    ``carrier_layer.carrier_hamming_topk``.
  - JuniorMemSys in-tree surface ``ports/brain/memsys_palace.py`` (slot 5) is
    probed read-only with a clean stdlib fallback.

Safety (every JSON output): read_only=True, dry_run=True, delete_executed=False,
archive_pushed=False, owner_approval_required=True, network=False,
model_pull=False, watts_measured=False. The scanner never deletes, moves, or
pushes anything, never opens the network, and never reads file contents: it
records paths, sizes, categories and metadata hashes only. Pack 78: no curated
training sets, no ``.parquet`` contents, no ``01_Legal`` / ``02_Assets``
traversal for memory writes.

Run:
  python3 -m src.juniorllm.workflows.repo_cleanup_archive --scan-root . --repo JuniorHome
  python3 src/juniorllm/workflows/repo_cleanup_archive.py --tree-json tree.json --repo JuniorHome
  juniorllm-repo-cleanup --selftest
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
WORKFLOW_ID = "juniorllm.repo_cleanup_archive"
TARGET_ARCHIVE_REPO = "cloudcover95/JuniorAssets"
DEFAULT_ROADMAP_PATH = Path("/workspace/juniorhome-run/syscheck/juniorassets_cleanup_roadmap.json")
I2S_MAP = "gaia_i2s"
SIGNATURE_TRITS = 96  # 32 repo + 32 category + 32 rel_path -> 24 bytes gaia_i2s

CATEGORIES = ("asset", "private_data", "binary_or_artifact", "non_functional_clutter")

SAFETY_FLAGS: Dict[str, Any] = {
    "protocol": PROTOCOL,
    "rate": RATE,
    "read_only": True,
    "dry_run": True,
    "delete_executed": False,
    "archive_pushed": False,
    "owner_approval_required": True,
    "network": False,
    "model_pull": False,
    "watts_measured": False,
}

_ASSET_DIRS = ("02_assets", "exports", "artifacts")
_PRIVATE_DIRS = ("01_legal",)
_BINARY_DIRS = ("__pycache__", "venv", ".venv")
_ASSET_EXTS = (
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov", ".wav", ".mp3",
    ".pdf", ".zip", ".tar", ".tgz", ".tar.gz", ".tar.xz", ".tar.bz2", ".blend",
    ".psd", ".glb", ".stl",
)
_PRIVATE_EXTS = (".parquet", ".gguf")
_BINARY_EXTS = (".so", ".dylib", ".iso", ".pyc", ".pyo")
_BINARY_NAMES = ("bzimage",)
_CLUTTER_EXTS = (".bak", ".tmp", ".log")
_CLUTTER_NAMES = (".ds_store",)
_SKIP_WALK_DIRS = (".git",)
_FORBIDDEN_WRITE_PARTS = ("01_legal", "02_assets", "juniorsolana")
_HOST_MARKERS = ("/" + "Users/", "/" + "home/", "C:" + "\\Users\\")
_CAD_FIXTURE_MARKERS = ("fixture", "fixtures", "test_data", "testdata")


# ---------------------------------------------------------------------------
# Pin registry (28 slots)
# ---------------------------------------------------------------------------

def _load_pin_state(home_root: Optional[Path] = None) -> Dict[str, Any]:
    from kernel.registry import pin_state as ps

    loader = getattr(ps, "load_pin_state", None) or ps.build_pin_state
    return loader(home_root) if home_root is not None else loader()


def pin_registry_summary(home_root: Optional[Path] = None) -> Dict[str, Any]:
    try:
        st = _load_pin_state(home_root)
    except Exception as exc:  # report, never repair
        return {"available": False, "error": type(exc).__name__, "module_count": 0}
    mods = {int(m["slot"]): m for m in st.get("modules", [])}
    inv = st.get("invariants", {})

    def slot(n: int) -> Dict[str, Any]:
        m = mods.get(n, {})
        return {"slot": n, "slug": m.get("slug"), "state": m.get("state"), "pin_status": m.get("pin_status")}

    peers = [
        {"slug": p.get("slug"), "slot": p.get("slot"), "pin_governance": p.get("pin_governance")}
        for p in st.get("federation_peers", [])
    ]
    return {
        "available": True,
        "ok": bool(st.get("ok")),
        "source": "kernel.registry.pin_state.load_pin_state",
        "module_count": inv.get("module_count", len(mods)),
        "registry_digest": st.get("registry_digest"),
        "close": st.get("close"),
        "slot5": slot(5),
        "slot17": slot(17),
        "slot25": slot(25),
        "slot26": slot(26),
        "slot27": slot(27),
        "slot28": slot(28),
        "federation_peers": peers,
        "probe_only_peers": [p["slug"] for p in peers if p.get("pin_governance") == "pin:probe-only"],
        "violations": list(st.get("violations", [])),
    }


# ---------------------------------------------------------------------------
# Scanning (metadata only; file contents are never opened)
# ---------------------------------------------------------------------------

def _norm(rel: str) -> str:
    rel = str(rel).replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    return rel.lstrip("/")


def _lower_parts(rel: str) -> List[str]:
    return [p.lower() for p in _norm(rel).split("/") if p]


def _has_ext(name: str, exts: Sequence[str]) -> bool:
    low = name.lower()
    return any(low.endswith(e) for e in exts)


def _in_cad_fixture(parts: Sequence[str]) -> bool:
    joined = "/".join(parts)
    return "cad" in joined and any(m in parts for m in _CAD_FIXTURE_MARKERS)


def classify(rel_path: str, host_path_marker: bool = False) -> Optional[Tuple[str, str]]:
    """Return (category, reason) for a candidate path, or None if not a candidate."""
    rel = _norm(rel_path)
    parts = _lower_parts(rel)
    if not parts:
        return None
    name = parts[-1]
    if host_path_marker:
        return "private_data", "private_host_path_reference"
    if any(p in _PRIVATE_DIRS for p in parts):
        return "private_data", "01_Legal/"
    if fnmatch.fnmatch(name, ".env*"):
        return "private_data", ".env*"
    if _has_ext(name, _PRIVATE_EXTS):
        return "private_data", Path(name).suffix.lower()
    if any(p in _BINARY_DIRS for p in parts):
        return "binary_or_artifact", next(p for p in parts if p in _BINARY_DIRS) + "/"
    if _has_ext(name, _BINARY_EXTS) or name in _BINARY_NAMES or ".so." in name:
        return "binary_or_artifact", "compiled_or_image_binary"
    if any(p in _ASSET_DIRS for p in parts):
        return "asset", next(p for p in parts if p in _ASSET_DIRS) + "/"
    if _has_ext(name, _ASSET_EXTS):
        if _in_cad_fixture(parts):
            return None
        return "asset", "heavy_media_design_or_archive"
    if name in _CLUTTER_NAMES or _has_ext(name, _CLUTTER_EXTS) or name.endswith("~"):
        return "non_functional_clutter", "scratch_dump_or_backup"
    if any(p in ("scratch", "dump", "dumps", "tmp") for p in parts[:-1]):
        return "non_functional_clutter", "scratch_or_dump_dir"
    return None


def scan_local_root(scan_root: Path) -> Dict[str, Any]:
    """Walk a local checkout read-only; uses lstat metadata only (never opens files)."""
    root = Path(scan_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"scan_root_not_a_directory:{scan_root}")
    entries: List[Dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_WALK_DIRS)
        for fn in sorted(filenames):
            full = Path(dirpath) / fn
            try:
                size: Optional[int] = int(full.lstat().st_size)
            except OSError:
                size = None
            entries.append({"path": full.relative_to(root).as_posix(), "size": size, "type": "blob"})
    return {"source": "local_checkout", "entries": entries, "contents_read": False}


def _coerce_tree(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, dict):
        for key in ("tree", "entries", "files", "items"):
            if isinstance(obj.get(key), list):
                obj = obj[key]
                break
        else:
            obj = [obj]
    out: List[Dict[str, Any]] = []
    if not isinstance(obj, list):
        return out
    for item in obj:
        if isinstance(item, str):
            out.append({"path": item, "size": None, "type": "blob"})
        elif isinstance(item, dict):
            p = item.get("path") or item.get("name")
            if not p:
                continue
            marker_text = str(item.get("marker", ""))
            marker = bool(
                item.get("host_path_marker")
                or item.get("private_host_path")
                or (marker_text and any(m in marker_text for m in _HOST_MARKERS))
            )
            out.append(
                {
                    "path": str(p),
                    "size": item.get("size"),
                    "type": str(item.get("type", "blob")),
                    "blob_sha": item.get("sha"),
                    "host_path_marker": marker,
                }
            )
    return out


def load_tree_json(path: Path) -> Dict[str, Any]:
    """Load a GitHub-connector tree snapshot (JSON) or a plain newline path list."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        entries = _coerce_tree(json.loads(raw))
    except json.JSONDecodeError:
        entries = [{"path": ln.strip(), "size": None, "type": "blob"} for ln in raw.splitlines() if ln.strip()]
    return {"source": "github_connector_tree_json", "entries": entries, "contents_read": False}


def load_juniorassets_index(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {"provided": False, "paths": set(), "count": 0}
    snap = load_tree_json(Path(path))
    paths = set()
    for e in snap["entries"]:
        rel = _norm(e["path"])
        if rel.lower().startswith("juniorassets/"):
            rel = rel[len("juniorassets/"):]
        paths.add(rel)
    return {"provided": True, "paths": paths, "count": len(paths)}


# ---------------------------------------------------------------------------
# Carrier signatures
# ---------------------------------------------------------------------------

def _carrier():
    from kernel.engines import carrier_layer

    return carrier_layer


def _trits_from_text(text: str, n: int) -> List[int]:
    out: List[int] = []
    counter = 0
    table = {0: 0, 1: 1, 2: -1, 3: 0}
    while len(out) < n:
        digest = hashlib.sha256(f"{text}#{counter}".encode("utf-8")).digest()
        for b in digest:
            for shift in (6, 4, 2, 0):
                out.append(table[(b >> shift) & 0b11])
                if len(out) >= n:
                    return out
        counter += 1
    return out


def signature_trits(repo: str, category: str, rel_path: str) -> List[int]:
    third = SIGNATURE_TRITS // 3
    return (
        _trits_from_text("repo:" + repo, third)
        + _trits_from_text("category:" + category, third)
        + _trits_from_text("path:" + _norm(rel_path), third)
    )


def query_trits(meta: Sequence[Dict[str, Any]], query: str) -> Tuple[List[int], str]:
    """Build a query trit vector aligned with the repo or category segment.

    Unconstrained segments are zero-filled, so candidates sharing the queried
    repo or category sit closest in bit-Hamming distance.
    """
    third = SIGNATURE_TRITS // 3
    q = str(query).strip()
    cats = {c.lower(): c for c in CATEGORIES}
    if q.lower() in cats:
        return [0] * third + _trits_from_text("category:" + cats[q.lower()], third) + [0] * third, "category"
    repos = {str(m.get("repo", "")).lower(): str(m.get("repo", "")) for m in meta}
    if q.lower() in repos or not repos:
        repo = repos.get(q.lower(), q)
        return _trits_from_text("repo:" + repo, third) + [0] * third + [0] * third, "repo"
    return _trits_from_text("repo:" + q, third) + _trits_from_text("category:" + q, third) + [0] * third, "free_text"


def encode_signature(repo: str, category: str, rel_path: str, prev_close: Optional[str] = None) -> Dict[str, Any]:
    cl = _carrier()
    trits = signature_trits(repo, category, rel_path)
    frame = cl.encode_carrier_frame(
        trits,
        codec=I2S_MAP,
        route_target="juniorllm_cleanup->memsys",
        tier="l0_stdlib",
        prev_close=prev_close or cl.GENESIS_CLOSE,
    )
    return {
        "signature": f"{repo}|{category}|{_norm(rel_path)}",
        "i2s_hex": frame.payload_hex,
        "carrier_frame": frame.to_dict(),
        "carrier_roundtrip_exact": cl.decode_carrier_frame(frame) == trits,
        "obsidian_ledger_receipt": frame.receipt,
    }


# ---------------------------------------------------------------------------
# Roadmap building
# ---------------------------------------------------------------------------

def _metadata_hash(repo: str, rel: str, size: Any, category: str) -> str:
    raw = json.dumps(
        {"repo": repo, "path": rel, "size": size, "category": category},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_candidates(repo: str, entries: Iterable[Dict[str, Any]], assets_index: Dict[str, Any]) -> List[Dict[str, Any]]:
    cl = _carrier()
    archived = assets_index.get("paths", set())
    provided = bool(assets_index.get("provided"))
    out: List[Dict[str, Any]] = []
    prev = cl.GENESIS_CLOSE
    seen = set()
    for e in sorted(entries, key=lambda x: _norm(x.get("path", ""))):
        rel = _norm(e.get("path", ""))
        if not rel or rel in seen or str(e.get("type", "blob")) == "tree":
            continue
        hit = classify(rel, host_path_marker=bool(e.get("host_path_marker")))
        if hit is None:
            continue
        seen.add(rel)
        category, reason = hit
        in_assets = provided and (f"{repo}/{rel}" in archived)
        sig = encode_signature(repo, category, rel, prev_close=prev)
        prev = sig["obsidian_ledger_receipt"]
        out.append(
            {
                "repo": repo,
                "rel_path": rel,
                "size": e.get("size"),
                "category": category,
                "reason": reason,
                "metadata_sha256_16": _metadata_hash(repo, rel, e.get("size"), category),
                "git_blob_sha": e.get("blob_sha"),
                "archive_target": f"JuniorAssets/{repo}/{rel}",
                "archive_status": "archived_in_juniorassets" if in_assets else "queued_for_archive",
                "needs_owner_approval_to_delete": bool(in_assets),
                "signature": sig["signature"],
                "i2s_map": I2S_MAP,
                "i2s_hex": sig["i2s_hex"],
                "carrier_frame": sig["carrier_frame"],
                "carrier_roundtrip_exact": sig["carrier_roundtrip_exact"],
                "obsidian_ledger_receipt": sig["obsidian_ledger_receipt"],
            }
        )
    return out


def memory_records_from_candidates(candidates: Sequence[Dict[str, Any]]) -> List[Any]:
    from src.juniorllm.memory.memory_backend import MemoryRecord

    return [
        MemoryRecord(
            record_id=f"{c['repo']}:{c['rel_path']}",
            domain=f"juniorassets_cleanup/{c['repo']}/{c['category']}",
            i2s_hex=c["i2s_hex"],
            i2s_map=I2S_MAP,
            text_preview=c["signature"][:160],
        )
        for c in candidates
    ]


def record_meta(candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {"record_id": f"{c['repo']}:{c['rel_path']}", "repo": c["repo"], "category": c["category"], "rel_path": c["rel_path"]}
        for c in candidates
    ]


def query_cleanup_memory(
    records: Sequence[Any],
    query_repo_or_category: str,
    k: int = 5,
    meta: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Recall prior archive candidates via JuniorLLMMemoryBackend.query_topk -> carrier_hamming_topk."""
    from src.juniorllm.memory.memory_backend import JuniorLLMMemoryBackend

    cl = _carrier()
    meta_list = list(meta or [])
    if not meta_list:
        for r in records:
            parts = str(getattr(r, "text_preview", "")).split("|")
            meta_list.append(
                {
                    "record_id": getattr(r, "record_id", ""),
                    "repo": parts[0] if len(parts) > 0 else "",
                    "category": parts[1] if len(parts) > 1 else "",
                    "rel_path": parts[2] if len(parts) > 2 else "",
                }
            )
    trits, mode = query_trits(meta_list, query_repo_or_category)
    q_hex = cl.pack_i2s(trits, I2S_MAP).hex()
    backend = JuniorLLMMemoryBackend(records=list(records))
    res = backend.query_topk(q_hex, k=k, i2s_map=I2S_MAP)
    by_id = {m["record_id"]: m for m in meta_list}
    hits = []
    for h in res.get("hits", []):
        m = by_id.get(h["record_id"], {})
        hits.append({**h, "repo": m.get("repo"), "category": m.get("category"), "rel_path": m.get("rel_path")})
    return {
        **SAFETY_FLAGS,
        "query": query_repo_or_category,
        "query_mode": mode,
        "k": k,
        "status": res.get("status"),
        "scorer": res.get("scorer"),
        "carrier_tier": res.get("carrier_tier"),
        "carrier_receipt": res.get("carrier_receipt"),
        "memory_backend": "src.juniorllm.memory.memory_backend.JuniorLLMMemoryBackend",
        "hits": hits,
        "abstain": res.get("abstain", True),
    }


def memsys_readiness() -> Dict[str, Any]:
    """Read-only JuniorMemSys (slot 5) + JuniorLLM memory readiness with stdlib fallback."""
    out: Dict[str, Any] = {
        "junior_memsys_slot": 5,
        "memsys_palace": {"source": "ports/brain/memsys_palace.py", "available": False},
        "junior_memsys_backend": {
            "class": "src.juniorllm.memory.memory_backend.JuniorMemSysBackend",
            "available": False,
        },
        "juniorllm_memory_backend": {"class": "src.juniorllm.memory.memory_backend.JuniorLLMMemoryBackend"},
        "fallback": "stdlib_in_memory",
        "read_only": True,
    }
    try:
        from ports.brain import memsys_palace as mp

        out["memsys_palace"].update(
            {
                "available": hasattr(mp, "MemoryPalace"),
                "protocol": getattr(mp, "PROTOCOL", None),
                "rate": getattr(mp, "RATE", None),
            }
        )
    except Exception as exc:
        out["memsys_palace"]["error"] = type(exc).__name__
    try:
        from src.juniorllm.memory.memory_backend import (
            JuniorLLMMemoryBackend,
            JuniorMemSysBackend,
            local_readonly_status,
        )

        JuniorMemSysBackend()
        out["junior_memsys_backend"]["available"] = True
        st = JuniorLLMMemoryBackend().status()
        out["juniorllm_memory_backend"].update({"status": st.get("status"), "carrier_tier": st.get("carrier_tier")})
        out["local_readonly_status"] = local_readonly_status().get("status")
    except Exception as exc:
        out["juniorllm_memory_backend"]["error"] = type(exc).__name__
    out["ready"] = bool(out["memsys_palace"]["available"] or out["junior_memsys_backend"]["available"])
    return out


def _carrier_tier() -> str:
    try:
        lib, _p, _i = _carrier()._load_l1_lib()
        return "l1_c11_cached" if lib is not None else "l0_stdlib"
    except Exception:
        return "l0_stdlib"


def _check_safe_write_path(path: Path) -> Path:
    p = Path(path)
    parts = {x.lower() for x in p.resolve().parts}
    if parts & set(_FORBIDDEN_WRITE_PARTS):
        raise ValueError(f"forbidden_write_path_rejected:{p}")
    if p.suffix.lower() == ".parquet" or fnmatch.fnmatch(p.name.lower(), ".env*"):
        raise ValueError(f"forbidden_write_path_rejected:{p}")
    return p


def _counts(candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_cat = {c: 0 for c in CATEGORIES}
    by_status = {"queued_for_archive": 0, "archived_in_juniorassets": 0}
    for c in candidates:
        by_cat[c["category"]] += 1
        by_status[c["archive_status"]] += 1
    return {
        "total": len(candidates),
        "by_category": by_cat,
        "by_archive_status": by_status,
        "needs_owner_approval_to_delete": sum(1 for c in candidates if c["needs_owner_approval_to_delete"]),
        "total_bytes": sum(int(c["size"]) for c in candidates if isinstance(c.get("size"), int)),
    }


def build_roadmap(repo: str, scan: Dict[str, Any], assets_index: Dict[str, Any]) -> Dict[str, Any]:
    cl = _carrier()
    candidates = build_candidates(repo, scan["entries"], assets_index)
    ledger_tip = candidates[-1]["obsidian_ledger_receipt"] if candidates else cl.GENESIS_CLOSE
    counts = _counts(candidates)
    digest = cl.stable_digest16({"repo": repo, "counts": counts, "tip": ledger_tip})
    close = cl.canonical_close(
        cl.GENESIS_CLOSE, digest, f"receipt: {WORKFLOW_ID} | repo={repo} | n={counts['total']} | rate={RATE}"
    )
    return {
        **SAFETY_FLAGS,
        "workflow": WORKFLOW_ID,
        "ok": True,
        "repo": repo,
        "scan_source": scan["source"],
        "entries_scanned": len(scan["entries"]),
        "file_contents_read": False,
        "target_archive_repo": TARGET_ARCHIVE_REPO,
        "juniorassets_snapshot": {
            "provided": bool(assets_index.get("provided")),
            "entries": assets_index.get("count", 0),
        },
        "pin_registry": pin_registry_summary(),
        "carrier_tier": _carrier_tier(),
        "memory": memsys_readiness(),
        "counts": counts,
        "candidates": candidates,
        "obsidian_ledger_tip": ledger_tip,
        "roadmap_digest": digest,
        "close": close,
    }


def roadmap_markdown(roadmap: Dict[str, Any]) -> str:
    lines = [
        f"# JuniorAssets archive roadmap: {roadmap['repo']}",
        "",
        f"- Protocol: `{roadmap['protocol']}` (rate {roadmap['rate']})",
        f"- Target archive repo: `{roadmap['target_archive_repo']}`",
        f"- Scan source: `{roadmap['scan_source']}` ({roadmap['entries_scanned']} entries, file contents read: no)",
        "- Mode: read-only dry run; nothing deleted, moved, or pushed. Owner approval required.",
        "",
        "| Category | Count |",
        "|---|---|",
    ]
    for cat, n in roadmap["counts"]["by_category"].items():
        lines.append(f"| {cat} | {n} |")
    lines += [
        "",
        "| Path | Category | Size | Archive target | Status | Delete gate | Receipt |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in roadmap["candidates"]:
        gate = "needs_owner_approval_to_delete" if c["needs_owner_approval_to_delete"] else "owner_approval_required"
        size = "" if c["size"] is None else str(c["size"])
        lines.append(
            f"| `{c['rel_path']}` | {c['category']} | {size} | `{c['archive_target']}` | "
            f"{c['archive_status']} | {gate} | `{c['obsidian_ledger_receipt']}` |"
        )
    lines += ["", f"Ledger tip: `{roadmap['obsidian_ledger_tip']}` · close `{roadmap['close']}`", ""]
    return "\n".join(lines)


def write_memory_jsonl(path: Path, candidates: Sequence[Dict[str, Any]]) -> Path:
    p = _check_safe_write_path(Path(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for c in candidates:
            fh.write(
                json.dumps(
                    {
                        "id": f"{c['repo']}:{c['rel_path']}",
                        "domain": f"juniorassets_cleanup/{c['repo']}/{c['category']}",
                        "i2s_hex": c["i2s_hex"],
                        "i2s_map": I2S_MAP,
                        "text_preview": c["signature"][:160],
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return p


def load_memory_jsonl(path: Path) -> Tuple[List[Any], List[Dict[str, Any]]]:
    from src.juniorllm.memory.memory_backend import JuniorLLMMemoryBackend

    recs = list(JuniorLLMMemoryBackend(local_jsonl_path=Path(path))._records)
    meta = []
    for r in recs:
        parts = r.text_preview.split("|")
        meta.append(
            {
                "record_id": r.record_id,
                "repo": parts[0] if len(parts) > 0 else "",
                "category": parts[1] if len(parts) > 1 else "",
                "rel_path": parts[2] if len(parts) > 2 else "",
            }
        )
    return recs, meta


# ---------------------------------------------------------------------------
# Control-plane status (MCP + desktop)
# ---------------------------------------------------------------------------

def _roadmap_file_summary(path: Path = DEFAULT_ROADMAP_PATH) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "present": False}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"path": str(p), "present": True, "readable": False, "error": type(exc).__name__}
    if not isinstance(data, dict):
        return {"path": str(p), "present": True, "readable": False, "error": "not_an_object"}
    cands = data.get("candidates", [])
    return {
        "path": str(p),
        "present": True,
        "readable": True,
        "repo": data.get("repo"),
        "candidate_count": len(cands) if isinstance(cands, list) else 0,
        "counts": data.get("counts"),
    }


def build_cleanup_workflow_status(roadmap_path: Optional[Path] = None) -> Dict[str, Any]:
    pin = pin_registry_summary()
    ok = bool(pin.get("available")) and pin.get("module_count") == 28
    return {
        **SAFETY_FLAGS,
        "workflow": WORKFLOW_ID,
        "ok": ok,
        "route": "/api/workflows/repo-cleanup",
        "mcp_tool": "trinity_juniorassets_cleanup_status",
        "executable": "src/juniorllm/workflows/repo_cleanup_archive.py",
        "module": "src.juniorllm.workflows.repo_cleanup_archive",
        "console_script": "juniorllm-repo-cleanup",
        "target_archive_repo": TARGET_ARCHIVE_REPO,
        "categories": list(CATEGORIES),
        "archive_target_template": "JuniorAssets/<repo>/<rel_path>",
        "pin_registry": pin,
        "carrier_tier": _carrier_tier(),
        "memory": memsys_readiness(),
        "roadmap_file": _roadmap_file_summary(roadmap_path or DEFAULT_ROADMAP_PATH),
        "file_contents_read": False,
    }


# ---------------------------------------------------------------------------
# Selftest & CLI
# ---------------------------------------------------------------------------

def _make_synthetic_repo(root: Path) -> None:
    files = {
        "README.md": "ok\n",
        "src/app.py": "print(1)\n",
        "02_Assets/logo.png": "x",
        "exports/report.pdf": "x",
        "media/clip.mp4": "x",
        "cad/fixtures/bracket.stl": "x",
        "01_Legal/contract.txt": "x",
        ".env.local": "x",
        "data/train.parquet": "x",
        "models/weights.gguf": "x",
        "kernel/libfoo.so": "x",
        "pkg/__pycache__/mod.cpython-313.pyc": "x",
        ".venv/bin/activate": "x",
        "notes.txt.bak": "x",
        "run.log": "x",
        ".DS_Store": "x",
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def selftest() -> Dict[str, Any]:
    checks: Dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "repo"
        root.mkdir()
        _make_synthetic_repo(root)
        before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
        rm = build_roadmap("SyntheticRepo", scan_local_root(root), load_juniorassets_index(None))
        after = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
        cats = {c["rel_path"]: c["category"] for c in rm["candidates"]}
        checks["local_asset"] = cats.get("02_Assets/logo.png") == "asset" and cats.get("media/clip.mp4") == "asset"
        checks["cad_fixture_exempt"] = "cad/fixtures/bracket.stl" not in cats
        checks["local_private"] = all(
            cats.get(p) == "private_data"
            for p in ("01_Legal/contract.txt", ".env.local", "data/train.parquet", "models/weights.gguf")
        )
        checks["local_binary"] = (
            cats.get("kernel/libfoo.so") == "binary_or_artifact" and cats.get(".venv/bin/activate") == "binary_or_artifact"
        )
        checks["local_clutter"] = all(
            cats.get(p) == "non_functional_clutter" for p in ("notes.txt.bak", "run.log", ".DS_Store")
        )
        checks["clean_files_ignored"] = "README.md" not in cats and "src/app.py" not in cats
        checks["zero_deletes"] = before == after and rm["delete_executed"] is False
        checks["carrier_roundtrip"] = all(c["carrier_roundtrip_exact"] for c in rm["candidates"])
        checks["archive_targets"] = all(
            c["archive_target"] == f"JuniorAssets/SyntheticRepo/{c['rel_path']}" for c in rm["candidates"]
        )

        tree = Path(td) / "tree.json"
        tree.write_text(
            json.dumps(
                {
                    "tree": [
                        {"path": "assets/banner.jpg", "type": "blob", "size": 10},
                        {"path": "old/dump.tmp", "type": "blob", "size": 3},
                        {"path": "lib/x.dylib", "type": "blob", "size": 7},
                        {"path": "src", "type": "tree"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        ja = Path(td) / "ja.json"
        ja.write_text(json.dumps({"tree": [{"path": "TreeRepo/assets/banner.jpg", "type": "blob"}]}), encoding="utf-8")
        rm2 = build_roadmap("TreeRepo", load_tree_json(tree), load_juniorassets_index(ja))
        st2 = {c["rel_path"]: c for c in rm2["candidates"]}
        checks["tree_archived_marked"] = (
            st2["assets/banner.jpg"]["archive_status"] == "archived_in_juniorassets"
            and st2["assets/banner.jpg"]["needs_owner_approval_to_delete"] is True
        )
        checks["tree_queued_marked"] = (
            st2["old/dump.tmp"]["archive_status"] == "queued_for_archive"
            and st2["lib/x.dylib"]["archive_status"] == "queued_for_archive"
        )

        recs = memory_records_from_candidates(rm["candidates"])
        q = query_cleanup_memory(recs, "private_data", k=5, meta=record_meta(rm["candidates"]))
        checks["memory_recall"] = bool(q["hits"]) and q["hits"][0].get("category") == "private_data"
        mj = Path(td) / "mem.jsonl"
        write_memory_jsonl(mj, rm["candidates"])
        recs2, meta2 = load_memory_jsonl(mj)
        checks["memory_jsonl_roundtrip"] = len(recs2) == len(rm["candidates"])
        q2 = query_cleanup_memory(recs2, "SyntheticRepo", k=3, meta=meta2)
        checks["memory_jsonl_recall"] = bool(q2["hits"]) and all(h.get("repo") == "SyntheticRepo" for h in q2["hits"])
        try:
            write_memory_jsonl(Path(td) / "02_Assets" / "mem.jsonl", rm["candidates"])
            checks["pack78_forbidden_write_rejected"] = False
        except ValueError:
            checks["pack78_forbidden_write_rejected"] = True
        checks["markdown"] = "JuniorAssets archive roadmap" in roadmap_markdown(rm)

    status = build_cleanup_workflow_status()
    checks["pin_registry_28"] = status["pin_registry"].get("module_count") == 28
    checks["safety_flags"] = all(status[k] == v for k, v in SAFETY_FLAGS.items())
    ok = all(checks.values())
    return {
        **SAFETY_FLAGS,
        "workflow": WORKFLOW_ID,
        "selftest": "PASS" if ok else "FAIL",
        "ok": ok,
        "checks": checks,
        "pin_module_count": status["pin_registry"].get("module_count"),
        "carrier_tier": status["carrier_tier"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="JuniorLLM read-only repo cleanup & JuniorAssets archive roadmap")
    ap.add_argument("--scan-root", type=Path, help="local checkout to scan read-only (metadata only)")
    ap.add_argument("--tree-json", type=Path, help="GitHub-connector tree JSON snapshot (or newline path list)")
    ap.add_argument("--repo", default="JuniorHome", help="repository slug")
    ap.add_argument("--juniorassets-json", type=Path, help="optional cloudcover95/JuniorAssets tree snapshot")
    ap.add_argument("--roadmap-out", type=Path, help="write roadmap JSON here")
    ap.add_argument("--markdown-out", type=Path, help="write roadmap Markdown here")
    ap.add_argument("--memory-jsonl", type=Path, help="write (or, with --query and no scan, read) memory JSONL")
    ap.add_argument("--query", help="recall prior candidates by repo slug or category")
    ap.add_argument("--status", action="store_true", help="print read-only workflow status")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.selftest:
            out = selftest()
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0 if out["ok"] else 1

        if args.scan_root is None and args.tree_json is None:
            if args.query and args.memory_jsonl and Path(args.memory_jsonl).is_file():
                recs, meta = load_memory_jsonl(args.memory_jsonl)
                out = query_cleanup_memory(recs, args.query, k=5, meta=meta)
            else:
                out = build_cleanup_workflow_status()
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0 if out.get("ok", True) else 1

        if args.scan_root is not None and args.tree_json is not None:
            raise ValueError("choose_one_of_scan_root_or_tree_json")
        scan = scan_local_root(args.scan_root) if args.scan_root is not None else load_tree_json(args.tree_json)
        roadmap = build_roadmap(args.repo, scan, load_juniorassets_index(args.juniorassets_json))

        written: Dict[str, str] = {}
        if args.roadmap_out:
            p = _check_safe_write_path(args.roadmap_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(roadmap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            written["roadmap_out"] = str(p)
        if args.markdown_out:
            p = _check_safe_write_path(args.markdown_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(roadmap_markdown(roadmap), encoding="utf-8")
            written["markdown_out"] = str(p)
        if args.memory_jsonl:
            written["memory_jsonl"] = str(write_memory_jsonl(args.memory_jsonl, roadmap["candidates"]))
        if written:
            roadmap["written"] = written
        if args.query:
            roadmap["query_result"] = query_cleanup_memory(
                memory_records_from_candidates(roadmap["candidates"]),
                args.query,
                k=5,
                meta=record_meta(roadmap["candidates"]),
            )
        print(json.dumps(roadmap, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({**SAFETY_FLAGS, "ok": False, "error": f"{type(exc).__name__}:{exc}"}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
