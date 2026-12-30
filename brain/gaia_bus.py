# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Gaia Bus: Shared full-stack spine for paths, 22-ledger registry, trit math & hot cache.

Storage:  ~/.juniorhome/gaia_mesh/*.jsonl (TOML/JSON only; zero Parquet, zero private vaults)
Cache:    trit_cache + ham_pq + receipt_cache (cap=64) | gaia_tick scale*0.97 floor 0.35
Math:     Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> canonical I2_S hex
          (LSB-first 4 trits/byte: 0->0b00, +1->0b01, -1->0b10)
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROTOCOL = "goldend-osai-omega/1"
BIND_HOST = "127.0.0.1"
RATE = 0.05
KERNEL_VERSION = "6.18.70"
V00_GOLDEN_HASH = "b46e52d5792bbc3e"
N_DIM = 32
CAP_DIM = 64

FLAGS: Dict[str, bool] = {
    "mint": False,
    "socket": False,
    "layer_one": False,
    "fetch": False,
    "model_pull": False,
    "ue5_launch": False,
    "ml_kem": False,
    "docker_default": False,
    "svd_removed": True,
}

def _resolve_workspace_root(home_root: Path) -> Path:
    for anc in home_root.parents:
        if (anc / "docs" / "ECOSYSTEM_MAP.md").is_file() or (anc / "BitNet-mlx").is_dir() or (anc / "JuniorLLM").is_dir():
            return anc
    return home_root.parent


HOME_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = _resolve_workspace_root(HOME_ROOT)
DEFAULT_MESH = Path.home() / ".juniorhome" / "gaia_mesh"
FALLBACK_MESH = HOME_ROOT / "archive" / "gaia_mesh_local"
DEFAULT_VAULT = Path.home() / "JuniorBrain-Vault"
ZERO_TRUST_SKIP_DIRS = {".obsidian", ".trash", ".git", "01_legal", "02_assets", "financial", "juniorsolana"}

_I2S_ENC = {0: 0, 1: 1, -1: 2}
_I2S_DEC = {0: 0, 1: 1, 2: -1, 3: 0}

# Canonical 22-ledger registry (Land x Sea + JuniorMCE + Tri-Pack microservices)
LEDGER_REGISTRY: Dict[str, Dict[str, str]] = {
    "brain_activity_ledger.jsonl":     {"kingdom": "Land/Chronos",        "runtime": "notes", "folder": "01_Brain_Activity"},
    "web3node_gravity_ledger.jsonl":   {"kingdom": "Sea/Poseidon",        "runtime": "vault", "folder": "02_Web3Node_Gravity"},
    "quant_brain_vault.jsonl":         {"kingdom": "Land/Mnemosyne",      "runtime": "vault", "folder": "03_Quant_Brain_Vault"},
    "agi_decision_ledger.jsonl":       {"kingdom": "Land/Chronus",         "runtime": "os",    "folder": "04_AGI_Decisions"},
    "juniorstock_paper_gate.jsonl":    {"kingdom": "Sea/Poseidon",        "runtime": "stock", "folder": "05_JuniorStock_Paper"},
    "hephaestus_cad_ledger.jsonl":     {"kingdom": "Land/Hephaestus",     "runtime": "cad",   "folder": "06_Hephaestus_CAD"},
    "olympus_swarm_ledger.jsonl":      {"kingdom": "LandxSea/Olympus",    "runtime": "os",    "folder": "07_Olympus_Swarms"},
    "stellation_sandbox_ledger.jsonl": {"kingdom": "Sea/Pontus",          "runtime": "notes", "folder": "08_Stellation_Sandbox"},
    "model_router_ledger.jsonl":       {"kingdom": "Sea/Prometheus",      "runtime": "notes", "folder": "09_Model_Router"},
    "obsidian_trit_index.jsonl":       {"kingdom": "Land/Gaia",           "runtime": "vault", "folder": "10_Obsidian_Trit_Index"},
    "web3node_viewports_ledger.jsonl": {"kingdom": "Sea/Poseidon+Omega",  "runtime": "vault", "folder": "11_Web3Node_Viewports"},
    "autonomy_jobs_ledger.jsonl":      {"kingdom": "LandxSea/Autonomy",   "runtime": "os",    "folder": "12_Autonomy_Jobs"},
    "osai_boot_ledger.jsonl":          {"kingdom": "Land/Chronos+Gaia",   "runtime": "os",    "folder": "13_OSai_Boot_Tracks"},
    "cad_print_ledger.jsonl":          {"kingdom": "Land/Hephaestus",     "runtime": "cad",   "folder": "14_CAD_Print"},
    "hermes_ipc_ledger.jsonl":         {"kingdom": "Sea/Hermes",          "runtime": "os",    "folder": "15_Hermes_IPC"},
    "doc_sync_ledger.jsonl":           {"kingdom": "Land/Mnemosyne",      "runtime": "notes", "folder": "16_Doc_Sync"},
    "compute_envelope_ledger.jsonl":   {"kingdom": "Land/Envelope",       "runtime": "os",    "folder": "17_Compute_Envelope"},
    "pipeline_runs_ledger.jsonl":      {"kingdom": "LandxSea/Pipelines",  "runtime": "os",    "folder": "18_Pipeline_Runs"},
    "mce_gate_ledger.jsonl":           {"kingdom": "LandxSea/MCE",        "runtime": "os",    "folder": "19_MCE_Gate"},
    "web3node_mce_ledger.jsonl":       {"kingdom": "LandxSea/W3N-MCE",    "runtime": "vault", "folder": "20_Web3Node_MCE"},
    "temporal_durable_ledger.jsonl":   {"kingdom": "LandxSea/Temporal",   "runtime": "os",    "folder": "21_Temporal_Durable"},
    "activepieces_flows_ledger.jsonl": {"kingdom": "LandxSea/Activepieces", "runtime": "os",  "folder": "22_Activepieces_Flows"},
}

ACTIVE_RUNTIMES = ("vault", "media", "notes", "stock", "cad", "os")
ALLOWED_SCHEMAS = (
    "junior://osai/gaia.system",
    "junior://osai/golden",
    "junior://omega/job",
)
OMEGA_JOBS = ("dash-viewport", "gaia-spine", "terrain-obj", "agi-capsule")


def classify_kingdom(kingdom: str) -> str:
    """Map LEDGER_REGISTRY kingdom tag into 'land', 'sea', or 'land_x_sea'."""
    raw = (kingdom or "").strip().lower()
    if raw.startswith("landxsea") or raw.startswith("land_x_sea"):
        return "land_x_sea"
    if raw.startswith("land"):
        return "land"
    if raw.startswith("sea"):
        return "sea"
    raise ValueError(f"Unknown Gaia Bus kingdom classification: {kingdom!r}")


def partition_ledgers_land_vs_sea() -> Dict[str, Any]:
    """Partition the 22 canonical Gaia ledgers across Land (9), Sea (5), and LandxSea Bridge (8)."""
    buckets: Dict[str, List[str]] = {"land": [], "sea": [], "land_x_sea": []}
    by_runtime: Dict[str, List[str]] = {rt: [] for rt in ACTIVE_RUNTIMES}
    for fname, meta in sorted(LEDGER_REGISTRY.items()):
        dom = classify_kingdom(meta["kingdom"])
        buckets[dom].append(fname)
        rt = meta.get("runtime", "os")
        if rt in by_runtime:
            by_runtime[rt].append(fname)
    return {
        "protocol": PROTOCOL,
        "total": len(LEDGER_REGISTRY),
        "counts": {k: len(v) for k, v in buckets.items()},
        "land": buckets["land"],
        "sea": buckets["sea"],
        "land_x_sea": buckets["land_x_sea"],
        "by_runtime": by_runtime,
    }


def bootstrap_paths() -> None:
    """Register JuniorHome & sibling BitNet-mlx paths once."""
    candidates = (
        HOME_ROOT,
        HOME_ROOT / "brain",
        HOME_ROOT / "junioros",
        HOME_ROOT / "web3node",
        HOME_ROOT / "ports",
        HOME_ROOT / "scripts",
        WORKSPACE / "BitNet-mlx" / "src",
    )
    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


bootstrap_paths()


def popcount(x: int) -> int:
    """Python 3.9+ compatible population count."""
    v = int(x)
    return v.bit_count() if hasattr(int, "bit_count") else bin(v).count("1")


def pack_i2s_hex(trits: Iterable[int]) -> str:
    """Pack trits {-1, 0, +1} into canonical 2-bit I2_S hex (0->0, +1->1, -1->2)."""
    vals = [max(-1, min(1, int(t))) for t in trits]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0] * pad)
    out = bytearray(len(vals) // 4)
    for b_idx in range(len(out)):
        acc = 0
        base = b_idx << 2
        for k in range(4):
            acc |= _I2S_ENC[vals[base + k]] << (k << 1)
        out[b_idx] = acc
    return bytes(out).hex()


def junior_absmean(values: Iterable[float], winsor_p95: bool = True) -> Dict[str, Any]:
    """Canonical Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> I2_S hex packer."""
    ws = [float(v) for v in values]
    n = len(ws)
    if n == 0:
        return {
            "protocol": PROTOCOL,
            "rate": RATE,
            "tier": "T0",
            "scale": 0.0,
            "trits": [],
            "i2s_hex": "",
            "i2_s_hex": "",
            "pos_mask": 0,
            "neg_mask": 0,
            "energy": 0,
            "active": 0,
            "n": 0,
        }
    pad = (4 - (n % 4)) % 4
    padded = ws + ([0.0] * pad if pad else [])
    n_pad = len(padded)
    if winsor_p95:
        abs_sorted = sorted(abs(w) for w in padded)
        cap = abs_sorted[int((n_pad - 1) * 0.95)]
        clipped = [max(-cap, min(cap, w)) for w in padded]
    else:
        clipped = padded
    scale = (sum(abs(w) for w in clipped) / n_pad) if n_pad else 0.0
    pos_mask = 0
    neg_mask = 0
    trits_padded: List[int] = []
    active = 0
    if scale < 1e-9:
        scale = 0.0
        trits_padded = [0] * n_pad
    else:
        thresh = 0.5 * scale
        for i, w in enumerate(clipped):
            if w > thresh:
                t = 1
                if i < n:
                    pos_mask |= 1 << i
                    active += 1
            elif w < -thresh:
                t = -1
                if i < n:
                    neg_mask |= 1 << i
                    active += 1
            else:
                t = 0
            trits_padded.append(t)
    trits = trits_padded[:n]
    hx = pack_i2s_hex(trits_padded)
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "tier": "T0",
        "scale": scale,
        "trits": trits,
        "i2s_hex": hx,
        "i2_s_hex": hx,
        "pos_mask": pos_mask,
        "neg_mask": neg_mask,
        "energy": active,
        "active": active,
        "n": n,
    }


def ham_pq(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    """Exact bit-plane Hamming distance over packed pos/neg masks."""
    return popcount(int(a["pos_mask"]) ^ int(b["pos_mask"])) + popcount(int(a["neg_mask"]) ^ int(b["neg_mask"]))


def text_to_fieldcore_vec(text: str, dim: int = N_DIM) -> List[float]:
    """Deterministic zero-heap signed byte-trigram projection into n=32 fieldcore."""
    buckets = [0.0] * dim
    data = (text or "").encode("utf-8", errors="ignore")
    if not data:
        return buckets
    padded = b"  " + data + b"  "
    mask = dim - 1
    for i in range(len(padded) - 2):
        h = hashlib.blake2b(padded[i : i + 3], digest_size=4).digest()
        buckets[h[0] & mask] += 1.0 if (h[1] & 1) else -1.0
    return buckets


def seal_hashlib(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Compute hashlib PQ-ready receipt over object excluding any existing 'receipt' key."""
    body = {k: v for k, v in obj.items() if k != "receipt"}
    blob = json.dumps(body, sort_keys=True).encode("utf-8")
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "sha3_256": hashlib.sha3_256(blob).hexdigest(),
        "blake2b": hashlib.blake2b(blob, digest_size=32).hexdigest(),
        "ml_kem": False,
    }


def canonical_close(prev: str, pack_hex: str, note: str) -> str:
    """Canonical close = sha256(prev || pack || text)[:16]."""
    h = hashlib.sha256()
    h.update((prev or "").encode("utf-8"))
    if pack_hex:
        try:
            h.update(bytes.fromhex(pack_hex))
        except ValueError:
            h.update(pack_hex.encode("utf-8"))
    h.update((note or "").encode("utf-8"))
    return h.hexdigest()[:16]


def append_jsonl(path: Path, record: Dict[str, Any]) -> Path:
    """Append JSONL record; falls back to archive/gaia_mesh_local if ~/.juniorhome is blocked."""
    target = Path(path)
    line = json.dumps(record, sort_keys=True) + "\n"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line)
        return target
    except (PermissionError, FileExistsError, OSError):
        if str(target).startswith(str(DEFAULT_MESH)):
            fb = FALLBACK_MESH / target.name
            fb.parent.mkdir(parents=True, exist_ok=True)
            with fb.open("a", encoding="utf-8") as fh:
                fh.write(line)
            return fb
        raise


def verify_gaia_mesh_ledgers(mesh_dir: Path) -> Dict[str, Any]:
    """Verify hashlib receipt.sha256 and ml_kem=False across all *.jsonl files in mesh_dir."""
    root = Path(mesh_dir)
    if not root.is_dir():
        return {"all_valid": True, "files_scanned": 0, "records_verified": 0, "bad_records": []}
    files_scanned = 0
    records_verified = 0
    bad_records: List[Dict[str, Any]] = []
    for fp in sorted(root.glob("*.jsonl")):
        files_scanned += 1
        for line_no, raw in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            s = raw.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                bad_records.append({"file": fp.name, "line": line_no, "reason": "invalid_json"})
                continue
            receipt = rec.get("receipt") if isinstance(rec, dict) else None
            if not isinstance(receipt, dict):
                continue
            expected = seal_hashlib(rec)
            if receipt.get("ml_kem") is not False:
                bad_records.append({"file": fp.name, "line": line_no, "reason": "ml_kem_must_be_false"})
            elif receipt.get("sha256") != expected["sha256"]:
                bad_records.append({"file": fp.name, "line": line_no, "reason": "sha256_mismatch"})
            else:
                records_verified += 1
    return {
        "all_valid": len(bad_records) == 0,
        "files_scanned": files_scanned,
        "records_verified": records_verified,
        "bad_records": bad_records,
    }


class GaiaHotCache:
    """Shared LRU trit_cache + ham_pq + receipt_cache with gaia_tick zoom damping."""

    def __init__(self, cap: int = CAP_DIM) -> None:
        self.cap = cap
        self.trit_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.receipt_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.tree_zoom: float = 1.0

    def gaia_tick(self) -> float:
        self.tree_zoom = max(0.35, round(self.tree_zoom * 0.97, 6))
        return self.tree_zoom

    def put(self, key: str, packed: Dict[str, Any], receipt: Dict[str, Any]) -> int:
        prev = self.trit_cache.get(key)
        drift = ham_pq(prev, packed) if prev is not None else 0
        if key in self.trit_cache:
            self.trit_cache.move_to_end(key)
            self.receipt_cache.move_to_end(key)
        elif len(self.trit_cache) >= self.cap:
            self.trit_cache.popitem(last=False)
            self.receipt_cache.popitem(last=False)
        self.trit_cache[key] = packed
        self.receipt_cache[key] = receipt
        return drift

    def nearest(self, query_packed: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
        scored = [
            {"key": k, "ham_pq": ham_pq(query_packed, pk), "i2s_hex": pk.get("i2s_hex", "")}
            for k, pk in self.trit_cache.items()
        ]
        scored.sort(key=lambda x: x["ham_pq"])
        return scored[:top_k]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "cap": self.cap,
            "trit_cache_len": len(self.trit_cache),
            "receipt_cache_len": len(self.receipt_cache),
            "tree_zoom": self.tree_zoom,
        }


HOT_CACHE = GaiaHotCache()


def selftest() -> Dict[str, Any]:
    assert len(LEDGER_REGISTRY) == 22
    part = partition_ledgers_land_vs_sea()
    assert part["counts"] == {"land": 9, "sea": 6, "land_x_sea": 7}, part["counts"]
    assert FLAGS["svd_removed"] is True and FLAGS["ml_kem"] is False and FLAGS["ue5_launch"] is False
    pk = junior_absmean([0.0, 1.0, -1.0, 0.0])
    assert pk["trits"] == [0, 1, -1, 0] and pk["i2s_hex"] == "24" and pk["i2_s_hex"] == "24"
    cache = GaiaHotCache(cap=4)
    z1 = cache.gaia_tick()
    assert z1 == 0.97
    for _ in range(100):
        zf = cache.gaia_tick()
    assert zf == 0.35

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "test_ledger.jsonl"
        rec = {"ledger": "test", "protocol": PROTOCOL, "i2s_hex": pk["i2s_hex"]}
        rec["receipt"] = seal_hashlib(rec)
        append_jsonl(lp, rec)
        ok_v = verify_gaia_mesh_ledgers(Path(td))
        assert ok_v["all_valid"] is True and ok_v["records_verified"] == 1
        # Tamper check
        bad = dict(rec)
        bad["i2s_hex"] = "ff"
        lp.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        bad_v = verify_gaia_mesh_ledgers(Path(td))
        assert bad_v["all_valid"] is False

    note = f"receipt: gaia_bus selftest | ledgers={len(LEDGER_REGISTRY)} | canonical_i2s=true | rate={RATE}"
    cl = canonical_close("cd6846b", pk["i2s_hex"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "ledgers_registered": len(LEDGER_REGISTRY),
        "canonical_i2s_hex": pk["i2s_hex"],
        "tamper_detected": True,
        "note": note,
        "close": cl,
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
