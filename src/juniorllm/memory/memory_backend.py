# path: src/juniorllm/memory/memory_backend.py

"""
MemoryBackend implementations for SHEEPMemory.

This module provides the storage abstraction layer.

- InMemoryBackend: Fast default
- JuniorMemSysBackend: Designed for integration with JuniorMemSys
  (the ecosystem's persistent topological long-term memory system).

When fully integrated, JuniorMemSysBackend will delegate storage and
complex queries (TDA, persistence landscapes, etc.) to JuniorMemSys.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class MemoryBackend(ABC):
    @abstractmethod
    def store_awakening(self, record: Dict[str, Any]) -> None:
        pass

    @abstractmethod
    def get_history(self, last_n: int = 50) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def store_consolidated_insights(self, insights: Dict[str, Any]) -> None:
        pass

    @abstractmethod
    def get_consolidated_insights(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def store_performance(self, profile: str, value: float) -> None:
        pass

    @abstractmethod
    def get_performance(self, profile: str) -> float:
        pass

    @abstractmethod
    def store_lifecycle(self, profile: str, data: Dict[str, Any]) -> None:
        pass

    @abstractmethod
    def get_lifecycle(self, profile: str) -> Dict[str, Any]:
        pass


class InMemoryBackend(MemoryBackend):
    """Default in-memory implementation. Fast and simple."""

    def __init__(self):
        self._history: List[Dict[str, Any]] = []
        self._consolidated_insights: Dict[str, Any] = {}
        self._performance: Dict[str, float] = {}
        self._lifecycle: Dict[str, Dict[str, Any]] = {}

    def store_awakening(self, record: Dict[str, Any]) -> None:
        self._history.append(record)

    def get_history(self, last_n: int = 50) -> List[Dict[str, Any]]:
        return self._history[-last_n:]

    def store_consolidated_insights(self, insights: Dict[str, Any]) -> None:
        self._consolidated_insights = insights

    def get_consolidated_insights(self) -> Dict[str, Any]:
        return self._consolidated_insights.copy()

    def store_performance(self, profile: str, value: float) -> None:
        self._performance[profile] = value

    def get_performance(self, profile: str) -> float:
        return self._performance.get(profile, 0.0)

    def store_lifecycle(self, profile: str, data: Dict[str, Any]) -> None:
        self._lifecycle[profile] = data

    def get_lifecycle(self, profile: str) -> Dict[str, Any]:
        return self._lifecycle.get(profile, {}).copy()


class JuniorMemSysBackend(MemoryBackend):
    """
    Backend designed for integration with JuniorMemSys.

    Current state: Functional stub (delegates to in-memory for compatibility).

    Integration roadmap:
    - When JuniorMemSys is ready, replace internal storage with calls to
      JuniorMemSys methods for persistent storage and topological queries.
    - SHEEPMemory can then benefit from long-term memory, TDA-based retrieval,
      and cross-component memory sharing.

    This class serves as the official bridge between the fast reasoning
    memory (SHEEPMemory) and the ecosystem's long-term memory system.
    """

    def __init__(self):
        self._fallback = InMemoryBackend()
        self._memsys_instance = None  # Will hold real JuniorMemSys connection
        self._connected = False

    def store_awakening(self, record: Dict[str, Any]) -> None:
        # TODO: When integrated:
        #   - Add topological features (e.g. persistence diagram summary)
        #   - Call self._memsys_instance.store_memory(record, metadata=...)
        self._fallback.store_awakening(record)

    def get_history(self, last_n: int = 50) -> List[Dict[str, Any]]:
        # TODO: Replace with topological query from JuniorMemSys when available
        return self._fallback.get_history(last_n)

    def store_consolidated_insights(self, insights: Dict[str, Any]) -> None:
        # TODO: Store as high-level consolidated memory object in JuniorMemSys
        self._fallback.store_consolidated_insights(insights)

    def get_consolidated_insights(self) -> Dict[str, Any]:
        return self._fallback.get_consolidated_insights()

    def store_performance(self, profile: str, value: float) -> None:
        self._fallback.store_performance(profile, value)

    def get_performance(self, profile: str) -> float:
        return self._fallback.get_performance(profile)

    def store_lifecycle(self, profile: str, data: Dict[str, Any]) -> None:
        self._fallback.store_lifecycle(profile, data)

    def get_lifecycle(self, profile: str) -> Dict[str, Any]:
        return self._fallback.get_lifecycle(profile)

    # === Integration helper methods ===

    def connect_to_memsys(self, memsys_instance: Any = None):
        """Establish connection to a JuniorMemSys instance."""
        self._memsys_instance = memsys_instance
        self._connected = True
        print("[JuniorMemSysBackend] Connected to JuniorMemSys (stub mode).")

    def is_connected(self) -> bool:
        return self._connected

    def persist_to_memsys(self):
        """Future method: Flush current state to JuniorMemSys for long-term storage."""
        if not self._connected:
            print("[JuniorMemSysBackend] Not connected to JuniorMemSys yet.")
            return
        # TODO: Implement real persistence logic here
        print("[JuniorMemSysBackend] Persisting to JuniorMemSys... (not yet implemented)")


# ---------------------------------------------------------------------------
# Thin read-only local memory backend for JuniorLLM (additive).
# Protocol: goldend-osai-omega/1
# - status='stub_unconnected' when no local read-only store is injected and the
#   private backend is absent (no clone, no model_pull, no network).
# - status='local_read_only' when an explicit JSONL path or in-memory corpus is
#   injected, strictly rejecting .parquet and any 01_Legal / 02_Assets traversal.
# - Uses kernel.bench.i2s_protocol_opt.i2s_hamming_batch lazily with Python fallback.
# - Enforces Pack 78 separation: rejects curated-only training sets as retrieval indices.
# The SHEEPMemory backends above are unchanged.
# ---------------------------------------------------------------------------

import hashlib
import json
from dataclasses import dataclass

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
FORBIDDEN_PATH_PARTS = ("01_legal", "02_assets")


def _check_safe_local_path(path: Path) -> None:
    lower_parts = {p.lower() for p in path.parts}
    if lower_parts.intersection(FORBIDDEN_PATH_PARTS):
        raise ValueError(f"forbidden_path_rejected:{path}")
    if path.suffix.lower() == ".parquet":
        raise ValueError(f"parquet_forbidden:{path}")


def _py_i2s_hamming(a_hex: str, b_hex: str) -> int:
    """Pure-Python fallback matching kernel.bench.i2s_protocol_opt.i2s_hamming_batch.

    Whole-word bit Hamming over the shared prefix; each trailing byte of the
    longer operand counts as 8 differing bits (same convention as the optimized scorer).
    """
    ba = bytes.fromhex(a_hex)
    bb = bytes.fromhex(b_hex)
    n = min(len(ba), len(bb))
    dist = int.from_bytes(ba[:n], "big").__xor__(int.from_bytes(bb[:n], "big")).bit_count() if n else 0
    dist += abs(len(ba) - len(bb)) * 8
    return dist


def _score_i2s_hamming_batch(query_hex: str, candidate_hexes: Sequence[str]) -> Tuple[List[int], str]:
    if not candidate_hexes:
        return [], "empty"
    try:
        from kernel.bench.i2s_protocol_opt import i2s_hamming_batch  # type: ignore

        return list(i2s_hamming_batch(query_hex, list(candidate_hexes))), "i2s_protocol_opt"
    except Exception:
        return [_py_i2s_hamming(query_hex, c) for c in candidate_hexes], "python_reference"


@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    domain: str
    i2s_hex: str
    i2s_map: str = "gaia_i2s"
    text_preview: str = ""


class JuniorLLMMemoryBackend:
    """Read-only local memory adapter; zero writes, zero network, zero model pulls."""

    def __init__(
        self,
        local_jsonl_path: Optional[Path] = None,
        records: Optional[Iterable[MemoryRecord]] = None,
        is_curated_subset: bool = False,
    ) -> None:
        if is_curated_subset:
            raise ValueError("pack78_violation:curated_training_subset_forbidden_as_retrieval_index")
        self._source_path: Optional[Path] = None
        self._records: List[MemoryRecord] = []
        self._mode: str = "stub_unconnected"

        if records is not None:
            self._records = list(records)
            self._mode = "local_read_only"
        elif local_jsonl_path is not None:
            p = Path(local_jsonl_path)
            _check_safe_local_path(p)
            self._source_path = p
            if p.is_file():
                self._records = self._load_jsonl_readonly(p)
                self._mode = "local_read_only"
            else:
                self._mode = "stub_unconnected"

    @staticmethod
    def _load_jsonl_readonly(path: Path) -> List[MemoryRecord]:
        out: List[MemoryRecord] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                raw = raw.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                i2s_hex = str(obj.get("i2s_hex", "")).strip()
                if not i2s_hex:
                    continue
                out.append(
                    MemoryRecord(
                        record_id=str(obj.get("id", f"row-{line_no}")),
                        domain=str(obj.get("domain", "unknown")),
                        i2s_hex=i2s_hex,
                        i2s_map=str(obj.get("i2s_map", "gaia_i2s")),
                        text_preview=str(obj.get("text_preview", ""))[:160],
                    )
                )
        return out

    def status(self) -> Dict[str, Any]:
        canon = json.dumps(
            {"mode": self._mode, "count": len(self._records), "protocol": PROTOCOL},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        receipt = hashlib.sha256(canon).hexdigest()[:16]
        carrier_tier = "l0_stdlib"
        carrier_receipt = receipt
        try:
            from kernel.engines import carrier_layer as _cl

            _lib, _path, _ident = _cl._load_l1_lib()
            carrier_tier = "l1_c11_cached" if _lib is not None else "l0_stdlib"
            carrier_receipt = _cl.canonical_close(
                _cl.GENESIS_CLOSE,
                f"juniorllm_mem:{self._mode}:{len(self._records)}",
                f"tier={carrier_tier}|rate={RATE}",
            )
        except Exception:
            pass
        return {
            "status": self._mode,
            "connected": self._mode == "local_read_only",
            "read_only": True,
            "record_count": len(self._records),
            "source_present": self._source_path.is_file() if self._source_path else False,
            "protocol": PROTOCOL,
            "rate": RATE,
            "carrier_tier": carrier_tier,
            "carrier_receipt": carrier_receipt,
            "model_pull": False,
            "network": False,
            "parquet": False,
            "svd": False,
            "watts_measured": False,
            "receipt": receipt,
        }

    def query_topk(self, query_hex: str, k: int = 5, i2s_map: str = "gaia_i2s") -> Dict[str, Any]:
        if self._mode != "local_read_only" or not self._records or k <= 0:
            return {
                "status": self._mode,
                "scorer": "none",
                "carrier_tier": "l0_stdlib",
                "carrier_receipt": None,
                "hits": [],
                "abstain": True,
            }
        # Never silently mix gaia_i2s and ms_i2s records.
        eligible = [r for r in self._records if r.i2s_map == i2s_map]
        if not eligible:
            return {
                "status": self._mode,
                "scorer": "none",
                "carrier_tier": "l0_stdlib",
                "carrier_receipt": None,
                "hits": [],
                "abstain": True,
            }

        carrier_tier = "l0_stdlib"
        carrier_receipt: Optional[str] = None
        try:
            from kernel.engines import carrier_layer as _cl

            res = _cl.carrier_hamming_topk(
                query_hex,
                [r.i2s_hex for r in eligible],
                k=k,
                i2s_map=i2s_map,
                prefer_l1=True,
            )
            ranked = res["ranked"]
            scorer = res["scorer"]
            carrier_tier = res["carrier_tier"]
            carrier_receipt = res["carrier_receipt"]
        except Exception:
            dists, scorer = _score_i2s_hamming_batch(query_hex, [r.i2s_hex for r in eligible])
            # Deterministic tie-keeps-first ordering via original index.
            ranked = sorted(enumerate(dists), key=lambda pair: (pair[1], pair[0]))[:k]
        hits = [
            {
                "record_id": eligible[idx].record_id,
                "domain": eligible[idx].domain,
                "hamming": int(dist),
                "i2s_map": eligible[idx].i2s_map,
                "text_preview": eligible[idx].text_preview,
            }
            for idx, dist in ranked
        ]
        return {
            "status": self._mode,
            "scorer": scorer,
            "carrier_tier": carrier_tier,
            "carrier_receipt": carrier_receipt,
            "i2s_map": i2s_map,
            "hits": hits,
            "abstain": len(hits) == 0,
        }


# === Additive: thin read-only local path (goldend-osai-omega/1) ===
#
# Reports whether the in-tree JuniorMemSys surface (ports/brain/memsys_palace.py)
# is locally readable, while the private JuniorLLM backend stays
# "stub_unconnected" whenever it is absent. Read-only: never clones JuniorLLM,
# never pulls models, never writes, never starts a daemon, never connects.

LOCAL_PALACE_REL = "ports/brain/memsys_palace.py"
PRIVATE_BACKEND_MODULE = "JuniorLLM"


def _repo_root() -> Any:
    from pathlib import Path

    return Path(__file__).resolve().parents[3]


def _private_backend_present() -> bool:
    """True only if a top-level private ``JuniorLLM`` package is already importable.

    Uses importlib.util.find_spec, which does not execute the module. Never
    clones, downloads, or adds paths.
    """
    import importlib.util

    try:
        return importlib.util.find_spec(PRIVATE_BACKEND_MODULE) is not None
    except Exception:
        return False


def local_readonly_status() -> Dict[str, Any]:
    """Thin read-only local path for the JuniorLLM memory backend.

    - ``status`` stays ``"stub_unconnected"`` while the private JuniorLLM
      backend is absent (and stays unconnected even if it is present, because
      this probe never connects).
    - ``local_readonly`` describes the in-tree ``ports/brain/memsys_palace.py``
      metadata (protocol, rate, MSIS params, deterministic Gaia close) when the
      file is present and importable; otherwise it reports why it is not.
    """
    root = _repo_root()
    palace_path = root / LOCAL_PALACE_REL
    private_present = _private_backend_present()

    local: Dict[str, Any] = {
        "source": LOCAL_PALACE_REL,
        "present": palace_path.is_file(),
        "readable": False,
        "read_only": True,
    }
    if local["present"]:
        import sys

        root_str = str(root)
        if root_str not in sys.path:
            sys.path.append(root_str)
        try:
            from ports.brain import memsys_palace as _palace

            receipt = _palace.gaia_receipt()
            local.update(
                {
                    "readable": True,
                    "protocol": receipt.get("protocol", getattr(_palace, "PROTOCOL", None)),
                    "rate": receipt.get("rate", getattr(_palace, "RATE", None)),
                    "close": receipt.get("close"),
                    "msis_q": _palace.MSIS_Q,
                    "msis_n": _palace.MSIS_N,
                    "msis_m": _palace.MSIS_M,
                }
            )
        except Exception as exc:  # report, never repair
            local["error"] = type(exc).__name__

    return {
        "path": "src/juniorllm/memory/memory_backend.py",
        "status": "stub_unconnected",
        "connected": False,
        "private_backend": {
            "module": PRIVATE_BACKEND_MODULE,
            "present": private_present,
        },
        "local_readonly": local,
        "read_only": True,
        "cloned": False,
        "clone_attempted": False,
        "model_pull": False,
        "daemon_started": False,
        "bind": "127.0.0.1",
        "watts_measured": False,
    }
