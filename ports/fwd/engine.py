"""engine: ctypes wrapper for the C99 ternary transformer forward pass (libfwd.so).

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
import numpy as np

from .ref import ModelConfig

PROTOCOL = "goldend-osai-omega/1"

_MOD_DIR = Path(__file__).resolve().parent
_C_SRC = _MOD_DIR / "fwd.c"
_DEFAULT_SO = _MOD_DIR / "libfwd.so"


class _CFwdConfig(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("dim", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("ffn_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rope_theta", ctypes.c_float),
        ("rms_eps", ctypes.c_float),
        ("tie_embeddings", ctypes.c_uint32),
    ]


class _CFwdModelHead(ctypes.Structure):
    _fields_ = [("cfg", _CFwdConfig)]


class _CFwdStateHead(ctypes.Structure):
    _fields_ = [
        ("cfg", _CFwdConfig),
        ("x", ctypes.POINTER(ctypes.c_float)),
        ("xb", ctypes.POINTER(ctypes.c_float)),
        ("xb2", ctypes.POINTER(ctypes.c_float)),
        ("q", ctypes.POINTER(ctypes.c_float)),
        ("k", ctypes.POINTER(ctypes.c_float)),
        ("v", ctypes.POINTER(ctypes.c_float)),
        ("att", ctypes.POINTER(ctypes.c_float)),
        ("hb", ctypes.POINTER(ctypes.c_float)),
        ("hb2", ctypes.POINTER(ctypes.c_float)),
        ("logits", ctypes.POINTER(ctypes.c_float)),
    ]


def build_c_lib(out_path: Path | None = None, cc: str = "cc", extra_flags: list[str] | None = None) -> Path:
    target = Path(out_path) if out_path else _DEFAULT_SO
    cmd = [
        cc, "-O3", "-std=c99", "-fPIC", "-shared", "-Wall", "-Wextra",
        *(extra_flags or []),
        str(_C_SRC), "-lm", "-o", str(target),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"failed to build {target}: {p.stderr}")
    return target


def load_lib(so_path: Path | None = None) -> ctypes.CDLL:
    p = Path(so_path) if so_path else _DEFAULT_SO
    if not p.is_file():
        build_c_lib(p)
    lib = ctypes.CDLL(str(p))
    lib.fwd_has_neon.argtypes = []
    lib.fwd_has_neon.restype = ctypes.c_int
    lib.fwd_load_gguf.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.fwd_load_gguf.restype = ctypes.c_void_p
    lib.fwd_model_free.argtypes = [ctypes.c_void_p]
    lib.fwd_model_free.restype = None
    lib.fwd_state_create.argtypes = [ctypes.POINTER(_CFwdConfig)]
    lib.fwd_state_create.restype = ctypes.c_void_p
    lib.fwd_state_reset.argtypes = [ctypes.c_void_p]
    lib.fwd_state_reset.restype = None
    lib.fwd_state_free.argtypes = [ctypes.c_void_p]
    lib.fwd_state_free.restype = None
    lib.fwd_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.fwd_step.restype = ctypes.c_int
    lib.fwd_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.fwd_generate.restype = ctypes.c_size_t
    return lib


class CForwardEngine:
    """High-level wrapper running full transformer forward/generate loops in C."""

    def __init__(self, gguf_path: str | Path, so_path: Path | None = None):
        self._lib = load_lib(so_path)
        err = ctypes.create_string_buffer(256)
        self._model = self._lib.fwd_load_gguf(str(gguf_path).encode("utf-8"), err, 256)
        if not self._model:
            raise RuntimeError(f"fwd_load_gguf failed: {err.value.decode('utf-8', 'replace')}")
        head = ctypes.cast(self._model, ctypes.POINTER(_CFwdModelHead)).contents
        c = head.cfg
        self.cfg = ModelConfig(
            vocab_size=c.vocab_size,
            dim=c.dim,
            n_layers=c.n_layers,
            n_heads=c.n_heads,
            n_kv_heads=c.n_kv_heads,
            ffn_dim=c.ffn_dim,
            max_seq_len=c.max_seq_len,
            rope_theta=c.rope_theta,
            rms_eps=c.rms_eps,
            tie_embeddings=bool(c.tie_embeddings),
        )
        self._state = self._lib.fwd_state_create(ctypes.byref(head.cfg))
        if not self._state:
            self._lib.fwd_model_free(self._model)
            self._model = None
            raise RuntimeError("fwd_state_create failed")

    @property
    def has_neon(self) -> bool:
        return bool(self._lib.fwd_has_neon())

    def reset(self) -> None:
        self._lib.fwd_state_reset(self._state)

    def forward_logits(self, token_ids: list[int]) -> np.ndarray:
        """Run C forward pass over token_ids and return logits [len(token_ids), vocab_size]."""
        self.reset()
        T = len(token_ids)
        V = self.cfg.vocab_size
        out = np.empty((T, V), dtype=np.float32)
        st_head = ctypes.cast(self._state, ctypes.POINTER(_CFwdStateHead)).contents
        for pos, tid in enumerate(token_ids):
            rc = self._lib.fwd_step(self._model, self._state, int(tid), int(pos))
            if rc != 0:
                raise RuntimeError(f"fwd_step failed with code {rc} at pos={pos}, tid={tid}")
            out[pos] = np.ctypeslib.as_array(st_head.logits, shape=(V,)).copy()
        return out

    def generate(
        self,
        prompt_ids: list[int],
        max_new: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int = 257,
        seed: int = 42,
    ) -> list[int]:
        if not prompt_ids:
            return []
        n_p = len(prompt_ids)
        p_arr = (ctypes.c_uint32 * n_p)(*[int(x) for x in prompt_ids])
        o_arr = (ctypes.c_uint32 * max_new)()
        n_gen = self._lib.fwd_generate(
            self._model,
            self._state,
            p_arr,
            n_p,
            o_arr,
            max_new,
            float(temperature),
            int(top_k),
            int(eos_id),
            int(seed),
        )
        return [int(o_arr[i]) for i in range(n_gen)]

    def close(self) -> None:
        if getattr(self, "_state", None):
            self._lib.fwd_state_free(self._state)
            self._state = None
        if getattr(self, "_model", None):
            self._lib.fwd_model_free(self._model)
            self._model = None

    def __del__(self):
        self.close()


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    _signal = "ports.fwd.engine C99 ternary forward ctypes wrapper protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.fwd.engine gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    return {
        "protocol": _PROTOCOL,
        "module": "ports.fwd.engine",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": {k: FLAGS[k] for k in
                  ("mint", "socket", "fetch", "model_pull", "ue5_launch")},
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }
