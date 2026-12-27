"""engine_mt: thin ctypes entry for the pthreads multithreaded ternary forward pass (libfwd_mt.so).

Protocol: goldend-osai-omega/1
Pure user-space (ring 3); no kernel component.

Build (from the repo root):
    cc -O3 -std=c99 -fPIC -shared -pthread ports/fwd/fwd_mt.c -lm -o ports/fwd/libfwd_mt.so

fwd_mt.c includes the unchanged fwd.c, so libfwd_mt.so also exports the
single-thread fwd_* entry points. Do not link fwd_mt.c and fwd.c together.
"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

from .engine import CForwardEngine, _CFwdModelHead, _CFwdStateHead

PROTOCOL = "goldend-osai-omega/1"

_MOD_DIR = Path(__file__).resolve().parent
_MT_SRC = _MOD_DIR / "fwd_mt.c"
_DEFAULT_SO = _MOD_DIR / "libfwd_mt.so"


def build_mt_lib(out_path: Path | None = None, cc: str = "cc", extra_flags: list[str] | None = None) -> Path:
    target = Path(out_path) if out_path else _DEFAULT_SO
    cmd = [
        cc, "-O3", "-std=c99", "-fPIC", "-shared", "-pthread", "-Wall", "-Wextra",
        *(extra_flags or []),
        str(_MT_SRC), "-lm", "-o", str(target),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"failed to build {target}: {p.stderr}")
    return target


def load_mt_lib(so_path: Path | None = None) -> ctypes.CDLL:
    p = Path(so_path) if so_path else _DEFAULT_SO
    if not p.is_file():
        build_mt_lib(p)
    lib = ctypes.CDLL(str(p))
    lib.fwd_mt_resolve_threads.argtypes = [ctypes.c_int]
    lib.fwd_mt_resolve_threads.restype = ctypes.c_int
    lib.fwd_mt_pool_create.argtypes = [ctypes.c_int]
    lib.fwd_mt_pool_create.restype = ctypes.c_void_p
    lib.fwd_mt_pool_free.argtypes = [ctypes.c_void_p]
    lib.fwd_mt_pool_free.restype = None
    lib.fwd_mt_pool_threads.argtypes = [ctypes.c_void_p]
    lib.fwd_mt_pool_threads.restype = ctypes.c_int
    lib.fwd_mt_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.fwd_mt_step.restype = ctypes.c_int
    lib.fwd_mt_generate.argtypes = [
        ctypes.c_void_p,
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
    lib.fwd_mt_generate.restype = ctypes.c_size_t
    return lib


class CForwardEngineMT(CForwardEngine):
    """CForwardEngine that runs the forward pass on a persistent pthread pool.

    threads: explicit count > 0; 0 or None uses FWD_THREADS, else 1.
    Bad values (negative, non-numeric FWD_THREADS) fall back to 1; counts are
    clamped to [1, 256] by the C library.
    """

    def __init__(self, gguf_path: str | Path, threads: int | None = None, so_path: Path | None = None):
        mt = load_mt_lib(so_path)
        # Load the model and state through the unchanged single-thread wrapper,
        # pointed at libfwd_mt.so (which contains fwd.c).
        super().__init__(gguf_path, so_path=Path(so_path) if so_path else _DEFAULT_SO)
        self._mt = mt
        req = 0 if threads is None else int(threads)
        self._pool = mt.fwd_mt_pool_create(req)
        if not self._pool:
            self.close()
            raise RuntimeError("fwd_mt_pool_create failed")
        self.threads = int(mt.fwd_mt_pool_threads(self._pool))

    def forward_logits(self, token_ids: list[int]) -> np.ndarray:
        """Run the multithreaded forward pass over token_ids; returns [len, vocab] float32."""
        if not self._pool:
            raise RuntimeError("engine is closed")
        self.reset()
        T = len(token_ids)
        V = self.cfg.vocab_size
        out = np.empty((T, V), dtype=np.float32)
        st_head = ctypes.cast(self._state, ctypes.POINTER(_CFwdStateHead)).contents
        for pos, tid in enumerate(token_ids):
            rc = self._mt.fwd_mt_step(self._pool, self._model, self._state, int(tid), int(pos))
            if rc != 0:
                raise RuntimeError(f"fwd_mt_step failed with code {rc} at pos={pos}, tid={tid}")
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
        if not self._pool:
            raise RuntimeError("engine is closed")
        n_p = len(prompt_ids)
        p_arr = (ctypes.c_uint32 * n_p)(*[int(x) for x in prompt_ids])
        o_arr = (ctypes.c_uint32 * max_new)()
        n_gen = self._mt.fwd_mt_generate(
            self._pool,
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
        pool = getattr(self, "_pool", None)
        if pool:
            self._mt.fwd_mt_pool_free(pool)
            self._pool = None
        super().close()


def default_threads() -> int:
    """Thread count the library picks when none is given (FWD_THREADS or 1)."""
    return int(load_mt_lib().fwd_mt_resolve_threads(0))


__all__ = ["PROTOCOL", "build_mt_lib", "load_mt_lib", "CForwardEngineMT", "default_threads"]
