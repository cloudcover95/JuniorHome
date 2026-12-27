"""slot: the local model slot for in-house inference (JuniorHome + JuniorOSai + goldend).

Protocol: goldend-osai-omega/1

The main path is one in-house local model file (GGUF, about 4B parameters to start)
that the user places on disk, run directly by a local llama.cpp-style runtime on this
CPU. A loopback Ollama is only an optional second path. Nothing is ever downloaded.

Reads the GGUF header (metadata only, stdlib struct) to report name, architecture,
size, parameter count, quantization, license and the file's sha256. With no file the
state is "no model yet".

Honest limit: JuniorLLM / JuniorOSai ship ternary kernels (see engine.py) but no
in-house trained language-model weights and no runtime that generates text. Until an
in-house model file and a local runtime exist, this slot cannot produce AI answers.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

from . import config

PROTOCOL = config.PROTOCOL
NO_MODEL = "no model yet"

FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
              11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
              17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
              23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
              29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0"}

_FIXED = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
          6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}

RUNTIME_NAMES = ("llama-cli", "llama-completion")


class _Reader:
    def __init__(self, fh, limit):
        self.fh = fh
        self.limit = limit

    def read(self, n):
        if n < 0 or n > 512 * 1024 * 1024:
            raise ValueError("bad length in GGUF header")
        b = self.fh.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def value(self, t, depth=0):
        if t in _FIXED:
            f, n = _FIXED[t]
            return struct.unpack(f, self.read(n))[0]
        if t == 8:
            return self.string()
        if t == 9:
            if depth > 1:
                raise ValueError("nested arrays not supported")
            et = self.u32()
            n = self.u64()
            if n > 50_000_000:
                raise ValueError("array too large")
            if et == 8:
                keep = [self.string() for _ in range(min(n, 4))]
                for _ in range(max(0, n - 4)):
                    self.string()
                return {"array_len": n, "sample": keep}
            if et in _FIXED:
                f, sz = _FIXED[et]
                self.read(sz * n)
                return {"array_len": n}
            raise ValueError("bad array type")
        raise ValueError(f"unknown GGUF value type {t}")


def read_header(path) -> dict:
    """Parse GGUF magic, version, counts, metadata and tensor shapes. Reads no tensor data."""
    p = Path(path)
    out = {"path": str(p), "exists": p.is_file()}
    if not p.is_file():
        out["error"] = "file not found"
        return out
    out["bytes"] = p.stat().st_size
    try:
        with p.open("rb") as fh:
            r = _Reader(fh, out["bytes"])
            magic = r.read(4)
            if magic != b"GGUF":
                out["error"] = "not a GGUF file (magic is not GGUF)"
                return out
            version = r.u32()
            if version not in (2, 3):
                out["error"] = f"unsupported GGUF version {version}"
                return out
            n_tensors = r.u64()
            n_kv = r.u64()
            if n_kv > 100_000 or n_tensors > 10_000_000:
                raise ValueError("implausible header counts")
            meta = {}
            for _ in range(n_kv):
                k = r.string()
                t = r.u32()
                meta[k] = r.value(t)
            params = 0
            dtypes = {}
            for _ in range(n_tensors):
                r.string()
                nd = r.u32()
                if nd > 8:
                    raise ValueError("bad tensor dims")
                dims = [r.u64() for _ in range(nd)]
                tt = r.u32()
                r.u64()
                n = 1
                for d in dims:
                    n *= d
                params += n
                dtypes[FILE_TYPES.get(tt, str(tt))] = dtypes.get(FILE_TYPES.get(tt, str(tt)), 0) + 1
            header_end = fh.tell()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    arch = meta.get("general.architecture")
    ft = meta.get("general.file_type")
    pc = meta.get("general.parameter_count")
    out.update({
        "magic_ok": True,
        "gguf_version": version,
        "tensor_count": n_tensors,
        "metadata_count": n_kv,
        "header_bytes": header_end,
        "name": meta.get("general.name"),
        "architecture": arch,
        "size_label": meta.get("general.size_label"),
        "parameter_count": pc if isinstance(pc, int) else (params or None),
        "parameter_count_source": "general.parameter_count" if isinstance(pc, int) else "sum of tensor shapes",
        "quantization": FILE_TYPES.get(ft, str(ft)) if isinstance(ft, int) else None,
        "tensor_types": dtypes,
        "license": meta.get("general.license") or meta.get("general.license.name"),
        "context_length": meta.get(f"{arch}.context_length") if arch else None,
        "tokenizer": meta.get("tokenizer.ggml.model"),
    })
    return out


def sha256(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime() -> dict:
    """Find a local llama.cpp-style runtime. Never installs or downloads one."""
    env = os.environ.get("JUNIOR_LLAMA_CLI", "").strip()
    cands = []
    if env:
        cands.append(env)
    for n in RUNTIME_NAMES:
        w = shutil.which(n)
        if w:
            cands.append(w)
    for c in cands:
        if Path(c).is_file() and os.access(c, os.X_OK):
            return {"found": True, "path": c, "kind": "llama.cpp command line"}
    return {"found": False, "path": None,
            "note": "no local llama.cpp runtime (llama-cli) found; set JUNIOR_LLAMA_CLI to one built on this machine"}


def model_path(gguf: str | None = None) -> str:
    return (gguf or os.environ.get("JUNIOR_GGUF", "") or "").strip()


def status(gguf: str | None = None, with_sha: bool = True) -> dict:
    """Model slot status. state: 'no model yet' | 'model file invalid' | 'model file found, no runtime' | 'model file ready'."""
    path = model_path(gguf)
    rt = runtime()
    out = {"protocol": PROTOCOL, "slot": "in-house local model (GGUF)", "path": path or None,
           "runtime": rt, "model_pull": False, "weights_downloaded": False,
           "target": "about 4B parameters to start, in-house",
           "in_house_weights": "none shipped: JuniorLLM/JuniorOSai contain ternary kernels, no trained language-model weights"}
    if not path:
        out.update(state=NO_MODEL, note="no model yet: set JUNIOR_GGUF or the GGUF path in Settings to a model file already on this machine")
        return out
    h = read_header(path)
    out["header"] = h
    if not h.get("magic_ok"):
        out.update(state="model file invalid", note=h.get("error"))
        return out
    if with_sha:
        t0 = time.perf_counter()
        out["sha256"] = sha256(path)
        out["sha256_seconds"] = round(time.perf_counter() - t0, 3)
    out["size_bytes"] = h.get("bytes")
    out["state"] = "model file ready" if rt["found"] else "model file found, no runtime"
    return out


def load_check(gguf: str | None = None, timeout: float = 120) -> dict:
    """Ask the local runtime to load the file and produce nothing (--no-warmup off is not used).
    Runs: <runtime> -m FILE -p '' -n 0. Reports load time. Does not download."""
    st = status(gguf, with_sha=False)
    res = {"protocol": PROTOCOL, "state": st["state"], "loaded": False}
    if st["state"] != "model file ready":
        res["note"] = st.get("note") or st["state"]
        if st["state"] == "model file found, no runtime":
            res["note"] = st["runtime"].get("note")
        return res
    cmd = [st["runtime"]["path"], "-m", st["path"], "-p", "", "-n", "0", "--no-display-prompt"]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=config.env(), stdin=subprocess.DEVNULL)
        res.update(loaded=p.returncode == 0, returncode=p.returncode, seconds=round(time.perf_counter() - t0, 3),
                   stderr_tail=p.stderr.strip()[-400:])
    except Exception as e:
        res.update(error=f"{type(e).__name__}: {e}")
    return res


def bench(gguf: str | None = None, n_tokens: int = 32, timeout: float = 600) -> dict:
    """Measure generation tokens per second with the local runtime on this CPU."""
    st = status(gguf, with_sha=False)
    res = {"protocol": PROTOCOL, "state": st["state"], "tokens_per_second": None}
    if st["state"] != "model file ready":
        res["note"] = st["runtime"].get("note") if st["state"] == "model file found, no runtime" else (st.get("note") or st["state"])
        return res
    import re
    cmd = [st["runtime"]["path"], "-m", st["path"], "-p", "Hello", "-n", str(int(n_tokens)), "--no-display-prompt", "-no-cnv"]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=config.env(), stdin=subprocess.DEVNULL)
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        return res
    wall = time.perf_counter() - t0
    m = re.findall(r"eval time =\s*([0-9.]+) ms /\s*([0-9]+) runs.*?([0-9.]+) tokens per second", p.stderr)
    res.update(returncode=p.returncode, wall_seconds=round(wall, 3), threads_available=os.cpu_count())
    if m:
        ms, runs, tps = m[-1]
        res.update(tokens_per_second=float(tps), eval_runs=int(runs), source="llama.cpp timing line")
    elif p.returncode == 0 and wall > 0:
        res.update(tokens_per_second=round(n_tokens / wall, 2), source="wall clock including load (approximate)")
    else:
        res["error"] = p.stderr.strip()[-400:]
    return res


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
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "ports.osai.slot local model slot in-house inference goldend protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.slot gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.slot",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": _flags,
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__" and "--selftest" in __import__("sys").argv:
    import json as _json
    print(_json.dumps({"ok": True, **gaia_receipt()}, indent=2, default=str))
