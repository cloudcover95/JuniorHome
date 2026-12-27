# kernel/c11/l1_cache.py
# Protocol: goldend-osai-omega/1
"""Content-addressed out-of-tree L1 C11 cache.

compile_l1_cached(src, hdr=None) builds a shared library under
~/.cache/juniorhome/l1/<stem>-<sha256[:16]>{.so,.dylib} and never writes a
shared object into the repository tree.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


def _cache_dir() -> Path:
    root = Path(os.environ.get("JUNIORHOME_L1_CACHE", Path.home() / ".cache" / "juniorhome" / "l1"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _digest(src: Path, hdr: Optional[Path]) -> str:
    h = hashlib.sha256()
    h.update(src.read_bytes())
    if hdr is not None and hdr.is_file():
        h.update(b"\0")
        h.update(hdr.read_bytes())
    return h.hexdigest()[:16]


def compile_l1_cached(src: PathLike, hdr: Optional[PathLike] = None) -> Path:
    """Compile C11 source outside the repo and return the cached library path."""
    src_path = Path(src).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"l1_source_missing:{src_path}")
    hdr_path = Path(hdr).resolve() if hdr is not None else src_path.with_suffix(".h")
    if hdr is not None and not hdr_path.is_file():
        raise FileNotFoundError(f"l1_header_missing:{hdr_path}")
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    dest = _cache_dir() / f"{src_path.stem}-{_digest(src_path, hdr_path if hdr_path.is_file() else None)}{suffix}"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("c11_unavailable")
    fd, tmp_name = tempfile.mkstemp(prefix=dest.stem + ".", suffix=suffix, dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    cmd = [
        cc,
        "-O2",
        "-ffp-contract=off",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-ffile-prefix-map={src_path.parent}=.",
        "-shared",
        "-fPIC",
        "-o",
        str(tmp_path),
        str(src_path),
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if cp.returncode != 0:
            raise RuntimeError(cp.stderr.strip() or "c11_compile_failed")
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest
