"""Load plain-Python repo modules in-process, directly from their files.

Loading by file path avoids package-name clashes (JuniorOmega, JuniorLLM and JuniorStock
each ship a package that could shadow another) and keeps everything offline.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_cache: dict[str, object] = {}


def load(path: Path, name: str | None = None, extra_syspath: list[Path] | None = None):
    path = Path(path)
    key = str(path)
    if key in _cache:
        return _cache[key]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    modname = name or ("jhrepo_" + "_".join(path.with_suffix("").parts[-3:]).replace("-", "_"))
    added = []
    for p in extra_syspath or []:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
            added.append(str(p))
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[modname] = mod
        spec.loader.exec_module(mod)
    finally:
        for p in added:
            try:
                sys.path.remove(p)
            except ValueError:
                pass
    _cache[key] = mod
    return mod
