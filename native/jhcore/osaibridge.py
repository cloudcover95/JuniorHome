"""Access to the local module core (ports/osai, formerly core/) without crashing when a
function is missing. Missing functions make a screen say "not available yet"."""
from __future__ import annotations

import importlib
import sys

from . import paths

_configured = False


def _setup_path() -> None:
    root = str(paths.juniorhome_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def module(name: str):
    global _configured
    _setup_path()
    mod = None
    for pkg in ("ports.osai",):
        try:
            mod = importlib.import_module(f"{pkg}.{name}")
            break
        except Exception:
            mod = None
    if mod is None:
        return None
    if not _configured:
        try:
            cfg = None
            for pkg in ("ports.osai",):
                try:
                    cfg = importlib.import_module(f"{pkg}.config")
                    break
                except Exception:
                    pass
            if cfg is not None:
                paths.data_dir().mkdir(parents=True, exist_ok=True)
                home = paths.data_dir() / "home"
                home.mkdir(parents=True, exist_ok=True)
                cfg.configure(repos=paths.repos_root(), data=paths.data_dir(), home=home)
        except Exception:
            pass
        _configured = True
    return mod


def call(modname: str, func: str, *args, **kwargs):
    """Return (ok, result). ok is False with a message when the function is not available."""
    mod = module(modname)
    if mod is None:
        return False, f"not available yet (ports.osai.{modname} not found)"
    fn = getattr(mod, func, None)
    if fn is None:
        return False, f"not available yet (ports.osai.{modname}.{func} not found)"
    try:
        return True, fn(*args, **kwargs)
    except Exception as e:
        return False, f"error in ports.osai.{modname}.{func}: {type(e).__name__}: {e}"


def location() -> str:
    _setup_path()
    for pkg in ("ports.osai",):
        try:
            importlib.import_module(pkg)
            return pkg
        except Exception:
            pass
    return "not found"
