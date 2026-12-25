"""Standard folders and bundled-resource lookup for the native JuniorHome app.

User data follows the XDG Base Directory spec:
  config  ~/.config/juniorhome        settings.json
  data    ~/.local/share/juniorhome   climbs.sqlite3, saved prompts, generated meshes
  state   ~/.local/state/juniorhome   logs, lock, runtime files
JH_NATIVE_PROFILE=<name> moves all three under a suffixed folder (used for tests so the
real user data is never touched).
"""
from __future__ import annotations

import os
from pathlib import Path

APP = "juniorhome"


def _profile() -> str:
    p = os.environ.get("JH_NATIVE_PROFILE", "").strip()
    return f"-{p}" if p else ""


def _xdg(var: str, default: str) -> Path:
    v = os.environ.get(var, "").strip()
    base = Path(v) if v and Path(v).is_absolute() else Path.home() / default
    return base / (APP + _profile())


def config_dir() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def state_dir() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state")


def log_dir() -> Path:
    return state_dir() / "logs"


def runtime_dir() -> Path:
    v = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if v and Path(v).is_dir():
        d = Path(v) / (APP + _profile())
    else:
        d = state_dir() / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_dirs() -> None:
    for d in (config_dir(), data_dir(), state_dir(), log_dir()):
        d.mkdir(parents=True, exist_ok=True)


# ---------------- bundled resources ----------------
# Layouts:
#   installed: /opt/juniorhome/app/{jhcore,jhapp}  and /opt/juniorhome/resources/{juniorhome,frameforge,frameforge2d,repos}
#   source:    <JuniorHome-full>/native/{jhcore,jhapp}  resources from <JuniorHome-full> and <run root>/repos

NATIVE_DIR = Path(__file__).resolve().parent.parent


def resources_root() -> Path | None:
    env = os.environ.get("JH_RESOURCES", "").strip()
    if env:
        return Path(env)
    cand = NATIVE_DIR.parent / "resources"
    if (cand / "juniorhome").is_dir():
        return cand
    return None


def juniorhome_root() -> Path:
    r = resources_root()
    if r:
        return r / "juniorhome"
    return NATIVE_DIR.parent  # source checkout: JuniorHome-full


def repos_root() -> Path:
    r = resources_root()
    if r:
        return r / "repos"
    env = os.environ.get("JH_REPOS", "").strip()
    if env:
        return Path(env)
    return NATIVE_DIR.parent.parent / "repos"


def frameforge_root() -> Path:
    r = resources_root()
    if r:
        return r / "frameforge"
    return repos_root() / "FrameForge"


def frameforge2d_root() -> Path:
    r = resources_root()
    if r:
        return r / "frameforge2d"
    return repos_root() / "FrameForge2D"


def install_mode() -> str:
    return "installed" if resources_root() else "source"
