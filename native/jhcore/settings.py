"""Settings stored as JSON in ~/.config/juniorhome/settings.json (atomic writes)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from . import paths

DEFAULTS = {
    "ollama_url": "http://127.0.0.1:11434",
    "gguf_path": "",
    "ff2d_port": 18765,
    "ff3d_port": 18768,
    "restart_limit": 3,
    "restart_window_s": 120,
    "health_interval_s": 3,
    "log_max_bytes": 1_000_000,
    "log_backups": 5,
    "theme": "dark",
    "last_screen": "home",
}


def settings_file() -> Path:
    return paths.config_dir() / "settings.json"


def validate(s: dict) -> tuple[dict, list[str]]:
    out = dict(DEFAULTS)
    out.update({k: v for k, v in s.items() if k in DEFAULTS})
    problems = []
    u = urlparse(str(out["ollama_url"]))
    if u.scheme not in ("http", "https") or not u.hostname:
        problems.append(f"Ollama URL {out['ollama_url']!r} is not an http(s) URL; using default")
        out["ollama_url"] = DEFAULTS["ollama_url"]
    for k in ("ff2d_port", "ff3d_port"):
        try:
            p = int(out[k])
            if not 1024 <= p <= 65535:
                raise ValueError
            out[k] = p
        except (TypeError, ValueError):
            problems.append(f"{k} must be a port between 1024 and 65535; using default")
            out[k] = DEFAULTS[k]
    for k, lo, hi in (("restart_limit", 0, 20), ("restart_window_s", 10, 3600), ("health_interval_s", 1, 60),
                      ("log_max_bytes", 10_000, 100_000_000), ("log_backups", 1, 20)):
        try:
            v = int(out[k])
            if not lo <= v <= hi:
                raise ValueError
            out[k] = v
        except (TypeError, ValueError):
            problems.append(f"{k} out of range; using default")
            out[k] = DEFAULTS[k]
    if out["theme"] not in ("dark", "light"):
        out["theme"] = "dark"
    out["gguf_path"] = str(out.get("gguf_path") or "")
    return out, problems


def load() -> tuple[dict, list[str]]:
    f = settings_file()
    raw = {}
    problems: list[str] = []
    if f.exists():
        try:
            raw = json.loads(f.read_text())
            if not isinstance(raw, dict):
                raise ValueError("settings file is not an object")
        except Exception as e:
            problems.append(f"settings file unreadable ({e}); defaults used")
            raw = {}
    s, p = validate(raw)
    return s, problems + p


def save(s: dict) -> dict:
    s, _ = validate(s)
    paths.config_dir().mkdir(parents=True, exist_ok=True)
    f = settings_file()
    fd, tmp = tempfile.mkstemp(dir=str(f.parent), prefix=".settings-", suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(s, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, f)
    return s
