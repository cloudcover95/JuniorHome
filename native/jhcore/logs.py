"""Rotating logs in ~/.local/state/juniorhome/logs."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from . import paths

_configured = False


def setup(max_bytes: int = 1_000_000, backups: int = 5) -> logging.Logger:
    global _configured
    logger = logging.getLogger("juniorhome")
    if _configured:
        return logger
    paths.log_dir().mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(paths.log_dir() / "juniorhome.log", maxBytes=max_bytes, backupCount=backups, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    _configured = True
    return logger


def service_log_path(name: str):
    paths.log_dir().mkdir(parents=True, exist_ok=True)
    return paths.log_dir() / f"service-{name}.log"


def rotate_file(path, max_bytes: int, backups: int) -> bool:
    """Rotate a plain log file before a service starts writing to it."""
    if not path.exists() or path.stat().st_size < max_bytes:
        return False
    for i in range(backups - 1, 0, -1):
        src = path.with_name(f"{path.name}.{i}")
        if src.exists():
            src.replace(path.with_name(f"{path.name}.{i + 1}"))
    path.replace(path.with_name(f"{path.name}.1"))
    return True


def list_logs() -> list[dict]:
    d = paths.log_dir()
    if not d.exists():
        return []
    out = []
    for p in sorted(d.iterdir()):
        if p.is_file():
            st = p.stat()
            out.append({"name": p.name, "path": str(p), "bytes": st.st_size, "mtime": st.st_mtime})
    return out


def tail(path, lines: int = 300) -> str:
    try:
        with open(path, "rb") as f:
            data = f.read()[-400_000:].decode("utf-8", "replace")
    except OSError as e:
        return f"(cannot read: {e})"
    return "\n".join(data.splitlines()[-lines:])
