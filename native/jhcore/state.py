"""Persistent local app state under the XDG data dir and uniform error surfacing.

Protocol: goldend-osai-omega/1
Stores last visited screen and a bounded run history in atomic JSON under paths.data_dir().
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable

from . import paths

PROTOCOL = "goldend-osai-omega/1"
MAX_HISTORY = 100


def state_file() -> Path:
    return paths.data_dir() / "app_state.json"


def _default() -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "last_screen": "home",
        "run_history": [],
    }


def load() -> tuple[dict[str, Any], list[str]]:
    """Load persisted state, returning (state, problems). Never crashes on corrupt JSON."""
    p = state_file()
    problems: list[str] = []
    if not p.is_file():
        return _default(), problems
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("state file root is not a JSON object")
    except Exception as e:
        problems.append(f"Corrupt state file reset to defaults: {type(e).__name__}: {e}")
        return _default(), problems
    st = _default()
    if isinstance(raw.get("last_screen"), str) and raw["last_screen"].strip():
        st["last_screen"] = raw["last_screen"].strip()
    if isinstance(raw.get("run_history"), list):
        st["run_history"] = [x for x in raw["run_history"] if isinstance(x, dict)][-MAX_HISTORY:]
    return st, problems


def save(state: dict[str, Any]) -> dict[str, Any]:
    """Atomically save state JSON under paths.data_dir()."""
    p = state_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = _default()
    if isinstance(state.get("last_screen"), str) and state["last_screen"].strip():
        clean["last_screen"] = state["last_screen"].strip()
    if isinstance(state.get("run_history"), list):
        clean["run_history"] = [x for x in state["run_history"] if isinstance(x, dict)][-MAX_HISTORY:]
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return clean


def set_last_screen(screen_id: str) -> dict[str, Any]:
    st, _ = load()
    if isinstance(screen_id, str) and screen_id.strip():
        st["last_screen"] = screen_id.strip()
        return save(st)
    return st


def record_run(kind: str, ok: bool, summary: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
    st, _ = load()
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": str(kind),
        "ok": bool(ok),
        "summary": str(summary)[:240],
        "detail": detail if isinstance(detail, dict) else {},
    }
    st["run_history"].append(entry)
    st["run_history"] = st["run_history"][-MAX_HISTORY:]
    return save(st)


def recent_runs(limit: int = 20, kind: str | None = None) -> list[dict[str, Any]]:
    st, _ = load()
    items = st.get("run_history", [])
    if kind:
        items = [x for x in items if x.get("kind") == kind]
    return list(reversed(items[-limit:]))


def safe_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run fn and return {'ok': True, 'value': ...} or {'ok': False, 'error': ...}.

    Never invents results or hides exceptions.
    """
    try:
        return {"ok": True, "value": fn(*args, **kwargs)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
