"""Read-only JuniorHome package status (v00 packaging readiness).

Stdlib-only. Reads the root ``pyproject.toml`` with ``tomllib`` and reports the
package metadata plus the standing ``[tool.juniorhome]`` invariants.

``main()`` prints canonical JSON (``sort_keys=True``) to stdout and returns 0.
It never writes files, never binds a socket, never starts a daemon, and never
calls the network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:  # Python >= 3.11
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - fallback for older interpreters
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"

SAFETY_FLAG_NAMES = (
    "live_trades",
    "live_orders",
    "daemon_started",
    "model_pull",
    "hid_control",
    "auto_repair",
)

EXPECTED_INCLUDES = ("kernel*", "ports*", "brain*", "ui*")

# kernel/ui/package_status.py -> kernel/ui -> kernel -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _pyproject_path(root: Optional[Path] = None) -> Path:
    return (Path(root) if root is not None else _REPO_ROOT) / "pyproject.toml"


def load_pyproject(root: Optional[Path] = None) -> Dict[str, Any]:
    """Parse root pyproject.toml. Returns {} when missing or unreadable."""
    path = _pyproject_path(root)
    if tomllib is None or not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except Exception:  # malformed TOML: report, never raise from a status surface
        return {}
    return data if isinstance(data, dict) else {}


def _packages_included(tool_setuptools: Dict[str, Any]) -> List[str]:
    find = tool_setuptools.get("packages", {}).get("find", {}) if isinstance(tool_setuptools, dict) else {}
    include = find.get("include", []) if isinstance(find, dict) else []
    return [str(x) for x in include] if isinstance(include, list) else []


def build_package_status(root: Optional[Path] = None) -> Dict[str, Any]:
    """Structured read-only package + protocol status."""
    data = load_pyproject(root)
    project = data.get("project", {}) if isinstance(data.get("project"), dict) else {}
    tool = data.get("tool", {}) if isinstance(data.get("tool"), dict) else {}
    jh = tool.get("juniorhome", {}) if isinstance(tool.get("juniorhome"), dict) else {}
    flags_raw = jh.get("safety_flags", {}) if isinstance(jh.get("safety_flags"), dict) else {}
    safety_flags = {name: flags_raw.get(name) for name in SAFETY_FLAG_NAMES}
    setuptools_cfg = tool.get("setuptools", {}) if isinstance(tool.get("setuptools"), dict) else {}
    packages_included = _packages_included(setuptools_cfg)
    scripts = project.get("scripts", {}) if isinstance(project.get("scripts"), dict) else {}
    deps = project.get("dependencies", None)
    deps_list = list(deps) if isinstance(deps, list) else None
    extras = project.get("optional-dependencies")

    tool_juniorhome: Dict[str, Any] = {k: v for k, v in jh.items() if k != "safety_flags"}
    tool_juniorhome["safety_flags"] = safety_flags

    invariants_ok = (
        jh.get("protocol") == PROTOCOL
        and jh.get("rate") == RATE
        and jh.get("model_pull") is False
        and jh.get("bind") == BIND
        and jh.get("junior_svd") == 0
        and jh.get("watts_measured") is False
        and jh.get("m4_claimed") is False
        and all(v is False for v in safety_flags.values())
    )
    includes_ok = all(p in packages_included for p in EXPECTED_INCLUDES)
    ready = bool(data) and deps_list == [] and invariants_ok and includes_ok

    return {
        "status": "ready" if ready else "incomplete",
        "surface": "package_status",
        "read_only": True,
        "metadata_readable": bool(data),
        "name": project.get("name"),
        "version": project.get("version"),
        "requires_python": project.get("requires-python"),
        "dependencies": deps_list if deps_list is not None else [],
        "zero_base_deps": deps_list == [],
        "optional_extras": sorted(extras.keys()) if isinstance(extras, dict) else [],
        "packages_included": packages_included,
        "packages_expected_present": includes_ok,
        "entry_points": {str(k): str(v) for k, v in scripts.items()},
        "tool_juniorhome": tool_juniorhome,
        "invariants_ok": invariants_ok,
        "protocol": jh.get("protocol"),
        "rate": jh.get("rate"),
        "model_pull": jh.get("model_pull"),
        "bind": BIND,
        "junior_svd": jh.get("junior_svd"),
        "watts_measured": False,
        "m4_claimed": False,
        "safety_flags": safety_flags,
        "daemon_started": False,
        "network_calls": 0,
        "writes_performed": 0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print canonical package status JSON. Read-only; no daemon, no network."""
    print(json.dumps(build_package_status(), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
