"""Scene content catalogue (source: FrameForge / FrameForge2D data files).

Protocol: goldend-osai-omega/1. Plain Python, no UI.

Original: FrameForge content catalogue: shipped fighters, movesets, stages, palettes, skins,
plus user modules installed under ~/.local/share/juniorhome/modules.

Everything is data (JSON). User modules never contain or run code.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from jhcore import paths, repomod

SHIPPED_FIGHTERS = ("vesper", "quill", "relay", "forge")


def ff_python_dir() -> Path:
    return paths.frameforge_root() / "python" / "frameforge"


def ff_module(name: str):
    """Import a FrameForge python/frameforge module as part of its package (relative imports work)."""
    import sys
    pkg_parent = paths.frameforge_root() / "python"
    if str(pkg_parent) not in sys.path:
        sys.path.insert(0, str(pkg_parent))
    import importlib
    return importlib.import_module(f"frameforge.{name}")


def ff2d_engine(name: str):
    return repomod.load(paths.frameforge2d_root() / "engine" / f"{name}.py", name=f"jhff2d_{name}")


def _read(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def kernel_json_path() -> Path:
    """kernel.json (data only) copied from the FrameForge2D sources into ports/scene/."""
    r = paths.resources_root()
    if r and (r / "scene" / "kernel.json").is_file():
        return r / "scene" / "kernel.json"
    return Path(__file__).resolve().parent / "kernel.json"


def modules_dir() -> Path:
    return paths.data_dir() / "modules"


class Content:
    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        root = paths.frameforge_root() / "data"
        self.ff_data = root
        self.fighters: dict[str, dict] = {}
        self.movesets: dict[str, dict] = {}
        self.stages: dict[str, dict] = {}
        self.errors: list[str] = []
        for p in sorted((root / "fighters").glob("*.json")):
            try:
                d = _read(p)
                d["_source"] = "shipped"
                self.fighters[d["id"]] = d
            except Exception as e:
                self.errors.append(f"{p.name}: {e}")
        for p in sorted((root / "movesets").glob("*.json")):
            try:
                d = _read(p)
                self.movesets[d["fighter_id"]] = d
            except Exception as e:
                self.errors.append(f"{p.name}: {e}")
        for p in sorted((root / "stages").glob("*.json")):
            if p.name.startswith("_"):
                continue
            try:
                d = _read(p)
                d["_source"] = "shipped"
                self.stages[d["id"]] = d
            except Exception as e:
                self.errors.append(f"{p.name}: {e}")
        self.palettes = self._safe(root / "look" / "palettes.json", {}).get("fighters", {})
        self.skins = self._safe(root / "skins" / "catalog.json", {}).get("skins", {})
        self.kernel = self._safe(kernel_json_path(), {})
        self.presets: dict[str, dict] = {}
        self.palettes = copy.deepcopy(self.palettes)
        self.skins = copy.deepcopy(self.skins)
        self.user_modules: list[dict] = []
        self._load_user_modules()

    @staticmethod
    def _safe(p: Path, default):
        try:
            return _read(p)
        except Exception:
            return default

    def _load_user_modules(self) -> None:
        md = modules_dir()
        if not md.is_dir():
            return
        for d in sorted(md.iterdir()):
            mf = d / "manifest.json"
            if not d.is_dir() or not mf.is_file():
                continue
            try:
                man = _read(mf)
            except Exception as e:
                self.errors.append(f"module {d.name}: manifest unreadable ({e})")
                continue
            entry = {"id": d.name, "manifest": man, "enabled": not (d / "disabled").exists(), "dir": str(d)}
            self.user_modules.append(entry)
            if not entry["enabled"]:
                continue
            for kind, target, key in (("fighter", self.fighters, "id"), ("stage", self.stages, "id"),
                                      ("moveset", self.movesets, "fighter_id")):
                f = d / f"{kind}.json"
                if f.is_file():
                    try:
                        obj = _read(f)
                        obj = dict(obj)
                        if kind != "moveset":
                            obj["_source"] = f"module:{d.name}"
                        target[obj[key]] = obj
                    except Exception as e:
                        self.errors.append(f"module {d.name}/{kind}.json: {e}")
            f = d / "palette.json"
            if f.is_file():
                try:
                    obj = _read(f)
                    self.palettes[obj["fighter_id"]] = {k: v for k, v in obj.items() if k != "fighter_id"}
                except Exception as e:
                    self.errors.append(f"module {d.name}/palette.json: {e}")
            f = d / "skin.json"
            if f.is_file():
                try:
                    obj = _read(f)
                    self.skins[obj["fighter_id"]] = {k: v for k, v in obj.items() if k != "fighter_id"}
                except Exception as e:
                    self.errors.append(f"module {d.name}/skin.json: {e}")
            f = d / "preset.json"
            if f.is_file():
                try:
                    self.presets[d.name] = _read(f)
                except Exception as e:
                    self.errors.append(f"module {d.name}/preset.json: {e}")

    # ---------- lookups ----------
    def fighter_ids(self) -> list[str]:
        return [f for f in self.fighters if f in self.movesets]

    def fighter_name(self, fid: str) -> str:
        return self.fighters.get(fid, {}).get("display_name", fid)

    def stage_name(self, sid: str) -> str:
        return self.stages.get(sid, {}).get("display_name", sid)

    def palette(self, fid: str) -> dict:
        pal = self.palettes.get(fid) or {}
        return pal.get("palette", pal) if isinstance(pal, dict) else {}

    def color(self, fid: str) -> str:
        k = (self.kernel.get("fighters") or {}).get(fid) or {}
        if k.get("color"):
            return k["color"]
        pal = self.palette(fid)
        return pal.get("accent") or pal.get("primary") or "#c4b48a"

    def stage_colors(self, sid: str) -> dict:
        from .data import stage_alias
        ks = self.kernel.get("stages") or {}
        st = self.stages.get(sid, {})
        for key in (sid, stage_alias(sid), st.get("season", "")):
            if key in ks:
                return ks[key]
        return {"bg": "#1c2a3a", "far": "#3a5a78", "plat": "#8ea4b8"}

    def attrs(self, fid: str) -> dict:
        return dict(self.fighters[fid].get("attributes") or {})

    def moves(self, fid: str) -> dict[str, dict]:
        return {m["id"]: m for m in self.movesets[fid]["moves"]}


_ALIASES = {"alpine": "alpine_glass", "hearth": "neon_hearth", "emberfall": "sunarch"}


def stage_alias(sid: str) -> str:
    return _ALIASES.get(sid, sid)
