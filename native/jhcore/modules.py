"""Scene modules: declarative content folders a user can build, preview, approve and install.

Protocol: goldend-osai-omega/1
A module is a folder ~/.local/share/juniorhome/modules/<id>/ holding manifest.json plus data
files (fighter.json, moveset.json, stage.json, palette.json, skin.json, preset.json).
Never executable code.

Validation uses the FrameForge validators (python/frameforge/schema.py) plus size, path, id and
value limits, and the local core's guardrails (ports.osai.guardrails.check_structured_output)
when present.

Flow: request -> local model returns JSON (untrusted) -> strict parse -> validate -> preview
-> user clicks Install -> install. Nothing is installed without that click.
"""
from __future__ import annotations

import copy
import json
import re
import shutil
import time
from pathlib import Path

from . import gate, inference, osaibridge
from ports.scene import data as scenedata

MAX_OUTPUT_BYTES = 64_000
MAX_MODULE_BYTES = 64_000
MAX_DEPTH = 8
MAX_STRING = 400
ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
KINDS = ("fighter", "moveset", "stage", "palette", "skin", "preset")
RESERVED = set(scenedata.SHIPPED_FIGHTERS) | {"cub", "alpine", "bloomreach", "emberfall", "hearth", "main"}

ATTR_LIMITS = {
    "weight": (50, 140), "gravity": (0.05, 0.40), "terminal_velocity": (0.5, 6), "fast_fall_speed": (0.5, 8),
    "air_friction": (0, 1), "traction": (0, 1), "walk_speed": (0.2, 4), "dash_speed": (0.3, 5),
    "air_speed": (0.1, 3), "jump_v": (0.5, 8), "short_hop_v": (0.3, 6), "double_jump_v": (0.5, 8),
    "jumps": (1, 4), "shield_size": (0.3, 2), "model_scale": (0.3, 3),
}
MOVE_LIMITS = {"dmg": (0, 50), "kbg": (0, 200), "bkb": (0, 150), "ang": (0, 361)}
BLAST_LIMITS = {"left": (-600, -80), "right": (80, 600), "top": (80, 600), "bottom": (-600, -40)}
FORBIDDEN_TEXT = re.compile(r"(<\s*script|javascript:|__import__|\bimport\s+\w|\bexec\s*\(|\beval\s*\(|subprocess|"
                            r"os\.system|\.\./|/etc/|https?://|file://|\$\(|`)", re.I)


class Draft:
    """A validated, not-yet-installed module."""

    def __init__(self, module_id: str, name: str, files: dict, origin: str, request: str = ""):
        self.module_id = module_id
        self.name = name
        self.files = files
        self.origin = origin
        self.request = request
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def summary(self) -> list[str]:
        out = []
        f = self.files
        if isinstance(f.get("fighter"), dict):
            a = f["fighter"].get("attributes", {}) or {}
            out.append(f"Adds fighter '{f['fighter'].get('display_name')}' (id {f['fighter'].get('id')}), "
                       f"weight {a.get('weight')}, dash speed {a.get('dash_speed')}, jumps {a.get('jumps')}")
        if isinstance(f.get("moveset"), dict):
            mv = f["moveset"].get("moves", []) or []
            out.append(f"Adds a moveset for {f['moveset'].get('fighter_id')} with {len(mv)} moves: "
                       + ", ".join(str(m.get("id", "?")) for m in mv if isinstance(m, dict)))
        if isinstance(f.get("stage"), dict):
            s = f["stage"]
            out.append(f"Adds stage '{s.get('display_name', s.get('id'))}' (id {s.get('id')}) with "
                       f"{len(s.get('platforms', []) or [])} platforms; no walk-offs, walls or hazards")
        if isinstance(f.get("palette"), dict):
            out.append(f"Adds a colour palette for {f['palette'].get('fighter_id')}")
        if isinstance(f.get("skin"), dict):
            out.append(f"Adds a skin colour for {f['skin'].get('fighter_id')} ({f['skin'].get('color')})")
        if isinstance(f.get("preset"), dict):
            p = f["preset"]
            out.append(f"Adds match preset '{p.get('name', self.name)}': {p.get('p1')} vs CPU {p.get('cpu')} "
                       f"on {p.get('stage')}, {p.get('stocks', 3)} stocks")
        return out

    def to_dict(self) -> dict:
        return {"module_id": self.module_id, "name": self.name, "origin": self.origin, "files": self.files,
                "errors": self.errors, "warnings": self.warnings, "summary": self.summary(),
                "ok": not self.errors}


def modules_dir() -> Path:
    return scenedata.modules_dir()


def _depth(o, d=0) -> int:
    if d > MAX_DEPTH:
        return d
    if isinstance(o, dict):
        return max([_depth(v, d + 1) for v in o.values()] or [d])
    if isinstance(o, list):
        return max([_depth(v, d + 1) for v in o] or [d])
    return d


def _bad_const(c):
    raise ValueError(f"bad constant {c}")


def strict_parse(text) -> tuple:
    if not isinstance(text, str):
        return None, "model output is not text"
    if len(text.encode("utf-8", "replace")) > MAX_OUTPUT_BYTES:
        return None, f"model output too large (limit {MAX_OUTPUT_BYTES} bytes)"
    s = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    if m:
        s = m.group(1).strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None, "model output is not a single JSON object"
    try:
        obj = json.loads(s, parse_constant=_bad_const)
    except Exception as e:
        return None, f"model output is not valid JSON: {e}"
    if not isinstance(obj, dict):
        return None, "model output is not a JSON object"
    if _depth(obj) > MAX_DEPTH:
        return None, "model output is nested too deeply"
    return obj, None


def _walk_strings(o, path="$"):
    if isinstance(o, dict):
        for k, v in o.items():
            yield path, str(k)
            yield from _walk_strings(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _walk_strings(v, f"{path}[{i}]")
    elif isinstance(o, str):
        yield path, o


def _num(v):
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _check_id(errors, label, v):
    if not isinstance(v, str) or not ID_RE.match(v):
        errors.append(f"{label}: id {str(v)[:40]!r} must be 2-32 lowercase letters, digits, _ or -")
        return False
    if v in RESERVED:
        errors.append(f"{label}: id {v!r} is a shipped id and cannot be replaced")
        return False
    return True


def validate_module(obj: dict, content=None) -> Draft:
    content = content or scenedata.Content()
    errors: list[str] = []
    warnings: list[str] = []
    allowed_top = {"id", "name", "description", *KINDS}
    for k in obj:
        if k not in allowed_top:
            errors.append(f"unknown field {str(k)[:40]!r} (allowed: {', '.join(sorted(allowed_top))})")
    mid = obj.get("id")
    _check_id(errors, "module", mid)
    if isinstance(mid, str) and ID_RE.match(mid) and (modules_dir() / mid).exists():
        errors.append(f"a module named {mid!r} is already installed")
    name = obj.get("name") or mid or ""
    if not isinstance(name, str) or len(name) > 80:
        errors.append("name must be text up to 80 characters")
        name = str(mid)
    files = {k: obj[k] for k in KINDS if k in obj}
    if not files:
        errors.append("module has no content (needs at least one of fighter, moveset, stage, palette, skin, preset)")
    if len(json.dumps(obj, default=str)) > MAX_MODULE_BYTES:
        errors.append(f"module too large (limit {MAX_MODULE_BYTES} bytes)")
    for p, s in _walk_strings(obj):
        if len(s) > MAX_STRING:
            errors.append(f"{p}: text longer than {MAX_STRING} characters")
        if FORBIDDEN_TEXT.search(s):
            errors.append(f"{p}: contains code, a path or a URL, which module data may not contain")

    try:
        schema = scenedata.ff_module("schema")
    except Exception as e:
        errors.append(f"FrameForge schema validator unavailable: {type(e).__name__}: {e}")
        d = Draft(str(obj.get("id", "")), str(obj.get("name", "")), {}, "")
        d.errors = errors
        d.warnings = warnings
        return d
    known_fighters = set(content.fighters)
    new_fighter = None

    f = files.get("fighter")
    if f is not None:
        if not isinstance(f, dict):
            errors.append("fighter must be an object")
        else:
            errors += [f"fighter: {e}" for e in schema.fighter(f)]
            if _check_id(errors, "fighter", f.get("id")):
                if f["id"] in known_fighters:
                    errors.append(f"fighter: id {f['id']!r} already exists")
                new_fighter = f["id"]
            attrs = f.get("attributes") or {}
            if not isinstance(attrs, dict):
                errors.append("fighter: attributes must be an object")
                attrs = {}
            for k, v in attrs.items():
                if k not in ATTR_LIMITS:
                    warnings.append(f"fighter: unknown attribute {str(k)[:30]!r} ignored by the scene engine")
                    continue
                n = _num(v)
                lo, hi = ATTR_LIMITS[k]
                if n is None or not lo <= n <= hi:
                    errors.append(f"fighter: {k}={str(v)[:20]!r} must be a number from {lo} to {hi}")

    ms = files.get("moveset")
    if ms is not None:
        if not isinstance(ms, dict):
            errors.append("moveset must be an object")
        else:
            errors += [f"moveset: {e}" for e in schema.moveset(ms)]
            fid = ms.get("fighter_id")
            if fid not in known_fighters and fid != new_fighter:
                errors.append(f"moveset: fighter_id {str(fid)[:40]!r} is not a shipped fighter or the fighter in this module")
            moves = ms.get("moves") if isinstance(ms.get("moves"), list) else []
            if len(moves) > 24:
                errors.append("moveset: more than 24 moves")
            for mv in moves:
                if not isinstance(mv, dict):
                    errors.append("moveset: move must be an object")
                    continue
                for k, (lo, hi) in MOVE_LIMITS.items():
                    if k in mv:
                        n = _num(mv[k])
                        if n is None or not lo <= n <= hi:
                            errors.append(f"moveset/{mv.get('id')}: {k}={str(mv[k])[:20]!r} must be a number from {lo} to {hi}")
    if new_fighter and ms is None:
        errors.append("a new fighter needs a moveset in the same module")
    if new_fighter and isinstance(ms, dict) and ms.get("fighter_id") != new_fighter:
        errors.append("moveset fighter_id must match the new fighter's id")

    s = files.get("stage")
    if s is not None:
        if not isinstance(s, dict):
            errors.append("stage must be an object")
        else:
            errors += [f"stage: {e}" for e in schema.stage(s)]
            if _check_id(errors, "stage", s.get("id")) and s["id"] in content.stages:
                errors.append(f"stage: id {s['id']!r} already exists")
            bz = s.get("blastzones") or {}
            if isinstance(bz, dict):
                for k, (lo, hi) in BLAST_LIMITS.items():
                    if k in bz:
                        n = _num(bz[k])
                        if n is None or not lo <= n <= hi:
                            errors.append(f"stage: blastzones.{k}={str(bz[k])[:20]!r} must be from {lo} to {hi}")
            plats = s.get("platforms") if isinstance(s.get("platforms"), list) else []
            if len(plats) > 8:
                errors.append("stage: more than 8 platforms")
            mains = [p for p in plats if isinstance(p, dict) and p.get("solid")]
            if plats and len(mains) != 1:
                errors.append("stage: needs exactly one solid main platform")
            for p in plats:
                if not isinstance(p, dict):
                    errors.append("stage: platform must be an object")
                    continue
                for k, (lo, hi) in (("x", (-300, 300)), ("y", (-50, 150)), ("w", (5, 400)), ("h", (1, 30))):
                    n = _num(p.get(k))
                    if n is None or not lo <= n <= hi:
                        errors.append(f"stage: platform {str(p.get('id'))[:20]!r} {k}={str(p.get(k))[:20]!r} must be from {lo} to {hi}")

    for kind in ("palette", "skin"):
        o = files.get(kind)
        if o is None:
            continue
        if not isinstance(o, dict):
            errors.append(f"{kind} must be an object")
            continue
        fid = o.get("fighter_id")
        if fid not in known_fighters and fid != new_fighter:
            errors.append(f"{kind}: fighter_id {str(fid)[:40]!r} is not a known fighter")
        if kind == "palette":
            pal = o.get("palette", {})
            colors = dict(pal) if isinstance(pal, dict) else {}
            if not colors:
                errors.append("palette: no colours given")
        else:
            colors = {"color": o.get("color")}
            if o.get("base") and o.get("base") not in known_fighters:
                errors.append(f"skin: base {str(o.get('base'))[:40]!r} is not a shipped fighter")
        for k, v in colors.items():
            if not isinstance(v, str) or not HEX_RE.match(v):
                errors.append(f"{kind}: {str(k)[:20]}={str(v)[:20]!r} must be a colour like #3f7a74")

    p = files.get("preset")
    if p is not None:
        if not isinstance(p, dict):
            errors.append("preset must be an object")
        else:
            fighters_ok = known_fighters | ({new_fighter} if new_fighter else set())
            stages_ok = set(content.stages) | ({s.get("id")} if isinstance(s, dict) else set())
            if p.get("p1") not in fighters_ok:
                errors.append(f"preset: p1 {str(p.get('p1'))[:40]!r} is not a known fighter")
            if p.get("cpu") not in fighters_ok:
                errors.append(f"preset: cpu {str(p.get('cpu'))[:40]!r} is not a known fighter")
            if p.get("stage") not in stages_ok:
                errors.append(f"preset: stage {str(p.get('stage'))[:40]!r} is not a known stage")
            n = _num(p.get("stocks", 3))
            if n is None or n != int(n) or not 1 <= n <= 5:
                errors.append("preset: stocks must be a whole number from 1 to 5")
            if p.get("difficulty", "normal") not in ("easy", "normal", "hard"):
                errors.append("preset: difficulty must be easy, normal or hard")

    view = {"fighters": [files["fighter"]] if isinstance(files.get("fighter"), dict) else [],
            "stages": [files["stage"]] if isinstance(files.get("stage"), dict) else [],
            "movesets": [files["moveset"]] if isinstance(files.get("moveset"), dict) else [],
            "extras": {k: files[k] for k in ("palette", "skin", "preset") if k in files}}
    ok, g = osaibridge.call("guardrails", "check_structured_output", json.dumps(view, default=str), "module")
    if ok and isinstance(g, dict):
        if not g.get("ok", True):
            errors += [f"guardrails: {e}" for e in g.get("errors", [])]
        warnings += [f"guardrails: {w}" for w in g.get("warnings", [])]
    else:
        warnings.append(f"local core guardrails {g}")

    d = Draft(str(mid), str(name), files, origin="")
    d.errors = errors
    d.warnings = warnings
    return d


SYSTEM = """You build scene modules for a 2D fighting game. Reply with ONE JSON object and nothing else.
Shape: {"id": "<new lowercase id>", "name": "<name>", "fighter"?: {...}, "moveset"?: {...}, "stage"?: {...},
"palette"?: {"fighter_id": "...", "palette": {"primary": "#rrggbb", "secondary": "#rrggbb", "accent": "#rrggbb"}},
"skin"?: {"fighter_id": "...", "color": "#rrggbb"}, "preset"?: {"p1": "...", "cpu": "...", "stage": "...", "stocks": 3}}
Copy the structure of the examples. Use a NEW id (lowercase letters, digits, _ or -) that is not one of:
vesper, quill, relay, forge, cub, alpine, bloomreach, emberfall, hearth. A new fighter needs a moveset with the same
fighter_id. Stages: no walk-offs, walls or hazards (rules all false). No code, paths or URLs."""


def build_prompt(request: str, content) -> str:
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    ex_f = strip(next(iter(content.fighters.values()), {}))
    ex_m = next(iter(content.movesets.values()), {})
    ex_s = strip(next(iter(content.stages.values()), {}))
    return (f"Example fighter: {json.dumps(ex_f)}\nExample moveset: {json.dumps(ex_m)}\n"
            f"Example stage: {json.dumps(ex_s)}\nExisting fighters: {', '.join(content.fighters)}\n"
            f"Existing stages: {', '.join(content.stages)}\n\nUser request: {request}\n\nJSON:")


def draft_from_request(request: str, settings: dict, retries: int = 2, origin: str = "local model") -> dict:
    request = (request or "").strip()
    if not request:
        return {"ok": False, "error": "Type a request first.", "attempts": []}
    if len(request) > 1000:
        return {"ok": False, "error": "Request is too long (max 1000 characters).", "attempts": []}
    ok, gr = osaibridge.call("guardrails", "check_request", request)
    if ok and isinstance(gr, dict) and gr.get("action") == "block":
        return {"ok": False, "error": "Blocked by JuniorLLM guardrails: " + "; ".join(gr.get("reasons", [])),
                "attempts": []}
    st = inference.status(settings)
    if st["status"] != "model connected":
        return {"ok": False, "error": "no model connected", "status": st["status"], "attempts": [],
                "hint": "Use the manual builder below, or connect your own Ollama or set JUNIOR_GGUF in Settings."}
    content = scenedata.Content()
    prompt = build_prompt(request, content)
    attempts = []
    for i in range(max(1, retries + 1)):
        res = inference.generate(settings, prompt, system=SYSTEM, json_mode=True)
        if not res.get("ok"):
            attempts.append({"attempt": i + 1, "error": res.get("error")})
            break
        obj, err = strict_parse(res.get("text", ""))
        if err:
            attempts.append({"attempt": i + 1, "error": err})
            prompt = build_prompt(request, content) + f"\nYour previous reply was rejected: {err}. Reply with one JSON object only."
            continue
        d = validate_module(obj, content)
        d.origin, d.request = origin, request
        if d.errors:
            attempts.append({"attempt": i + 1, "error": "validation failed", "details": d.errors[:10]})
            prompt = build_prompt(request, content) + "\nYour previous reply failed validation: " + "; ".join(d.errors[:6])
            continue
        attempts.append({"attempt": i + 1, "ok": True, "backend": res.get("backend")})
        return {"ok": True, "draft": d, "attempts": attempts}
    return {"ok": False, "error": "The model did not return a valid module.", "attempts": attempts}


def manual_template(kind: str, base: str, new_id: str, content=None) -> dict:
    content = content or scenedata.Content()
    strip = lambda d: {k: v for k, v in copy.deepcopy(d).items() if not k.startswith("_")}
    mod = {"id": new_id, "name": new_id}
    if kind == "fighter" and base in content.fighters:
        f = strip(content.fighters[base])
        f["id"] = new_id
        f["display_name"] = new_id.replace("_", " ").title()
        mod["fighter"] = f
        if base in content.movesets:
            m = strip(content.movesets[base])
            m["fighter_id"] = new_id
            mod["moveset"] = m
        pal = content.palette(base)
        if pal:
            mod["palette"] = {"fighter_id": new_id, "palette": dict(pal)}
    elif kind == "stage" and base in content.stages:
        s = strip(content.stages[base])
        s["id"] = new_id
        s["display_name"] = new_id.replace("_", " ").title()
        mod["stage"] = s
    return mod


def draft_from_manual(text: str, origin: str = "manual builder") -> dict:
    obj, err = strict_parse(text)
    if err:
        return {"ok": False, "error": err}
    d = validate_module(obj)
    d.origin = origin
    return {"ok": not d.errors, "draft": d, "error": None if not d.errors else "Validation failed."}


def install(draft: Draft, approved: bool) -> dict:
    if not approved:
        return {"ok": False, "error": "Not installed: the module was not approved."}
    fresh = validate_module({"id": draft.module_id, "name": draft.name, **draft.files})
    if fresh.errors:
        return {"ok": False, "error": "Not installed: validation failed.", "errors": fresh.errors}
    root = modules_dir()
    root.mkdir(parents=True, exist_ok=True)
    target = (root / draft.module_id).resolve()
    if target.parent != root.resolve() or not ID_RE.match(draft.module_id):
        return {"ok": False, "error": "Not installed: invalid module id."}
    if target.exists():
        return {"ok": False, "error": "Not installed: a module with this id already exists."}
    tmp = root / f".installing-{draft.module_id}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    manifest = {"id": draft.module_id, "name": draft.name, "origin": draft.origin, "request": draft.request,
                "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "protocol": gate.PROTOCOL,
                "contents": sorted(draft.files)}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for kind, obj in draft.files.items():
        (tmp / f"{kind}.json").write_text(json.dumps(obj, indent=2) + "\n")
    tmp.rename(target)
    rec = gate.record("scene.module.install", {"module_id": draft.module_id, "origin": draft.origin,
                                               "contents": sorted(draft.files)})
    return {"ok": True, "path": str(target), "receipt": rec.get("close"), "message": f"Installed module {draft.module_id}."}


def list_modules() -> list[dict]:
    root = modules_dir()
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        mf = d / "manifest.json"
        if not d.is_dir() or d.name.startswith(".") or not mf.is_file():
            continue
        try:
            man = json.loads(mf.read_text())
        except Exception:
            man = {"id": d.name, "name": d.name}
        out.append({"id": d.name, "name": man.get("name", d.name), "origin": man.get("origin", ""),
                    "contents": man.get("contents", []), "enabled": not (d / "disabled").exists()})
    return out


def _module_path(module_id: str) -> Path | None:
    if not ID_RE.match(module_id or ""):
        return None
    p = (modules_dir() / module_id).resolve()
    if p.parent != modules_dir().resolve() or not p.is_dir():
        return None
    return p


def set_enabled(module_id: str, enabled: bool) -> dict:
    p = _module_path(module_id)
    if not p:
        return {"ok": False, "error": "Module not found."}
    flag = p / "disabled"
    if enabled:
        flag.unlink(missing_ok=True)
    else:
        flag.write_text("")
    gate.record("scene.module.enable" if enabled else "scene.module.disable", {"module_id": module_id})
    return {"ok": True, "message": f"Module {module_id} {'enabled' if enabled else 'disabled'}."}


def delete(module_id: str, approved: bool) -> dict:
    if not approved:
        return {"ok": False, "error": "Not deleted: not confirmed."}
    p = _module_path(module_id)
    if not p:
        return {"ok": False, "error": "Module not found."}
    shutil.rmtree(p)
    gate.record("scene.module.delete", {"module_id": module_id})
    return {"ok": True, "message": f"Deleted module {module_id}."}
