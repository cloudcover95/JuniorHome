"""Prompt page adapter: templates from the repos, JuniorLLM guardrails and routing.

Templates are read as data. Nothing here downloads a model. A model answer is
only returned when a real local backend (Ollama-compatible URL or JUNIOR_GGUF
via llama.cpp) actually produces text.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config


def _llm():
    return config.repo_or_missing("JuniorLLM")


def _saved():
    return config.data() / "prompts"
VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}|\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


def _self_prompt_template() -> str:
    src = _read(_llm() / "agent/self_prompt.py")
    m = re.search(r'TEMPLATE = """(.*?)"""', src, re.S)
    return m.group(1) if m else ""


def _playground_template() -> str:
    src = _read(_llm() / "playground/app.py")
    m = re.search(r'system_prompt = f"(.*?)"\n', src)
    if not m:
        return ""
    return m.group(1).replace("{context_string}", "{context}").replace("{chat_input}", "{command}").replace("\\n", "\n")


def templates():
    out = []
    t = _self_prompt_template()
    if t:
        out.append({"id": "self_prompt", "name": "JuniorOvernight self-prompt", "source": "JuniorLLM agent/self_prompt.py TEMPLATE",
                    "kind": "prompt template", "body": t,
                    "note": "Overnight builder prompt. Shown as a template only; nothing overnight is run."})
    g = _read(_llm() / "grok_bot/PROMPT.md")
    if g:
        out.append({"id": "grok_bot", "name": "grok_bot routine prompt", "source": "JuniorLLM grok_bot/PROMPT.md",
                    "kind": "routine instructions (data)", "body": g, "note": "Treated as data; its instructions are not executed."})
    f = _read(_llm() / "adaptations/fable/docs/BEHAVIOR_CARD.md")
    if f:
        out.append({"id": "fable_card", "name": "JuniorLLM-Fable behavior card (role)", "source": "JuniorLLM adaptations/fable/docs/BEHAVIOR_CARD.md",
                    "kind": "role / system prompt", "body": f + "\n\nTask:\n{{task}}\n", "note": "Role text from the repo; a {{task}} slot is appended by this page."})
    p = _playground_template()
    if p:
        out.append({"id": "playground", "name": "Playground context prompt", "source": "JuniorLLM playground/app.py system_prompt",
                    "kind": "prompt template", "body": p, "note": "The playground fills {context} from its memory search; here you fill it."})
    out.append({"id": "blank", "name": "Blank prompt", "source": "(none)", "kind": "empty", "body": "", "note": ""})
    for o in out:
        o["variables"] = variables(o["body"])
    return out


def variables(body: str):
    seen = []
    for m in VAR.finditer(body or ""):
        name = m.group(1) or m.group(2)
        if name not in seen:
            seen.append(name)
    return seen


def render(body: str, values: dict):
    missing = []

    def sub(m):
        name = m.group(1) or m.group(2)
        v = values.get(name)
        if v is None or v == "":
            if name not in missing:
                missing.append(name)
            return m.group(0)
        return str(v)
    return {"final_prompt": VAR.sub(sub, body or ""), "unfilled": missing}


def _safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "").strip())[:60].strip("._")
    return s or "untitled"


def save(name: str, body: str, values: dict, template_id: str = ""):
    _saved().mkdir(parents=True, exist_ok=True)
    s = _safe_name(name)
    rec = {"name": s, "template_id": template_id, "body": body, "values": values,
           "saved_at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    (_saved() / f"{s}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return {"saved": s, "path": str(_saved() / f"{s}.json")}


def load(name: str):
    f = _saved() / f"{_safe_name(name)}.json"
    if not f.is_file():
        return {"error": "not found"}
    return json.loads(f.read_text(encoding="utf-8"))


def list_saved():
    if not _saved().exists():
        return []
    out = []
    for f in sorted(_saved().glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            out.append({"name": d.get("name", f.stem), "template_id": d.get("template_id", ""), "saved_at": d.get("saved_at", "")})
        except Exception:
            pass
    return out


def rails(text: str, task: str = "chat"):
    """Run JuniorLLM's real guardrails, safety classifier and model router in a subprocess."""
    code = r"""
import sys, json
sys.path.insert(0, %r)
d = json.loads(sys.stdin.read())
text, task = d["text"], d.get("task") or "chat"
out = {}
def rec(key, fn):
    try:
        out[key] = fn()
    except Exception as e:
        out[key] = {"error": type(e).__name__ + ": " + str(e)[:200]}
from agent.guardrails import scan_prompt
rec("scan_prompt", lambda: dict(scan_prompt(text).to_dict(), source="JuniorLLM agent/guardrails.py scan_prompt"))
from junior_aie.guard_mw import apply
def g():
    r = apply(text)
    return {"ok": r.ok, "text": r.text, "reasons": r.reasons, "source": "JuniorLLM junior_aie/guard_mw.py apply (scan + email/phone redaction)"}
rec("guard_mw", g)
from adaptations.fable.safety.classifier import classify_request
def c():
    r = classify_request(text)
    return {"action": r.action, "category": r.category.value, "confidence": r.confidence, "reason": r.reason,
            "source": "JuniorLLM adaptations/fable/safety/classifier.py FableStyleSafetyClassifier"}
rec("safety_classifier", c)
from junior_aie.router import ModelRouter
def rt():
    r = ModelRouter().choose(task, float(d.get("ram_gb") or 8.0))
    return {"primary": r.primary.name, "backend": r.primary.backend, "kind": r.primary.kind, "fallbacks": r.fallbacks,
            "score": r.score, "prefer": r.reason, "source": "JuniorLLM junior_aie/router.py ModelRouter + ports/registry.py pick",
            "note": "Chooses a named Junior port; it does not call a model."}
rec("model_router", rt)
def ir():
    from juniorllm.router.intent_router import IntentRouter
    R = IntentRouter()
    cl = R.safety.classify(text)
    return {"portal_selected": R._select_portal(text, cl), "safety_action": cl.action,
            "source": "JuniorLLM juniorllm/router/intent_router.py IntentRouter",
            "note": "Only the portal choice is used. IntentRouter.route() can return fixed portal text or tool output, so its text is never shown as a model answer."}
rec("intent_router", ir)
print(json.dumps(out))
""" % str(_llm())
    try:
        p = subprocess.run([sys.executable, "-c", code], cwd=str(_llm()), env=config.env(), input=json.dumps({"text": text, "task": task}),
                           capture_output=True, text=True, timeout=60)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "stderr": ""}


def _loopback(url: str) -> bool:
    from urllib.parse import urlparse
    try:
        u = urlparse(url)
    except Exception:
        return False
    return u.scheme in ("http", "https") and (u.hostname in ("127.0.0.1", "localhost", "::1"))


def backend_status(ollama_url: str | None = None, gguf: str | None = None, model: str | None = None):
    """Check the local model slots. Only loopback Ollama URLs are used."""
    url = (ollama_url or os.environ.get("JUNIOR_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
    models, reachable, note = [], False, None
    if not _loopback(url):
        note = "Ollama URL is not a 127.0.0.1/localhost address; not used"
    else:
        try:
            with urllib.request.urlopen(url + "/api/tags", timeout=1.5) as r:
                reachable = r.status == 200
                models = [m.get("name") for m in json.loads(r.read()).get("models", [])]
        except Exception:
            pass
    chosen = model if model and model in models else (models[0] if models else None)
    gguf = gguf or os.environ.get("JUNIOR_GGUF", "")
    llama = shutil.which("llama-cli") or shutil.which("llama-cpp")
    g = {"path": gguf or None, "exists": bool(gguf) and Path(gguf).is_file(), "llama_cpp": llama}
    if g["exists"]:
        with open(gguf, "rb") as fh:
            g["magic_ok"] = fh.read(4) == b"GGUF"
    connected = (reachable and bool(models)) or bool(g.get("magic_ok") and llama)
    out = {"protocol": config.PROTOCOL, "status": "model connected" if connected else "no model connected",
           "ollama": {"url": url, "reachable": reachable, "models": models, "model": chosen},
           "gguf": g, "weights_downloaded": False}
    if note:
        out["ollama"]["note"] = note
    if g.get("magic_ok") and not llama:
        out["gguf"]["note"] = "GGUF file present but no llama-cli on this machine"
    return out


def send(body: str, values: dict, task: str = "chat", ollama_url: str | None = None,
         gguf: str | None = None, model: str | None = None):
    r = render(body, values)
    final = r["final_prompt"]
    rl = rails(final, task)
    blocked = []
    if isinstance(rl.get("scan_prompt"), dict) and rl["scan_prompt"].get("ok") is False:
        blocked.append("guardrail scan_prompt: " + ", ".join(rl["scan_prompt"].get("reasons", [])))
    sc = rl.get("safety_classifier")
    if isinstance(sc, dict) and sc.get("action") == "refuse":
        blocked.append("safety classifier refused: " + str(sc.get("reason")))
    to_model = rl.get("guard_mw", {}).get("text", final) if isinstance(rl.get("guard_mw"), dict) else final
    be = backend_status(ollama_url, gguf, model)
    res = {"final_prompt": final, "unfilled": r["unfilled"], "rails": rl, "sent_text": to_model, "backend": be,
           "blocked": bool(blocked), "block_reasons": blocked, "answer": None, "answered_by": None}
    if blocked:
        res["result"] = "blocked by JuniorLLM guardrails; nothing was sent"
        return res
    if be["status"] != "model connected":
        res["result"] = "no model connected"
        return res
    if not isinstance(rl.get("scan_prompt"), dict) or "ok" not in rl["scan_prompt"]:
        res["blocked"] = True
        res["block_reasons"] = ["JuniorLLM guardrails unavailable"]
        res["result"] = "blocked: JuniorLLM guardrails unavailable; nothing was sent"
        return res
    if be["ollama"]["reachable"] and be["ollama"]["models"]:
        m = be["ollama"]["model"]
        req = urllib.request.Request(be["ollama"]["url"] + "/api/generate", method="POST",
                                     data=json.dumps({"model": m, "prompt": to_model, "stream": False}).encode(),
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                d = json.loads(resp.read())
            res["answer"] = d.get("response", "")
            res["answered_by"] = "Ollama " + str(m) + " at " + be["ollama"]["url"]
            res["result"] = "answered"
        except Exception as e:
            res["result"] = "backend error: " + type(e).__name__ + ": " + str(e)
        return res
    try:
        p = subprocess.run([be["gguf"]["llama_cpp"], "-m", be["gguf"]["path"], "-p", to_model, "-n", "256", "--no-display-prompt"],
                           capture_output=True, text=True, timeout=300, env=config.env())
        res["answer"] = p.stdout
        res["answered_by"] = "llama.cpp " + str(be["gguf"]["llama_cpp"]) + " with " + str(be["gguf"]["path"])
        res["result"] = "answered" if p.returncode == 0 else "backend error rc=" + str(p.returncode)
    except Exception as e:
        res["result"] = "backend error: " + type(e).__name__ + ": " + str(e)
    return res


def inventory():
    checks = []
    def add(name, path, status, note):
        checks.append({"module": name, "path": path, "status": status, "note": note})
    rl = rails("hello", "chat")
    ok = lambda k: isinstance(rl.get(k), dict) and "error" not in rl[k]
    add("Guardrail scan_prompt", "JuniorLLM agent/guardrails.py", "works" if ok("scan_prompt") else "broken", "injection phrase scan")
    add("Guard middleware", "JuniorLLM junior_aie/guard_mw.py", "works" if ok("guard_mw") else "broken", "scan + email/phone redaction")
    add("Fable safety classifier", "JuniorLLM adaptations/fable/safety/classifier.py", "works" if ok("safety_classifier") else "broken", "allow / fallback / refuse")
    add("Model router", "JuniorLLM junior_aie/router.py + ports/registry.py", "works" if ok("model_router") else "broken", "picks a named port; calls no model")
    add("Intent router", "JuniorLLM juniorllm/router/intent_router.py", "works (routing only)" if ok("intent_router") else "broken", "portal text for fable/kimi is fixed text, not model output")
    add("Prompt registry", "JuniorLLM junior_aie/prompts.py", "works", "versioning/rollback in memory")
    add("Self-prompt composer", "JuniorLLM agent/self_prompt.py", "works", "template used on this page")
    add("Swift Guardrail", "JuniorLLM rails/swift/Sources/JuniorRails/Guardrail.swift", "needs Mac", "Swift package; not built on Linux")
    add("Gemma-4 / Kimi loaders", "JuniorLLM adaptations/gemma4, kimi_k3", "needs a model (MLX)", "weights not on disk; nothing downloaded")
    add("Qwen GGUF loader", "JuniorLLM adaptations/qwen/gguf_loader.py", "needs a model", "JUNIOR_GGUF slot")
    add("Overnight agent", "JuniorLLM agent/overnight.py", "not run", "overnight code is excluded")
    return checks


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "ports.osai.prompts templates guardrails routing backend status protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.prompts gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.prompts",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": _flags,
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__" and "--selftest" in __import__("sys").argv:
    import json as _json
    print(_json.dumps({"ok": True, **gaia_receipt()}, indent=2, default=str))
