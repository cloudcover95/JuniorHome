"""Local inference backends: a user-set Ollama URL (loopback only) or JUNIOR_GGUF.

Protocol: goldend-osai-omega/1. model_pull is false: nothing is ever downloaded.
Only 127.0.0.1 / localhost / ::1 Ollama URLs are used.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from . import osaibridge

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def is_loopback(url: str) -> bool:
    try:
        u = urlparse(url)
    except Exception:
        return False
    return u.scheme in ("http", "https") and (u.hostname or "") in LOOPBACK


def gguf_path(settings: dict) -> str:
    return (settings.get("gguf_path") or os.environ.get("JUNIOR_GGUF", "") or "").strip()


def status(settings: dict) -> dict:
    url = (settings.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")
    out = {"status": "no model connected", "ollama": {"url": url, "loopback": is_loopback(url), "reachable": False,
                                                     "models": []},
           "gguf": None, "model_pull": False, "weights_downloaded": False}
    if not out["ollama"]["loopback"]:
        out["ollama"]["note"] = "only loopback Ollama URLs (127.0.0.1) are used"
    else:
        try:
            with urllib.request.urlopen(url + "/api/tags", timeout=1.5) as r:
                data = json.loads(r.read() or b"{}")
            out["ollama"]["reachable"] = True
            out["ollama"]["models"] = [m.get("name") for m in data.get("models", []) if m.get("name")]
        except Exception as e:
            out["ollama"]["note"] = f"not reachable ({type(e).__name__})"
    g = gguf_path(settings)
    if g:
        p = Path(g)
        info = {"path": g, "exists": p.is_file()}
        if p.is_file():
            with p.open("rb") as f:
                info["magic_ok"] = f.read(4) == b"GGUF"
            info["bytes"] = p.stat().st_size
        info["llama_cpp"] = shutil.which("llama-cli") or shutil.which("llama-cpp") or shutil.which("main")
        out["gguf"] = info
    else:
        out["gguf"] = {"path": None, "note": "JUNIOR_GGUF not set"}
    if out["ollama"]["models"] or (out["gguf"] or {}).get("magic_ok"):
        out["status"] = "model connected"
    ok, core = osaibridge.call("prompts", "backend_status", ollama_url=url, gguf=g or None)
    if ok:
        out["core_backend_status"] = core
    return out


def generate(settings: dict, prompt: str, system: str | None = None, timeout: float = 120.0,
             json_mode: bool = False) -> dict:
    """Ask the connected local model. Returns {"ok", "text", "backend"} or {"ok": False, "error"}.
    Never downloads anything."""
    st = status(settings)
    url = st["ollama"]["url"]
    if st["ollama"]["models"]:
        model = st["ollama"]["models"][0]
        body = {"model": model, "prompt": prompt, "stream": False}
        if system:
            body["system"] = system
        if json_mode:
            body["format"] = "json"
        try:
            req = urllib.request.Request(url + "/api/generate", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read() or b"{}")
            return {"ok": True, "text": str(data.get("response", "")), "backend": f"ollama:{model}"}
        except Exception as e:
            return {"ok": False, "error": f"backend error: {type(e).__name__}: {e}"}
    g = st.get("gguf") or {}
    if g.get("magic_ok"):
        if not g.get("llama_cpp"):
            return {"ok": False, "error": "JUNIOR_GGUF is set but no llama.cpp binary (llama-cli) is installed"}
        import subprocess
        cmd = [g["llama_cpp"], "-m", g["path"], "-p", (system + "\n\n" if system else "") + prompt, "-n", "512",
               "--no-display-prompt"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return {"ok": True, "text": p.stdout, "backend": "llama.cpp"}
        except Exception as e:
            return {"ok": False, "error": f"backend error: {type(e).__name__}: {e}"}
    return {"ok": False, "error": "no model connected"}
