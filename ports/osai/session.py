"""session: JuniorLLM prompt templates, fill-in, guardrails, send, and local history.

Protocol: goldend-osai-omega/1

Wraps ports.osai.prompts (which wraps JuniorLLM's own templates and guardrails).
Send order for the in-house design: the local model slot (GGUF run by a local
llama.cpp-style runtime) first; a loopback Ollama only as the optional second path.
History is a JSONL file in the app data folder (<data>/osai/session_history.jsonl)
that the user can clear. Answers are only stored when a real backend returned text.
"""
from __future__ import annotations

import json
import subprocess
import time

from . import config, guardrails, prompts, slot

PROTOCOL = config.PROTOCOL


def history_file():
    return config.data() / "osai" / "session_history.jsonl"


def templates():
    return prompts.templates()


def render(body, values):
    return prompts.render(body, values)


def check(text, task="chat"):
    return guardrails.check_request(text, task)


def rails(text, task="chat"):
    return prompts.rails(text, task)


def history(limit: int = 50) -> list:
    f = history_file()
    if not f.is_file():
        return []
    rows = []
    for ln in f.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows[-limit:]


def clear_history() -> dict:
    f = history_file()
    n = len(history(10**9))
    f.unlink(missing_ok=True)
    return {"protocol": PROTOCOL, "cleared": n, "path": str(f)}


def _record(row: dict) -> None:
    f = history_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def model_state(gguf=None, ollama_url=None) -> dict:
    s = slot.status(gguf, with_sha=False)
    o = prompts.backend_status(ollama_url=ollama_url, gguf="")
    ollama_ok = bool(o["ollama"]["reachable"] and o["ollama"]["models"])
    if s["state"] == "model file ready":
        path, label = "gguf", "model file ready"
    elif ollama_ok:
        path, label = "ollama", "model connected (optional Ollama path)"
    elif s["state"] == "no model yet":
        path, label = None, "no model yet"
    else:
        path, label = None, s["state"]
    return {"protocol": PROTOCOL, "path": path, "label": label, "slot": s,
            "ollama": o["ollama"], "model_pull": False}


def _gguf_generate(rt: str, path: str, text: str, n: int = 256) -> dict:
    cmd = [rt, "-m", path, "-p", text, "-n", str(n), "--no-display-prompt", "-no-cnv"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=config.env(), stdin=subprocess.DEVNULL)
    secs = time.perf_counter() - t0
    if p.returncode != 0:
        return {"ok": False, "error": f"runtime exit {p.returncode}: " + p.stderr.strip()[-300:]}
    return {"ok": True, "text": p.stdout.strip(), "seconds": round(secs, 3)}


def send(body: str, values: dict, task: str = "chat", gguf=None, ollama_url=None, model=None,
         record: bool = True) -> dict:
    """Fill the prompt, run JuniorLLM guardrails, then ask the connected local model.

    result: "answered" | "no model yet" | "no model connected" | blocked... | "backend error: ..."
    "answer" is only set when a real backend returned text.
    """
    r = prompts.render(body, values)
    final = r["final_prompt"]
    g = guardrails.check_request(final, task)
    res = {"protocol": PROTOCOL, "final_prompt": final, "unfilled": r["unfilled"], "guardrail": g,
           "answer": None, "answered_by": None, "blocked": False}
    if g.get("action") == "block":
        res.update(blocked=True, result="blocked by JuniorLLM guardrails; nothing was sent")
    else:
        rl = g.get("rails") or {}
        sp = rl.get("scan_prompt")
        to_model = g.get("redacted_text") or final
        res["sent_text"] = to_model
        ms = model_state(gguf, ollama_url)
        res["model"] = {"path": ms["path"], "label": ms["label"], "slot_state": ms["slot"]["state"]}
        if not isinstance(sp, dict) or "ok" not in sp:
            res.update(blocked=True, result="blocked: JuniorLLM guardrails unavailable; nothing was sent")
        elif ms["path"] == "gguf":
            s = ms["slot"]
            try:
                out = _gguf_generate(s["runtime"]["path"], s["path"], to_model)
            except Exception as e:
                out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            if out["ok"]:
                res.update(answer=out["text"], answered_by="local runtime " + str(s["runtime"]["path"]) + " with " + str(s["path"]),
                           result="answered", seconds=out["seconds"])
            else:
                res["result"] = "backend error: " + out["error"]
        elif ms["path"] == "ollama":
            p = prompts.send(body, values, task, ollama_url=ollama_url, gguf="", model=model)
            res.update(answer=p.get("answer"), answered_by=p.get("answered_by"), result=p.get("result"),
                       blocked=bool(p.get("blocked")))
        else:
            res["result"] = ms["label"] if ms["label"] != "no model yet" else "no model yet"
    if record:
        try:
            _record({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": final[:4000], "result": res.get("result"),
                     "answered_by": res.get("answered_by"), "answer": (res.get("answer") or "")[:4000] or None})
        except Exception as e:
            res["history_error"] = str(e)
    return res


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
    _signal = "ports.osai.session prompt templates fill-in history model state protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.session gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.session",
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
