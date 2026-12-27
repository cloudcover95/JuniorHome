"""vault: read-only view of the JuniorCloud vault, Obsidian notes and ledger architecture.

Protocol: goldend-osai-omega/1

Reads, never writes:
  JuniorLLM junior_osai/vault/            TEAM_REPORT.md and findings/*.md (research notes)
  JuniorLLM junior_osai/goldens/          golden contract files (JSON)
  JuniorLLM obsidian/vault_bridge.py      Obsidian-compatible note + SKILL.md pin writer (not called here)
  JuniorHome obsidian/                    Obsidian vault folder in this repo
  JuniorHome web3node/ledger.py           append-only local ledger (~/.juniorhome/gaia_mesh/ledger.jsonl)
  JuniorHome web3node/juniors_ledger.py   hash-chained local ledger (~/.juniorhome/os/juniors_ledger.jsonl)
  JuniorHome web3node/ledger_verify.py    chain check of web3node/vault/ledger.jsonl
  JuniorLLM rails/ledger/close_ledger.py  append-only sha256 close-chain ledger
  JuniorHome kernel/notes/quant_brain_obsidian.py  Obsidian notes + ledger bridge

Ledgers are looked up under the app HOME (config.home()) so the user's real folders are
only read when that HOME is the real one. Nothing here mints, syncs or posts.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from . import config

PROTOCOL = config.PROTOCOL


def _count_lines(p: Path) -> int:
    try:
        return sum(1 for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
    except Exception:
        return 0


def _jsonl(p: Path) -> list:
    rows = []
    try:
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    rows.append({"_unparsed": ln[:120]})
    except Exception:
        pass
    return rows


def verify_close_chain(p: Path) -> dict:
    """Verify a JuniorLLM rails/ledger/close_ledger.py file: close = sha256(prev || pack || text)[:16]."""
    if not p.is_file():
        return {"exists": False, "entries": 0}
    prev = "0" * 16
    rows = _jsonl(p)
    for i, e in enumerate(rows):
        if not isinstance(e, dict) or e.get("seq") != i or e.get("prev") != prev:
            return {"exists": True, "entries": len(rows), "ok": False, "first_bad": i}
        want = hashlib.sha256((prev + str(e.get("pack", "")) + str(e.get("text", ""))).encode()).hexdigest()[:16]
        if e.get("close") != want:
            return {"exists": True, "entries": len(rows), "ok": False, "first_bad": i}
        prev = e["close"]
    return {"exists": True, "entries": len(rows), "ok": True, "tip": prev if rows else None}


def verify_prev_chain(p: Path) -> dict:
    """Verify a prev/hash chain (web3node ledger_verify.py rule)."""
    if not p.is_file():
        return {"exists": False, "entries": 0}
    prev, n = "0" * 16, 0
    for row in _jsonl(p):
        if n and row.get("prev") != prev:
            return {"exists": True, "entries": n, "ok": False, "first_bad": n}
        prev = row.get("hash", prev)
        n += 1
    return {"exists": True, "entries": n, "ok": True, "tip": prev if n else None}


def osai_vault() -> dict:
    llm = config.repo("JuniorLLM")
    if llm is None:
        return {"available": False, "note": "sibling repo JuniorLLM not found"}
    v = llm / "junior_osai" / "vault"
    findings = sorted((v / "findings").glob("*.md")) if (v / "findings").is_dir() else []
    goldens = sorted((llm / "junior_osai" / "goldens").glob("*.json"))
    recent = []
    for f in findings[-8:]:
        title = ""
        try:
            title = next((ln.lstrip("# ").strip() for ln in f.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("#")), "")
        except Exception:
            pass
        recent.append({"file": f.name, "title": title[:100]})
    return {"available": v.is_dir(), "path": "JuniorLLM junior_osai/vault", "team_report": (v / "TEAM_REPORT.md").is_file(),
            "findings": len(findings), "goldens": len(goldens), "recent_findings": recent,
            "kind": "research notes and golden contracts; not model weights"}


def obsidian() -> dict:
    llm = config.repo("JuniorLLM")
    home_obs = config.JH / "obsidian"
    bridge = (llm / "obsidian" / "vault_bridge.py") if llm else None
    notes = sorted(home_obs.rglob("*.md")) if home_obs.is_dir() else []
    user_vault = config.home() / ".juniorhome" / "obsidian"
    return {"juniorhome_obsidian_dir": home_obs.is_dir(), "juniorhome_obsidian_notes": len(notes),
            "juniorllm_vault_bridge": bool(bridge and bridge.is_file()),
            "juniorllm_vault_bridge_path": "JuniorLLM obsidian/vault_bridge.py",
            "app_home_obsidian": user_vault.is_dir(),
            "app_home_obsidian_notes": len(list(user_vault.rglob("*.md"))) if user_vault.is_dir() else 0,
            "second_brain_write_note": (config.JH / "web3node" / "second_brain.py").is_file()}


def ledgers() -> list:
    home = config.home()
    jh = config.JH
    llm = config.repo("JuniorLLM")
    rows = []
    g = home / ".juniorhome" / "gaia_mesh" / "ledger.jsonl"
    rows.append({"ledger": "gaia mesh ledger", "source": "JuniorHome web3node/ledger.py", "path": str(g),
                 "exists": g.is_file(), "entries": _count_lines(g), "chain": "per-row sha3, not chained"})
    j = home / ".juniorhome" / "os" / "juniors_ledger.jsonl"
    rows.append(dict({"ledger": "juniors ledger", "source": "JuniorHome web3node/juniors_ledger.py", "path": str(j)},
                     **verify_prev_chain(j)))
    v = jh / "web3node" / "vault" / "ledger.jsonl"
    rows.append(dict({"ledger": "web3node vault ledger", "source": "JuniorHome web3node/ledger_verify.py", "path": str(v)},
                     **verify_prev_chain(v)))
    q = home / ".juniorhome" / "notes" / "quant_brain" / "ledger.jsonl"
    rows.append({"ledger": "quant brain ledger", "source": "JuniorHome kernel/notes/quant_brain_obsidian.py", "path": str(q),
                 "exists": q.is_file(), "entries": _count_lines(q), "chain": "plain JSONL"})
    b4 = home / ".juniorhome" / "obsidian" / "brain_close_ledger.jsonl"
    rows.append(dict({"ledger": "brain 4B obsidian close ledger", "source": "JuniorHome ports/brain/obsidian_ledger.py", "path": str(b4)},
                     **verify_close_chain(b4)))
    if llm is not None:
        rows.append({"ledger": "close ledger tool", "source": "JuniorLLM rails/ledger/close_ledger.py",
                     "path": "JuniorLLM rails/ledger/close_ledger.py", "exists": (llm / "rails/ledger/close_ledger.py").is_file(),
                     "chain": "sha256(prev || pack || text)[:16]"})
    return rows


def overview() -> dict:
    t0 = time.perf_counter()
    return {"protocol": PROTOCOL, "osai_vault": osai_vault(), "obsidian": obsidian(), "ledgers": ledgers(),
            "read_only": True, "seconds": round(time.perf_counter() - t0, 3)}


def findings(limit: int = 50) -> list:
    llm = config.repo("JuniorLLM")
    if llm is None:
        return []
    d = llm / "junior_osai" / "vault" / "findings"
    return [{"file": f.name} for f in sorted(d.glob("*.md"))[:limit]] if d.is_dir() else []


def read_finding(name: str, max_chars: int = 20000) -> dict:
    llm = config.repo("JuniorLLM")
    if llm is None:
        return {"error": "sibling repo JuniorLLM not found"}
    d = (llm / "junior_osai" / "vault" / "findings").resolve()
    f = (d / name).resolve()
    if f.parent != d or not f.is_file():
        return {"error": "not found"}
    return {"file": f.name, "text": f.read_text(encoding="utf-8", errors="replace")[:max_chars]}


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
    _signal = "ports.osai.vault vault Obsidian ledgers close chain verify protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.vault gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.vault",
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
