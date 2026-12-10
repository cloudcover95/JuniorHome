#!/usr/bin/env python3
"""Hardware-to-software seam emulator: juniorctl on PATH -> JuniorOS overlay admit.

Roadmap item
  JuniorLLM docs/BETA_TO_OS.md, JuniorOS overlay: "juniorctl on PATH" beside
  bitnetd.service on 127.0.0.1:8765 and os-release.junior. This seam is the
  PATH-resolution layer only: given an emulated PATH and an emulated file
  table, does the shell that boots the overlay resolve juniorctl to the
  overlay copy, and is that resolution safe. It is not ROADMAP T13 (the
  overnight build owns the juniorctl skill-pin height; no skill pin is read
  here), not ROADMAP #3 i2sd sysfs, and not a re-run of the os-release,
  systemd-unit, SBC T4, or SFF T0 seams.

What it emulates
  A fixture is {name, path, files, overlay_dir}. path is a PATH string.
  files maps an absolute path to {mode (octal int), uid, kind "file"|"link"|
  "dir", target (for links)}. Nothing is read from the real filesystem or
  the real PATH. Per fixture, in order:
  1. Split path on ":". An empty entry or "." means the current directory
     and is reject (relative_path_entry). Any non-absolute entry: reject.
  2. Walk entries in order; the first entry whose <dir>/juniorctl exists in
     files wins (shadowing is by order, like execvp).
  3. No hit anywhere -> hold (not_on_path).
  4. Link: follow at most 4 hops through files; a loop or longer chain ->
     reject (link_loop); a dangling link -> hold (dangling_link).
  5. Resolved kind must be file and mode must have an execute bit
     (0o111 any); else hold (not_executable).
  6. Resolved file or its directory world-writable (mode & 0o002) ->
     reject (world_writable). Owner uid must be 0; else hold (not_root_owned).
  7. If the winning entry is not overlay_dir, and the overlay copy exists
     later in PATH -> hold (shadowed_by_<dir>) so the operator sees which
     copy runs. If the overlay copy is absent from PATH -> hold
     (overlay_not_on_path).
  Verdict: reject if any reject; hold if any hold; admit when the overlay
  copy wins the PATH walk and passes 4 to 6. bitnetd stays at the string
  127.0.0.1:8765 and is never opened. live stays False. Rows chain with
  close rule sha256(prev || pack || text)[:16] at rate 0.05. pack is 2-bit
  trit codes (0 hold, 1 admit, 2 reject), four per byte, low bits first,
  one code per check stage then the verdict.

What it does not touch
  No real PATH, no os.stat, no exec of juniorctl, no systemd, no /dev.
  No sockets: the bitnetd bind is a string and is never opened. Does not
  import or re-run any other scripts/ file. No model, no GGUF, no network.
  Rows go to a tempfile removed after the run. Standard library only.
  Flags: mint, socket, layer_one, fetch, ue5_launch all False.

How to run
  python3 scripts/hwsw_juniorctl_path_resolution_overlay_admit_seam.py        # self-test, prints JSON
  python3 scripts/hwsw_juniorctl_path_resolution_overlay_admit_seam.py demo   # emulated rows
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile

RATE = 0.05
BITNETD_BIND = "127.0.0.1:8765"
OVERLAY_DIR = "/usr/local/junior/bin"
GENESIS = "0" * 16
MAX_HOPS = 4
STAGES = ("path_syntax", "lookup", "link", "exec_bit", "perms", "overlay_win")
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def _f(mode=0o755, uid=0):
    return {"kind": "file", "mode": mode, "uid": uid}


def _l(target, uid=0):
    return {"kind": "link", "mode": 0o777, "uid": uid, "target": target}


def _d(mode=0o755, uid=0):
    return {"kind": "dir", "mode": mode, "uid": uid}


def _dirname(p: str) -> str:
    return p.rsplit("/", 1)[0] or "/"


def resolve(path: str, files: dict, overlay_dir: str = OVERLAY_DIR) -> dict:
    stages = {}
    entries = path.split(":")
    for e in entries:
        if e in ("", ".") or not e.startswith("/"):
            return {"verdict": "reject", "why": "relative_path_entry", "winner": None, "stages": {"path_syntax": 2}}
    stages["path_syntax"] = 1
    hits = [e for e in entries if e.rstrip("/") + "/juniorctl" in files]
    if not hits:
        stages["lookup"] = 0
        return {"verdict": "hold", "why": "not_on_path", "winner": None, "stages": stages}
    stages["lookup"] = 1
    winner = hits[0]
    cur = winner.rstrip("/") + "/juniorctl"
    hops = 0
    while files[cur]["kind"] == "link":
        hops += 1
        if hops > MAX_HOPS:
            stages["link"] = 2
            return {"verdict": "reject", "why": "link_loop", "winner": winner, "stages": stages}
        nxt = files[cur]["target"]
        if nxt not in files:
            stages["link"] = 0
            return {"verdict": "hold", "why": "dangling_link", "winner": winner, "stages": stages}
        cur = nxt
    stages["link"] = 1
    node = files[cur]
    if node["kind"] != "file" or not node["mode"] & 0o111:
        stages["exec_bit"] = 0
        return {"verdict": "hold", "why": "not_executable", "winner": winner, "stages": stages}
    stages["exec_bit"] = 1
    parent = files.get(_dirname(cur), _d())
    if node["mode"] & 0o002 or parent["mode"] & 0o002:
        stages["perms"] = 2
        return {"verdict": "reject", "why": "world_writable", "winner": winner, "stages": stages}
    if node["uid"] != 0:
        stages["perms"] = 0
        return {"verdict": "hold", "why": "not_root_owned", "winner": winner, "stages": stages}
    stages["perms"] = 1
    if winner.rstrip("/") != overlay_dir:
        later = [e for e in hits if e.rstrip("/") == overlay_dir]
        stages["overlay_win"] = 0
        why = "shadowed_by_" + winner.strip("/").replace("/", "_") if later else "overlay_not_on_path"
        return {"verdict": "hold", "why": why, "winner": winner, "stages": stages}
    stages["overlay_win"] = 1
    return {"verdict": "admit", "why": "", "winner": winner, "stages": stages}


STD = "/usr/local/junior/bin:/usr/local/bin:/usr/bin:/bin"
OV = OVERLAY_DIR + "/juniorctl"
FIXTURES = [
    {"name": "overlay_first", "path": STD, "files": {OV: _f()}},
    {"name": "not_on_path", "path": STD, "files": {}},
    {"name": "shadowed_by_usr_local_bin", "path": "/usr/local/bin:" + STD,
     "files": {OV: _f(), "/usr/local/bin/juniorctl": _f()}},
    {"name": "overlay_not_on_path", "path": "/usr/local/bin:/usr/bin",
     "files": {"/usr/local/bin/juniorctl": _f()}},
    {"name": "relative_dot", "path": ".:" + STD, "files": {OV: _f()}},
    {"name": "empty_entry", "path": STD + ":", "files": {OV: _f()}},
    {"name": "relative_dir", "path": "bin:" + STD, "files": {OV: _f()}},
    {"name": "no_exec_bit", "path": STD, "files": {OV: _f(0o644)}},
    {"name": "world_writable_file", "path": STD, "files": {OV: _f(0o777)}},
    {"name": "world_writable_dir", "path": STD, "files": {OV: _f(), OVERLAY_DIR: _d(0o777)}},
    {"name": "not_root_owned", "path": STD, "files": {OV: _f(0o755, 1000)}},
    {"name": "link_ok", "path": STD,
     "files": {OV: _l("/opt/junior/juniorctl.real"), "/opt/junior/juniorctl.real": _f(), "/opt/junior": _d()}},
    {"name": "link_dangling", "path": STD, "files": {OV: _l("/opt/junior/missing")}},
    {"name": "link_loop", "path": STD, "files": {OV: _l("/a"), "/a": _l("/b"), "/b": _l("/a")}},
    {"name": "link_to_dir", "path": STD, "files": {OV: _l("/opt/junior"), "/opt/junior": _d()}},
]


def build_row(prev: str, fx: dict) -> dict:
    res = resolve(fx["path"], fx["files"])
    codes = [res["stages"].get(s, 0) for s in STAGES]
    codes.append({"hold": 0, "admit": 1, "reject": 2}[res["verdict"]])
    while len(codes) % 4:
        codes.append(0)
    pack = bytearray()
    for i in range(0, len(codes), 4):
        pack.append(sum(c << (2 * j) for j, c in enumerate(codes[i:i + 4])))
    pack = bytes(pack)
    text = json.dumps({"fixture": fx["name"], "path": fx["path"], "verdict": res["verdict"],
                       "why": res["why"], "winner": res["winner"]}, sort_keys=True)
    return {
        "seam": "juniorctl_path_resolution->junioros_overlay_admit",
        "roadmap": "JuniorLLM docs/BETA_TO_OS.md JuniorOS overlay (juniorctl on PATH)",
        "fixture": fx["name"], "bitnetd_bind": BITNETD_BIND,
        "verdict": res["verdict"], "why": res["why"], "winner": res["winner"],
        "live": False, "exec": False, "pack_hex": pack.hex(), "text": text,
        "rate": RATE, "prev": prev, "close": close(prev, pack, text), "fire": False, **FLAGS,
    }


def run(fixtures=FIXTURES) -> list:
    rows, prev = [], GENESIS
    for fx in fixtures:
        r = build_row(prev, fx)
        rows.append(r)
        prev = r["close"]
    return rows


def selftest() -> dict:
    rows = run()
    by = {r["fixture"]: r for r in rows}
    with tempfile.TemporaryDirectory() as td:
        p = td + "/juniorctl_path_rows.jsonl"
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        with open(p, encoding="utf-8") as fh:
            assert [json.loads(x) for x in fh] == rows
    exp = {
        "overlay_first": ("admit", ""), "not_on_path": ("hold", "not_on_path"),
        "shadowed_by_usr_local_bin": ("hold", "shadowed_by_usr_local_bin"),
        "overlay_not_on_path": ("hold", "overlay_not_on_path"),
        "relative_dot": ("reject", "relative_path_entry"), "empty_entry": ("reject", "relative_path_entry"),
        "relative_dir": ("reject", "relative_path_entry"), "no_exec_bit": ("hold", "not_executable"),
        "world_writable_file": ("reject", "world_writable"), "world_writable_dir": ("reject", "world_writable"),
        "not_root_owned": ("hold", "not_root_owned"), "link_ok": ("admit", ""),
        "link_dangling": ("hold", "dangling_link"), "link_loop": ("reject", "link_loop"),
        "link_to_dir": ("hold", "not_executable"),
    }
    assert set(exp) == set(by)
    for k, (v, w) in exp.items():
        assert (by[k]["verdict"], by[k]["why"]) == (v, w), (k, by[k]["verdict"], by[k]["why"])
    prev = GENESIS
    for r in rows:
        pack = bytes.fromhex(r["pack_hex"])
        assert r["prev"] == prev and r["close"] == close(r["prev"], pack, r["text"])
        assert r["close"] != close(r["prev"], b"not-trit", r["text"])
        assert all(((pack[k // 4] >> (2 * (k % 4))) & 3) in (0, 1, 2) for k in range(len(STAGES) + 1))
        assert r["rate"] == RATE and r["fire"] is False and r["live"] is False and r["exec"] is False
        assert not any(r[k] for k in FLAGS)
        prev = r["close"]
    assert "0.0.0.0" not in BITNETD_BIND and BITNETD_BIND == "127.0.0.1:8765"
    return {"selftest": "pass", "rows": len(rows), "checks": len(exp),
            "admit": sorted(k for k, r in by.items() if r["verdict"] == "admit"),
            "tip_close": rows[-1]["close"], "rate": RATE, "bind": BITNETD_BIND, **FLAGS}


def main(argv: list) -> int:
    print(json.dumps(run() if len(argv) > 1 and argv[1] == "demo" else selftest(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
