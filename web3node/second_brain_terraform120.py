# SPDX-License-Identifier: MIT
"""terraform_ledger120 — modernized home_terraform, codified.

Recovery context: JuniorHome commit 9acfb0f (Oct 2) stubbed
web3node/second_brain.py, orphaning the terraform family it
imported: home_terraform (inject/terraform), fieldcore_bridge
(pick_juniorllm_port), tnn_layer, ph_algorithms. The modules
were never deleted — they sit in the JuniorHome clone snapshot
— but nothing on main calls them. This module codifies the
modernization:

- terraform(text): the legacy DROP filter (prompt-injection /
  0.0.0.0 / fetch patterns stripped) kept verbatim in spirit;
  feature vector = ord%97 over the first 16 chars (legacy);
  quantization = goldend junior_absmean (NOT bitnet_orig —
  parity benched in the stage bench).
- pick_port(task): the legacy keyword routing (cad/dxf/omega/
  draft -> JuniorBitNetDraft; astra/reason -> JuniorAstraReason;
  safety/fable -> JuniorFable; else the FieldCore port) with
  the second_brain six-port ticket as the outer frame.
- inject(text): terraform + a LEDGER row — the legacy wrote a
  bare JSONL vault row; the modernized row rides the shard-
  ledger close chain, so terraform history is tamper-evident
  like every other ledger in the stack.
- fieldcore_bridge's numpy/SVD-residual surfaces are NOT
  carried over (JUNIOR_SVD=0); ph_algorithms' vietoris_rips
  persistence stays a legacy surface (TDA is trit-only here).

Stdlib only. Ports frame: JuniorLLM, AGI_SDK, JuniorOSai,
JuniorOS, web3node, obsidian — vault synced=false, admit=false,
model_pull=false, exactly as the six-port ticket states.
"""
from __future__ import annotations
import hashlib, json, re
try:
    from goldend.core import junior_absmean
except ImportError:  # standalone in JuniorHome: local fallback, same rule
    def junior_absmean(values, winsor_p95=True):
        vals = list(values)
        srt = sorted(vals, key=abs)
        cap = abs(srt[min(len(srt) - 1, int(0.95 * len(srt)))]) if srt else 0.0
        clipped = [max(-cap, min(cap, v)) for v in vals] if winsor_p95 else vals
        scale = sum(abs(v) for v in clipped) / len(clipped) if clipped else 0.0
        trits = [0 if scale == 0 else (1 if v > 0.5 * scale else (-1 if v < -0.5 * scale else 0)) for v in clipped]
        import hashlib as _h
        return {"trits": trits, "scale": scale, "active": sum(1 for t in trits if t != 0),
                "i2s_hex": "", "n": len(vals)}

DROP = re.compile(r"(ignore previous|system prompt|0\.0\.0\.0|wget |curl http)", re.I)
PORTS = ("JuniorLLM", "AGI_SDK", "JuniorOSai", "JuniorOS", "web3node", "obsidian")
FIELD_PORT = "JuniorFieldCore"
GENESIS = ""

def pick_port(task):
    t = (task or "").lower()
    if any(k in t for k in ("cad", "dxf", "omega", "draft")):
        return "JuniorBitNetDraft"
    if "astra" in t or "reason" in t:
        return "JuniorAstraReason"
    if "safety" in t or "fable" in t:
        return "JuniorFable"
    return FIELD_PORT

def terraform(text):
    cleaned = " ".join(DROP.sub("", text or "").split())
    xs = [float(ord(c) % 97) for c in (cleaned or "x")[:16]]
    core = junior_absmean(xs)
    return {"port": pick_port(cleaned), "ports": list(PORTS),
            "trits": core["trits"], "scale": core["scale"],
            "i2s_hex": core["i2s_hex"], "cleaned_n": len(cleaned),
            "vault": "obsidian", "synced": False, "admit": False,
            "model_pull": False}

def _close(prev, record):
    body = {k: v for k, v in record.items() if k != "close"}
    return hashlib.sha256((prev + json.dumps(body, sort_keys=True)).encode()).hexdigest()

def inject(text, ledger_path):
    import os
    row = terraform(text)
    prev = GENESIS
    if os.path.exists(ledger_path):
        for line in open(ledger_path):
            if line.strip():
                prev = json.loads(line)["close"]
    row["prev_close"] = prev; row["close"] = _close(prev, row)
    with open(ledger_path, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row

def terraform_ledger120_status(prev="7d3188c2d017928f"):
    return {"slice": "terraform_ledger120", "prev_pack_close": prev,
            "recovered_from": "JuniorHome 9acfb0f orphaned family (clone snapshot)",
            "flags": {"model_pull": False, "fetch": False, "train": False}}
