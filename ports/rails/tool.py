# SPDX-License-Identifier: MIT
"""tool247 - rails research tooling, architecture aligned.

Cloud: enhance rails research suite tooling
aligning architecture. Short name.

Rails163 planned board links (bool votes, no
research packet). This is the research-suite
tool layer beside it, standalone, no sibling
import: tool catalog (plugin192 shape), plan
validation, conflict + watt budget, trit dim64
packet per link, mask scorer, pore vote_mask,
step functions, protect scan, desktop telemetry,
close-linked record. Planner only: nothing
opens a device, wiring not recorded as done,
wired=false actuate=false sealed.

Architecture: MCE strand-qualified only
(mce:temporals timing, mce:actives state, bare
mce refused); 6 rails x 6 planes
os/vault/notes/media/cad/stock present_mask
absent null never measured zero; magnitude
milli outside, hard split_id; scorer 11dot-9ham
gate-320 margin0 tie photon-held; Gaia I2_S
0x24 internal / MS 0x49 export-labelled;
junior_absmean per-channel Winsor-P95 strict
deadband; uint64 pos/neg masks popcount, bools
only at record boundary, float/bool refused in;
prepare/batch/summary (close=None, not a
record), seal once per run; probe skip_absent,
native only after bit-exact parity; goldend
slot28 consumed never forked, registry 28/22,
JuniorHome slot1, JUNIOR_SVD=0, train=false,
weights absent Track C. MIT stdlib pure no I/O.
Copy anywhere:
  python3 tool.py
  python3 -m unittest test_tool
AS IS, not responsible. Verify independently;
if unsure, do not wire or run hardware.
"""
from __future__ import annotations
import hashlib, json
from collections import namedtuple
SCHEMA = "rails-tool/1"; RECORD = "juniorllm-inference-run/1"
DIM = 64; GATE = -320; FULL = (1 << DIM) - 1
ENVELOPE_MW = 45000; RATE_MILLI = 50
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
STRANDS = ("temporals", "actives")
FLAG_NAMES = ("actuate", "advice", "executed", "fetch", "mint",
 "ml_kem", "model_pull", "socket", "train", "ue5_launch", "wired")
# rail -> strand, wires, gnd required, plane (labelled mapping)
RAILS = {
 "gpio": ("actives", 1, 1, "os"),
 "i2c": ("temporals", 2, 1, "vault"),
 "spi": ("temporals", 4, 1, "notes"),
 "uart": ("temporals", 2, 1, "media"),
 "pwm": ("temporals", 1, 1, "cad"),
 "usbc": ("actives", 2, 0, "stock"),
}
RAIL_ORDER = tuple(RAILS)
# recorded inventory rails163; wiring not recorded
BOARDS = {  # logic_mv, gpio, pwm ch
 "pi5": (3300, 28, 2), "pico": (3300, 26, 16),
 "zero2w": (3300, 28, 2), "esp32": (3300, 30, 16),
 "atmega32u4": (5000, 20, 7), "teensy41": (3300, 42, 35),
}
BOARD_ORDER = tuple(BOARDS)
PD_MV = (5000, 9000, 15000, 20000)
ALLOWED = ("audit", "describe", "export_local", "paper", "plan",
           "probe", "receipt", "score", "sim")
HELD = ("actuate", "advice", "bind_public", "delete", "docker_sock",
 "executed", "fetch", "flash", "open_device", "socket", "train",
 "wired", "write")
PERSONAL = ("address", "driver", "email", "name", "owner",
            "phone", "plate", "vin")
CAND = {"margin_thr": 40, "watt_warn_mw": 40000}
SEALED = {"gate": GATE, "train": False, "actuate": False,
          "wired": False, "junior_svd": 0, "envelope_mw": ENVELOPE_MW}
Link = namedtuple("Link", "board rail strand peer_mv gnd shift "
                  "ident watts_mw value_milli")
Work = namedtuple("Work", "links packets scores best margin "
                  "conflicts watts vote decision split_id")
State = namedtuple("State", "prev_close step")
GENESIS = "0" * 64

def _int(v, name, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(name + " int required")
    if lo is not None and v < lo: raise ValueError(name + " low")
    if hi is not None and v > hi: raise ValueError(name + " high")
    return v

def _name(v, table, what):
    if not isinstance(v, str) or v not in table:
        raise ValueError("unknown " + what)
    return v

def strand(name):
    if not isinstance(name, str): raise ValueError("strand str")
    n = name.strip().lower()
    if n == "mce":
        raise ValueError("bare MCE refused: qualify temporals|actives")
    if n.startswith("mce:"): n = n[4:]
    if n not in STRANDS: raise ValueError("unknown MCE strand")
    return n

def variables(over=None):
    v = dict(CAND)
    for k, val in (over or {}).items():
        if k in SEALED: raise ValueError("sealed " + k)
        if k not in CAND: raise ValueError("unknown var " + k)
        v[k] = _int(val, k, 0, 10 ** 9)
    return v

def describe(rail=None):
    """Tool catalog, plugin192 shape. Read-only descriptors."""
    names = RAIL_ORDER if rail is None else (_name(rail, RAILS, "rail"),)
    out = []
    for r in names:
        s, wires, gnd, plane = RAILS[r]
        out.append({"tool": "rails." + r, "rail": r,
         "strand": "mce:" + s, "plane": plane, "wires": wires,
         "gnd_required": bool(gnd), "license": "MIT",
         "inputs": ["board", "peer_mv", "ident", "watts_mw",
                    "value_milli", "split_id"],
         "outputs": ["packet", "score", "vote_mask", "record"],
         "probe": "skip_absent", "parity_required": True,
         "flags": {k: False for k in FLAG_NAMES}})
    return out

def probe(name):
    """Crash-safe: never imports, never opens a device."""
    if not isinstance(name, str) or not name:
        raise ValueError("probe name")
    return {"probe": name, "state": "skip_absent",
            "parity_required": True, "opened": False,
            "hardware_present": False}

def protect(action, payload=None):
    """protect245 shape: held actions, personal keys held."""
    if not isinstance(action, str): raise ValueError("action str")
    a = action.strip().lower()
    hits = []
    if isinstance(payload, dict):
        hits = sorted(k for k in payload
                      if str(k).lower() in PERSONAL)
    if hits: return {"action": a, "class": "held",
                     "reason": "personal_key", "hits": hits}
    if a in HELD: return {"action": a, "class": "held",
                          "reason": "sealed", "hits": []}
    if a in ALLOWED: return {"action": a, "class": "etched",
                             "reason": "read_only", "hits": []}
    return {"action": a, "class": "photon",
            "reason": "unknown_action", "hits": []}

def link(raw):
    """Validate one link dict -> Link tuple. Ints only."""
    if not isinstance(raw, dict): raise ValueError("link dict")
    bad = sorted(k for k in raw if str(k).lower() in PERSONAL)
    if bad: raise ValueError("personal key refused")
    board = _name(raw.get("board"), BOARDS, "board")
    rail = _name(raw.get("rail"), RAILS, "rail")
    st = strand(raw.get("strand", ""))
    peer = _int(raw.get("peer_mv", BOARDS[board][0]), "peer_mv",
                0, 24000)
    if rail == "usbc" and peer not in PD_MV:
        raise ValueError("usbc peer_mv PD step required")
    return Link(board, rail, st, peer,
        _int(raw.get("gnd", 0), "gnd", 0, 1),
        _int(raw.get("shift", 0), "shift", 0, 1),
        _int(raw.get("ident", 0), "ident", 0, 10 ** 6),
        _int(raw.get("watts_mw", 0), "watts_mw", 0, 10 ** 6),
        _int(raw.get("value_milli", 0), "value_milli",
             -10 ** 6, 10 ** 6))

def quantize(series):
    """junior_absmean Winsor-P95, strict deadband -> masks,gamma."""
    vals = [_int(v, "milli") for v in series]
    if len(vals) != DIM: raise ValueError("dim64 required")
    cap = sorted(abs(v) for v in vals)[(95 * DIM) // 100 - 1]
    capped = [max(-cap, min(cap, v)) for v in vals]
    total = sum(abs(v) for v in capped)
    pos = neg = 0
    for j, v in enumerate(capped):
        if total and 2 * abs(v) * DIM > total:
            if v > 0: pos |= 1 << j
            elif v < 0: neg |= 1 << j
    return pos, neg, (total * 1000 // DIM if DIM else 0)

def packet(lk):
    """Deterministic milli series from link codes -> trit packet."""
    a = (BOARD_ORDER.index(lk.board) + 1) * 131 \
        + (RAIL_ORDER.index(lk.rail) + 1) * 17
    b = lk.peer_mv // 100 + lk.ident * 7 + lk.watts_mw // 1000
    series = [(((j + 1) * a + b + lk.value_milli) % 2000) - 1000
              for j in range(DIM)]
    pos, neg, gamma = quantize(series)
    return pos, neg, gamma

def score(qpos, qneg, pos, neg):
    """11dot-9ham via masks: 11A-29O-9Z, Z one-zero only."""
    agree = ((qpos & pos) | (qneg & neg)).bit_count()
    oppose = ((qpos & neg) | (qneg & pos)).bit_count()
    one_zero = DIM - agree - oppose - \
        ((FULL ^ qpos ^ qneg) & (FULL ^ pos ^ neg)).bit_count()
    return 11 * agree - 29 * oppose - 9 * one_zero

def pack(pos, neg, ms=False):
    """Gaia I2_S 0x24 internal; ms=True MS 0x49 export-labelled."""
    out = bytearray()
    for base in range(0, DIM, 4):
        byte = 0
        for k in range(4):
            j = base + k
            t = 1 if pos >> j & 1 else (-1 if neg >> j & 1 else 0)
            code = ({0: 1, 1: 2, -1: 0} if ms
                    else {0: 0, 1: 1, -1: 2})[t]
            byte |= code << (2 * k)
        out.append(byte)
    return bytes(out).hex()

def conflicts(links):
    seen, out = {}, []
    for i, lk in enumerate(links):
        if lk.rail == "usbc": continue
        key = (lk.board, lk.rail, lk.ident)
        if key in seen: out.append([seen[key], i, lk.rail])
        else: seen[key] = i
    return out

def prepare(raw_links, split_id, query=None):
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id hard required")
    links = tuple(link(r) for r in raw_links)
    if not links: raise ValueError("links required")
    packets = tuple(packet(lk) for lk in links)
    if query is None:
        qpos, qneg = packets[0][0], packets[0][1]
    else:
        qpos, qneg = query
        _int(qpos, "qpos", 0, FULL); _int(qneg, "qneg", 0, FULL)
        if qpos & qneg: raise ValueError("query masks overlap")
    scores = tuple(score(qpos, qneg, p[0], p[1]) for p in packets)
    return links, packets, scores, split_id

def step_ingest(raw_links, split_id, query=None):
    links, packets, scores, sid = prepare(raw_links, split_id, query)
    return Work(links, packets, scores, -1, 0, (), 0, 0, "open", sid)

def step_score(w):
    order = sorted(range(len(w.scores)),
                   key=lambda i: (-w.scores[i], i))
    best = order[0]
    margin = w.scores[best] - w.scores[order[1]] \
        if len(order) > 1 else w.scores[best] - GATE
    return w._replace(best=best, margin=margin)

def step_pore(w):
    conf = tuple(conflicts(w.links))
    watts = sum(lk.watts_mw for lk in w.links)
    vote = 0
    vote |= 1 << 0  # boards/rails known (validated)
    if all(lk.strand == RAILS[lk.rail][0] for lk in w.links):
        vote |= 1 << 1
    if all(lk.shift or lk.peer_mv <= BOARDS[lk.board][0]
           or lk.rail == "usbc" for lk in w.links):
        vote |= 1 << 2
    if all(not RAILS[lk.rail][2] or lk.gnd for lk in w.links):
        vote |= 1 << 3
    if watts <= ENVELOPE_MW: vote |= 1 << 4
    if not conf: vote |= 1 << 5
    return w._replace(conflicts=conf, watts=watts, vote=vote)

def step_decide(w, over=None):
    v = variables(over)
    if w.vote != 63: d = "held"
    elif w.scores[w.best] < GATE: d = "passed"
    elif w.margin == 0 or w.watts > v["watt_warn_mw"]: d = "photon"
    elif w.margin < v["margin_thr"]: d = "photon"
    else: d = "etched"
    return w._replace(decision=d)

def _seal(body):
    raw = json.dumps(body, sort_keys=True,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def step_record(w, state=None):
    st = state or State(GENESIS, 0)
    lk = w.links[w.best]; pos, neg, gamma = w.packets[w.best]
    present = 0
    for x in w.links:
        present |= 1 << PLANES.index(RAILS[x.rail][3])
    body = {"schema": RECORD, "source": SCHEMA,
     "plane": RAILS[lk.rail][3], "present_mask": present,
     "board": lk.board, "rail": lk.rail,
     "strand": "mce:" + lk.strand, "split_id": w.split_id,
     "packed_i2s": pack(pos, neg), "packed_ms_export": pack(pos, neg, True),
     "pos_mask": pos, "neg_mask": neg, "gamma_milli": gamma,
     "scores": list(w.scores), "best": w.best, "margin": w.margin,
     "conflicts": [list(c) for c in w.conflicts],
     "watts_mw": w.watts, "envelope_mw": ENVELOPE_MW,
     "vote_mask": w.vote, "decision": w.decision,
     "gate": GATE, "float_bytes": 0,
     "trit_bytes": len(w.links) * 16,
     "weights_absent": True, "prev_close": st.prev_close,
     "step": st.step, "flags": {k: False for k in FLAG_NAMES},
     "junior_svd": 0}
    close = _seal(body)
    rec = dict(body, close=close, close_256=close,
               close_formula_id="sha256(canon-json-sort-keys)/1")
    return rec, State(close, st.step + 1)

def run(raw_links, split_id, query=None, over=None, state=None):
    w = step_decide(step_pore(step_score(
        step_ingest(raw_links, split_id, query))), over)
    return step_record(w, state)

def summary(raw_links, split_id, query=None, over=None):
    """Screening path: no dict record, no seal. Not a record."""
    w = step_decide(step_pore(step_score(
        step_ingest(raw_links, split_id, query))), over)
    return {"decision": w.decision, "best": w.best,
            "margin": w.margin, "vote_mask": w.vote,
            "watts_mw": w.watts, "conflicts": len(w.conflicts),
            "close": None, "record": False}

def batch(plans, split_id, over=None):
    return [summary(p, split_id, over=over) for p in plans]

def verify(rec):
    body = {k: v for k, v in rec.items()
            if k not in ("close", "close_256", "close_formula_id")}
    return _seal(body) == rec.get("close") == rec.get("close_256")

def telemetry(rec):
    """desktop216 one-tab row."""
    return {"tab": "rails", "rail": rec["rail"],
     "strand": rec["strand"], "plane": rec["plane"],
     "present_mask": rec["present_mask"],
     "decision": rec["decision"], "vote_mask": rec["vote_mask"],
     "watts_mw": rec["watts_mw"], "float_bytes": 0,
     "trit_bytes": rec["trit_bytes"], "weights_absent": True,
     "train": False, "junior_svd": 0}

def _lcg(seed):
    s = seed & 0xFFFFFFFF
    while True:
        s = (1664525 * s + 1013904223) & 0xFFFFFFFF
        yield s

def bench(n=400, seed=247):
    _int(n, "n", 1, 100000)
    g = _lcg(seed); counts = {"etched": 0, "photon": 0,
                              "passed": 0, "held": 0}
    conf = watts = 0; state = State(GENESIS, 0)
    for i in range(n):
        links = []
        for k in range(1 + next(g) % 4):
            rail = RAIL_ORDER[next(g) % 6]
            board = BOARD_ORDER[next(g) % 6]
            links.append({"board": board, "rail": rail,
             "strand": "mce:" + RAILS[rail][0],
             "peer_mv": 5000 if rail == "usbc"
                        else BOARDS[board][0],
             "gnd": 1, "shift": 0,
             "ident": next(g) % 3,
             "watts_mw": next(g) % 9000,
             "value_milli": next(g) % 2000 - 1000})
        rec, state = run(links, "bench247", state=state)
        counts[rec["decision"]] += 1
        conf += len(rec["conflicts"]); watts += rec["watts_mw"]
    return {"n": n, "denominator": n, **counts,
            "conflicts": conf, "watts_mw": watts,
            "close": state.prev_close[:16],
            "synthetic": True, "weights_absent": True}

if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
