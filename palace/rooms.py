# SPDX-License-Identifier: MIT
"""rooms246 - palace rooms + SceneForge maps bench.

Cloud: test bench codifying optimized develops
of rooms in palace bounds and generative
SceneForge maps.

Palace = wing/hall/room hierarchy (memsys_palace
lineage) with hard bounds: every room rect inside
the map, min size, capacity, 1-cell wall gap,
overlap/out-of-bounds held never trimmed.
SceneForge map = seeded deterministic generation:
rooms placed by bounded attempts, L-corridors
between centers, structured box ops out (milli-mm)
for the operator Blender worker; render_claim
false, apply false, host never imports bpy.

Optimized per opt220/231, mask232, lean233,
step243: occupancy as row bitmasks (ints),
popcount areas, tuple rooms, pure step functions
place -> carve -> score -> decide -> record,
summary path no dict/pack/seal (close=None, not
a record), seal once per run, float/bool refused
in, booleans only at the record boundary.
Room vec dim64 trit from geometry buckets,
scorer 11dot-9ham gate-320 margin0 tie
photon-held, 6 planes present_mask absent null
never measured zero, magnitude milli outside,
hard split_id, Gaia I2_S 0x24 internal / MS 0x49
export-labelled, vote_mask pore candidate
deny=held not wired.

Honest bounds: codified arithmetic, synthetic
bench labelled, no accuracy/render claim, maps
are logical grids not surveyed space, custody
overlap185/split198 unchanged, weights absent
Track C, goldend slot28 consumed never forked,
registry 28/22, JuniorHome slot1. JUNIOR_SVD=0,
flags false sealed, train=false. MIT stdlib pure.
Copy anywhere:
  python3 rooms.py
  python3 -m unittest test_rooms
AS IS, not responsible.
"""
from __future__ import annotations
import hashlib, json
from collections import namedtuple
SCHEMA = "palace-rooms/1"; RECORD = "juniorllm-inference-run/1"
DIM = 64; GATE = -320; FULL = (1 << DIM) - 1
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
WINGS = ("os", "vault", "notes", "media", "cad", "stock")
FLAG_NAMES = ("actuate", "advice", "apply", "etch", "executed",
 "fetch", "laser", "mint", "ml_kem", "model_pull", "render_claim",
 "socket", "train", "ue5_launch")
Room = namedtuple("Room", "wing hall x y w h cap")
Work = namedtuple("Work", "seed gw gh rooms rows doors split_id "
 "scores best margin vote decision")
State = namedtuple("State", "prev_close step")
GENESIS = "0" * 64
# candidate knobs, labelled, never silent defaults
CAND = {"margin_thr": 40, "min_room": 3, "max_room": 12,
        "gap": 1, "attempts": 64, "cell_mm": 1000}
SEALED = {"gate": GATE, "train": False, "apply": False,
          "render_claim": False, "junior_svd": 0}

def _int(v, name):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(name + " int required")
    return v

def _lcg(seed):
    s = seed & 0xFFFFFFFF
    while True:
        s = (1664525 * s + 1013904223) & 0xFFFFFFFF
        yield s

def _rect_mask(x, w):
    return ((1 << w) - 1) << x

def room_bounds(room, gw, gh):
    """0 ok, 1 out-of-bounds, 2 undersize, 3 over-capacity-area."""
    if room.x < 1 or room.y < 1 or room.x + room.w > gw - 1 \
            or room.y + room.h > gh - 1:
        return 1
    if room.w < CAND["min_room"] or room.h < CAND["min_room"]:
        return 2
    if room.cap > room.w * room.h:
        return 3
    return 0

def step_place(seed, gw, gh, want, split_id):
    """Seeded placement; bounded attempts, held rooms counted."""
    _int(seed, "seed"); _int(gw, "gw"); _int(gh, "gh")
    _int(want, "want")
    if not (8 <= gw <= 64 and 8 <= gh <= 64 and 1 <= want <= 32):
        raise ValueError("grid/rooms out of range")
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id required")
    rng = _lcg(seed); rooms = []; rows = [0] * gh; held = 0
    for i in range(want):
        placed = 0
        for _ in range(CAND["attempts"]):
            w = CAND["min_room"] + next(rng) % 8
            h = CAND["min_room"] + next(rng) % 8
            x = 1 + next(rng) % max(1, gw - w - 1)
            y = 1 + next(rng) % max(1, gh - h - 1)
            g = CAND["gap"]
            clash = 0
            for yy in range(y - g, y + h + g):
                if 0 <= yy < gh and rows[yy] & _rect_mask(x - g, w + 2 * g):
                    clash = 1; break
            if clash:
                continue
            room = Room(WINGS[i % 6], i // 6, x, y, w, h, w * h)
            if room_bounds(room, gw, gh):
                continue
            for yy in range(y, y + h):
                rows[yy] |= _rect_mask(x, w)
            rooms.append(room); placed = 1; break
        held += 1 - placed
    return Work(seed, gw, gh, tuple(rooms), tuple(rows), (),
                split_id, (), -1, 0, 0, held)

def step_carve(work):
    """L-corridors center to center; door cells counted."""
    rows = list(work.rows); doors = []
    centers = [(r.x + r.w // 2, r.y + r.h // 2) for r in work.rooms]
    for (x0, y0), (x1, y1) in zip(centers, centers[1:]):
        x, y = x0, y0
        while x != x1:
            x += 1 if x1 > x else -1
            if not (rows[y] >> x) & 1:
                rows[y] |= 1 << x; doors.append((x, y))
        while y != y1:
            y += 1 if y1 > y else -1
            if not (rows[y] >> x) & 1:
                rows[y] |= 1 << x; doors.append((x, y))
    return work._replace(rows=tuple(rows), doors=tuple(doors))

def _room_masks(room):
    """dim64 trit vec from geometry buckets -> pos/neg masks."""
    feats = [room.x, room.y, room.w, room.h, room.cap,
             room.w * room.h, room.hall, WINGS.index(room.wing)]
    pos = neg = 0
    for j in range(DIM):
        v = feats[j % 8] * (j // 8 + 1) - 16
        if v > 4:
            pos |= 1 << j
        elif v < -4:
            neg |= 1 << j
    return pos, neg

def _score(qp, qn, rp, rn):
    a = ((qp & rp) | (qn & rn)).bit_count()
    o = ((qp & rn) | (qn & rp)).bit_count()
    z = ((qp | qn) ^ (rp | rn)).bit_count()
    return 11 * a - 29 * o - 9 * z

def step_score(work, query):
    qp, qn = query
    if qp & qn or (qp | qn) & ~FULL:
        raise ValueError("query masks")
    scores = tuple(_score(qp, qn, *_room_masks(r))
                   for r in work.rooms)
    if not scores:
        return work._replace(scores=(), best=-1, margin=0)
    best = max(range(len(scores)), key=lambda i: scores[i])
    rest = [s for i, s in enumerate(scores) if i != best]
    margin = scores[best] - (max(rest) if rest else GATE)
    return work._replace(scores=scores, best=best, margin=margin)

def step_decide(work):
    """vote_mask pore candidate; decision int code."""
    vote = 0
    vote |= 1 if work.rooms else 0
    vote |= 2 if work.best >= 0 and work.scores[work.best] > GATE else 0
    vote |= 4 if work.margin >= CAND["margin_thr"] else 0
    vote |= 8 if len(work.rooms) >= 3 else 0
    vote |= 16 if work.doors or len(work.rooms) < 2 else 0
    vote |= 32 if all(not room_bounds(r, work.gw, work.gh)
                       for r in work.rooms) else 0
    if work.best < 0:
        code = 3  # held: nothing placed
    elif work.scores[work.best] == GATE or work.margin == 0:
        code = 1  # photon: tie held
    elif vote == 63:
        code = 0  # etched
    elif work.scores[work.best] > GATE:
        code = 3  # held: pore deny
    else:
        code = 2  # passed
    return work._replace(vote=vote, decision=code)

DECISIONS = ("etched", "photon", "passed", "held")

def _present(work):
    m = 0
    for r in work.rooms:
        m |= 1 << WINGS.index(r.wing)
    return m

def scene_ops(work):
    """Structured SceneForge box ops, milli-mm, emit only."""
    c = CAND["cell_mm"]
    return tuple(
        {"op": "box", "wing": r.wing, "hall": r.hall,
         "x_mm": r.x * c, "y_mm": r.y * c, "z_mm": 0,
         "dx_mm": r.w * c, "dy_mm": r.h * c, "dz_mm": 3000}
        for r in work.rooms)

def _pack_gaia(pos, neg):
    out = bytearray()
    for k in range(16):
        b = 0
        for t in range(4):
            j = 4 * k + t
            code = 1 if (pos >> j) & 1 else (2 if (neg >> j) & 1 else 0)
            b |= code << (2 * t)
        out.append(b)
    return bytes(out).hex()

def _seal(body):
    raw = json.dumps(body, sort_keys=True,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def summary(seed, gw, gh, want, split_id, query):
    """Steps only; close=None, not a record."""
    w = step_decide(step_score(step_carve(
        step_place(seed, gw, gh, want, split_id)), query))
    area = sum(r.bit_count() for r in w.rows)
    return {"schema": SCHEMA, "close": None, "rooms": len(w.rooms),
            "held_rooms": want - len(w.rooms),
            "floor_cells": area, "doors": len(w.doors),
            "best": w.best, "margin": w.margin, "vote_mask": w.vote,
            "decision": DECISIONS[w.decision],
            "present_mask": _present(w)}

def record(seed, gw, gh, want, split_id, query, state=None):
    w = step_decide(step_score(step_carve(
        step_place(seed, gw, gh, want, split_id)), query))
    st = state or State(GENESIS, 0)
    pos, neg = _room_masks(w.rooms[w.best]) if w.best >= 0 else (0, 0)
    body = {"record": RECORD, "schema": SCHEMA, "seed": seed,
            "grid": [gw, gh], "split_id": split_id,
            "rooms": [list(r) for r in w.rooms],
            "doors": len(w.doors),
            "floor_cells": sum(r.bit_count() for r in w.rows),
            "plane": w.rooms[w.best].wing if w.best >= 0 else None,
            "present_mask": _present(w),
            "pos_mask": pos, "neg_mask": neg,
            "packed_gaia": _pack_gaia(pos, neg),
            "scores": list(w.scores), "best": w.best,
            "margin": w.margin, "vote_mask": w.vote,
            "decision": DECISIONS[w.decision],
            "ops": list(scene_ops(w)),
            "prev_close": st.prev_close, "step": st.step,
            "flags": {k: False for k in FLAG_NAMES},
            "junior_svd": 0, "weights_absent": True,
            "candidate": dict(CAND)}
    body["close_256"] = _seal(body)
    body["close"] = body["close_256"][:16]
    return body, State(body["close_256"], st.step + 1)

def verify(body):
    b = dict(body); close = b.pop("close"); c256 = b.pop("close_256")
    return _seal(b) == c256 and close == c256[:16]

def bench(n=400):
    counts = [0, 0, 0, 0]; rooms = doors = floor = 0
    digests = []
    for i in range(n):
        q = _room_masks(Room(WINGS[i % 6], 0, 14, 9, 6, 6, 36))
        s = summary(1000 + i, 32, 24, 8, "bench246", q)
        counts[DECISIONS.index(s["decision"])] += 1
        rooms += s["rooms"]; doors += s["doors"]
        floor += s["floor_cells"]
        digests.append(s["decision"] + str(s["rooms"]))
    close = _seal({"n": n, "counts": counts, "rooms": rooms,
                   "doors": doors, "floor": floor,
                   "d": digests})[:16]
    return {"n": n, "etched": counts[0], "photon": counts[1],
            "passed": counts[2], "held": counts[3],
            "rooms": rooms, "doors": doors, "floor_cells": floor,
            "denominator": n, "close": close, "synthetic": True}

if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
