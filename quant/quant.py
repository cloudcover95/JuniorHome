# SPDX-License-Identifier: MIT
"""quant-ledger/1: protocol-aligned quant ledger, three repos.

JuniorHome slot1 hub, BitNet-mlx slot2 ternary compute, JuniorAGI_SDK
slot16 composition (+ AGI_SDK slot15 legacy). Goldend slot28 protocol
consumed, never forked; registry 28 slots / 22 pin:live. One record
shape so a quant row ledgered in any repo verifies in the others:
same dial (dials197/tech199), same close formula, same denominators.

Canonical quant: junior_absmean per-channel, Winsor-P95 cap, strict
deadband 2*|v|*n > sum(capped|v|) in integer milli (guard200; tie
-> 0, float refused at the boundary, gamma milli outside the trit
vec). Deviations labelled, never default: gamma per_tensor,
stock_bitnet (no Winsor), embed f16 (float tail), zero-guard != 1e-12.
Embed tied|ternary float_bytes=0; f16 tail counted, never hidden.
Promotion acc-gated vs majority (dim64 run001 collapse lesson):
loss improves AND acc beats majority AND acc within 10 milli of best;
best_epoch curve carried, final epoch never promoted on loss alone.
Custody: split_id hard, template_overlap==0, source share <= 500
milli; overlap185/split198 stand, heldout not unseen, no accuracy
claim from synthetic. Plane identity + present_mask (plane217/
align218): absent plane null, never a measured zero row. Scorer
11*dot-9*ham gate-320, tie photon-held. Gaia I2_S internal 0x24,
MS 0x49 export-only. Close-linked records (mem_ledger_array naming),
close256-v1: sha256(prev_bytes + canonical json, ints only).

Stdlib only, pure, no I/O, no socket/download/Docker default,
loopback/stdio. JUNIOR_SVD=0, flags false sealed incl. train,
weights absent Track C, goldend bench not trained/future-proof.
MIT vendored, Apache/noncommercial culled, GPL operator separate.
Native only after bit-exact parity + probe; absent = skip_absent.
Compliance not-responsible; descriptive/paper only.
"""
import hashlib
import json

SCHEMA = "quant-ledger/1"
DIM = 64
GATE = -320
HORIZON_MZ = 2000
RATE_MILLI = 50
PLANES = ("os", "vault", "notes", "media", "cad", "stock")
REPOS = {"juniorhome": 1, "bitnet_mlx": 2, "agi_sdk": 15,
         "junioragi_sdk": 16}
FLAGS = {"mint": False, "socket": False, "fetch": False,
         "model_pull": False, "ue5_launch": False, "ml_kem": False,
         "train": False, "advice": False, "executed": False,
         "actuate": False, "etch": False, "laser": False}
DIAL = {"embed_mode": "tied", "gamma_scope": "per_channel",
        "quant_mode": "junior", "deadband_milli": 500,
        "zero_guard": "1e-12", "template_overlap": 0,
        "max_source_share_milli": 500, "ece_bps_max": 1000,
        "scored_min": 100, "close_formula_id": "close256-v1"}
EMBED_MODES = ("tied", "ternary", "f16")
BASELINES = ("majority", "unigram", "persistence", "template_copy")


def _int(v, name):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(name)
    return v


def _seal(prev_hex, body):
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(bytes.fromhex(prev_hex) + raw.encode()).hexdigest()
    return h[:16], h


def check_dial(dial, split_id):
    """dials197 quant dial. Unknown key raises; deviation labelled."""
    if not isinstance(split_id, str) or not split_id:
        raise ValueError("split_id hard")
    unknown = set(dial) - set(DIAL)
    if unknown:
        raise ValueError("unknown dial key")
    d = dict(DIAL, **dial)
    if d["embed_mode"] not in EMBED_MODES:
        raise ValueError("embed_mode")
    if d["gamma_scope"] not in ("per_channel", "per_tensor"):
        raise ValueError("gamma_scope")
    if d["quant_mode"] not in ("junior", "stock_bitnet"):
        raise ValueError("quant_mode")
    if d["template_overlap"] != 0:
        raise ValueError("template_overlap==0")
    if not 0 < _int(d["max_source_share_milli"], "share") <= 500:
        raise ValueError("max_source_share_milli<=500")
    if d["close_formula_id"] != "close256-v1":
        raise ValueError("close_formula_id")
    dev = []
    if d["gamma_scope"] != "per_channel":
        dev.append("gamma_per_tensor")
    if d["quant_mode"] != "junior":
        dev.append("stock_bitnet_no_winsor")
    if d["embed_mode"] == "f16":
        dev.append("float_embedding_tail")
    if str(d["zero_guard"]) != "1e-12":
        dev.append("zero_guard_deviation")
    return d, dev


def quantize_row(vals_milli, quant_mode="junior"):
    """Integer junior_absmean: Winsor-P95 cap, gamma = mean capped
    |v|, strict > gamma/2 deadband exact: 2*|v|*n > sum(capped)."""
    vals = [_int(v, "milli") for v in vals_milli]
    if not vals:
        raise ValueError("row")
    if quant_mode == "junior":
        cap = sorted(abs(v) for v in vals)[int((len(vals) - 1) * 0.95)]
        capped = [max(-cap, min(cap, v)) for v in vals]
    elif quant_mode == "stock_bitnet":
        capped = vals
    else:
        raise ValueError("quant_mode")
    total = sum(abs(v) for v in capped)
    n = len(vals)
    if total == 0:
        return (0,) * n, 0
    vec = tuple(1 if 2 * v * n > total else -1 if -2 * v * n > total
                else 0 for v in capped)
    return vec, total // n


def masks(vec):
    pos = neg = 0
    for j, t in enumerate(vec):
        if t == 1:
            pos |= 1 << j
        elif t == -1:
            neg |= 1 << j
    return pos, neg


def pack_gaia(vec, ms=False):
    code = {0: 0, 1: 1, -1: 2} if not ms else {-1: 0, 0: 1, 1: 2}
    out = bytearray()
    for i in range(0, len(vec), 4):
        byte = 0
        for k, t in enumerate(vec[i:i + 4]):
            byte |= code[t] << (2 * k)
        out.append(byte)
    return bytes(out)


def embed_bytes(vocab, dim, mode):
    _int(vocab, "vocab"); _int(dim, "dim")
    if vocab <= 0 or dim <= 0 or mode not in EMBED_MODES:
        raise ValueError("embed")
    trit = (vocab * dim + 3) // 4
    if mode == "f16":
        return {"float_bytes": vocab * dim * 2, "trit_bytes": 0}
    return {"float_bytes": 0, "trit_bytes": trit}


def promote(loss_milli, acc_milli, best_loss_milli, best_acc_milli,
            majority_acc_milli):
    terms = {"loss_improves": loss_milli < best_loss_milli,
             "beats_majority": acc_milli > majority_acc_milli,
             "acc_near_best": acc_milli >= best_acc_milli - 10}
    return {"promoted": all(terms.values()), "terms": terms,
            "failing": [k for k, v in terms.items() if not v]}


def score_masks(pa, na, pb, nb):
    agree = (pa & pb) | (na & nb)
    oppose = (pa & nb) | (na & pb)
    one_zero = (pa | na) ^ (pb | nb)
    return (11 * agree.bit_count() - 29 * oppose.bit_count()
            - 9 * one_zero.bit_count())


def classify(s):
    return "etched" if s > GATE else "photon" if s == GATE else "passed"


def record(repo, plane, vals_milli, split_id, prev_close_256,
           dial=None, vocab=259, epoch=None, ref_vec=None):
    """One close-linked quant ledger record. epoch (optional dict of
    milli ints: epoch/loss/acc/best_loss/best_acc/majority_acc)
    carries acc-gated promotion; ref_vec scores gate-320 class."""
    if repo not in REPOS or plane not in PLANES:
        raise ValueError("repo/plane")
    if len(prev_close_256) != 64:
        raise ValueError("prev_close_256")
    d, dev = check_dial(dial or {}, split_id)
    vec, gamma = quantize_row(vals_milli, d["quant_mode"])
    if len(vec) != DIM:
        raise ValueError("dim64 row")
    pos, neg = masks(vec)
    zero = DIM - pos.bit_count() - neg.bit_count()
    body = {"schema": SCHEMA, "repo": repo, "slot": REPOS[repo],
            "plane": plane, "split_id": split_id, "dial": d,
            "deviations": dev, "gaia_hex": pack_gaia(vec).hex(),
            "pos": pos, "neg": neg, "gamma_milli": gamma,
            "pos_count": pos.bit_count(), "neg_count": neg.bit_count(),
            "zero_count": zero, "zero_milli": zero * 1000 // DIM,
            "packed_bytes": DIM // 4,
            "embed": embed_bytes(vocab, DIM, d["embed_mode"]),
            "gate": GATE, "horizon_mz": HORIZON_MZ,
            "rate_milli": RATE_MILLI, "prev": prev_close_256,
            "flags": dict(FLAGS), "junior_svd": 0,
            "weights_absent": True, "train": False}
    if epoch is not None:
        keys = ("epoch", "loss_milli", "acc_milli", "best_loss_milli",
                "best_acc_milli", "majority_acc_milli")
        ep = {k: _int(epoch[k], k) for k in keys}
        ep["promotion"] = promote(ep["loss_milli"], ep["acc_milli"],
                                  ep["best_loss_milli"],
                                  ep["best_acc_milli"],
                                  ep["majority_acc_milli"])
        body["epoch"] = ep
    if ref_vec is not None:
        rp, rn = masks(tuple(ref_vec))
        s = score_masks(pos, neg, rp, rn)
        body["score"] = s
        body["class"] = classify(s)
    body["close"], body["close_256"] = _seal(
        prev_close_256, {k: v for k, v in body.items() if k != "flags"})
    return body


def verify(records):
    """Chain verify: prev links + close recompute, denominators
    honest (scored classes only; unscored counted, never dropped)."""
    counts = {"etched": 0, "photon": 0, "passed": 0, "unscored": 0,
              "promoted": 0, "epochs": 0}
    prev = None
    for r in records:
        if prev is not None and r["prev"] != prev:
            raise ValueError("prev link")
        body = {k: v for k, v in r.items()
                if k not in ("flags", "close", "close_256")}
        close, close_256 = _seal(r["prev"], body)
        if close != r["close"] or close_256 != r["close_256"]:
            raise ValueError("close recompute")
        counts[r.get("class", "unscored")] += 1
        if "epoch" in r:
            counts["epochs"] += 1
            counts["promoted"] += bool(r["epoch"]["promotion"]["promoted"])
        prev = r["close_256"]
    counts["records"] = len(records)
    counts["tip"] = prev
    return counts


def align(records):
    """Cross-repo alignment: same split/dial/deviations/close formula
    across home/bitnet/agi, else divergence named, never flipped."""
    if not records:
        raise ValueError("records")
    first = records[0]
    div = []
    for r in records[1:]:
        for k in ("split_id", "dial", "deviations"):
            if r[k] != first[k]:
                div.append("%s:%s" % (r["repo"], k))
    return {"aligned": not div, "divergences": div,
            "repos": sorted({r["repo"] for r in records}),
            "split_id": first["split_id"],
            "close_formula_id": first["dial"]["close_formula_id"],
            "deviations": first["deviations"], "train": False}


def telemetry(rec, active_pin):
    """desktop216 one-tab row from a ledger record, read-only."""
    return {"repo": rec["repo"], "slot": rec["slot"],
            "plane": rec["plane"], "dim": DIM,
            "zero_milli": rec["zero_milli"],
            "packed_bytes": rec["packed_bytes"],
            "float_bytes": rec["embed"]["float_bytes"],
            "trit_bytes": rec["embed"]["trit_bytes"],
            "active_pin": active_pin,
            "close_formula_id": rec["dial"]["close_formula_id"],
            "close": rec["close"], "weights_absent": True,
            "junior_svd": 0, "train": False, "read_only": True}


ROADMAP = (
    ("quant_land", "all", "this module live x3, tests green"),
    ("ledger_wire", "all", "record() in quantize/router paths"),
    ("dial_check", "all", "scheduler dials197 vs check_dial"),
    ("epoch_curve", "bitnet_mlx", "best_epoch acc-gated, baselines"),
    ("telemetry_wire", "juniorhome", "desktop216 row from record"),
    ("plane_rows", "all", "6-plane present_mask ledger rows"),
    ("c11_rung", "all", "quantize/scorer popcount parity + probe"),
    ("custody", "all", "split reseal before conclusive scoring"),
    ("cull_slices", "all", "SVD/Docker/bind archive-never-delete"),
    ("release_cut", "all", "clone/run/test offline one command"),
)


def status(repo):
    if repo not in REPOS:
        raise ValueError("repo")
    return {"schema": SCHEMA, "repo": repo, "slot": REPOS[repo],
            "dial": dict(DIAL), "baselines": list(BASELINES),
            "roadmap_done": 0, "roadmap_total": len(ROADMAP),
            "flags": dict(FLAGS), "junior_svd": 0,
            "weights_absent": True, "train": False,
            "goldend": "bench_protocol_not_trained_not_future_proof"}


def bench(n=400):
    """Synthetic deterministic; no accuracy claim. Same row ledgered
    in all three repos per i, chain-linked, alignment checked."""
    _int(n, "n")
    prev = "00" * 32
    records, aligned = [], 0
    for i in range(n):
        vals = [((i * 7 + j * 13) % 17 - 8) * 125 for j in range(DIM)]
        ref = list(quantize_row(vals)[0])
        for k in range(i % 40):
            ref[(k * 13 + i) % DIM] = -ref[(k * 13 + i) % DIM]
        ref = tuple(ref)
        trio = []
        for repo in ("juniorhome", "bitnet_mlx", "junioragi_sdk"):
            r = record(repo, PLANES[i % 6], vals, "synthetic226", prev,
                       epoch={"epoch": i % 15,
                              "loss_milli": 2900 + i % 400,
                              "acc_milli": 170 + i % 180,
                              "best_loss_milli": 3100,
                              "best_acc_milli": 338,
                              "majority_acc_milli": 122},
                       ref_vec=ref)
            trio.append(r)
            records.append(r)
            prev = r["close_256"]
        aligned += align(trio)["aligned"]
    v = verify(records)
    body = {"schema": SCHEMA, "n": n, "records": v["records"],
            "etched": v["etched"], "photon": v["photon"],
            "passed": v["passed"], "promoted": v["promoted"],
            "aligned_trios": aligned, "flags": dict(FLAGS),
            "junior_svd": 0, "weights_absent": True, "train": False}
    body["close"], body["close_256"] = _seal(
        prev, {k: x for k, x in body.items() if k != "flags"})
    return body


if __name__ == "__main__":
    print(json.dumps(bench(), sort_keys=True))
