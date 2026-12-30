# SPDX-License-Identifier: MIT
"""Standalone trit-pack compiler engine. Zero dependencies, stdlib only.

Canonical JuniorCloud semantics (goldend core/scaling/jepa/stars/trit_filter):
  I2_S gaia: 0->00, +1->01, -1->10, LSB-first, 4 trits/byte; [0,1,-1,0]=0x24
  I2_S MS (labelled export only): -1->00, 0->01, +1->10; [0,1,-1,0]=0x49
  base243: 5 trits/byte, MSB acc=acc*3+(t+1), 1.6 bpw, byte>242 corrupt
  BITCOS: nonzero bitmap + sign bits, 2-z bpw; crossover z=0.40,
          hysteresis band [0.375, 0.40]
  CSR ternary: delta-1 varint indices + sign bits (z>0.85 cold)
  junior_absmean: winsor-p95 cap, scale=mean|w_clipped|, thr=0.5*scale
  scorer: key = 11*dot - 9*ham_l1, ham_l1 = sum|x-y| (plane popcnt sum,
          opposite-sign counts 2), gate -320 @dim64. ham_pos = count(x!=y)
          is legacy packed_registry semantics, exposed labelled only;
          key_pos - key_l1 = 9*d (d = opposite-sign count). Never conflate.
  dual_parity (v1.3, dual_parity116): Tanimoto J=dot/U exact rational,
          odd/even flip parity, disjoint J=0, zero-FN energy window;
          PARALLEL candidate, legacy gate-320 canonical held.
  block_adaptive (v1.1, gemipacker116): 256-trit blocks, per-block
          min-bytes among base243/bitcos/csr/i2s_gaia, 3B/block header;
          auto compiles global-router vs block-adaptive, picks smaller
          actual payload (tie: global). Strict unpack: exact length,
          zero-trit padding, canonical varints -- rejected, not repaired.
Rejected, not repaired: non-trit, non-finite, corrupt/truncated payloads.
Never use packed trits as a crypto key/address/nonce.
"""
from __future__ import annotations
import hashlib, json, math, struct

VERSION = "1.3.0"
MAGIC = b"TPK1"
FORMATS = ("i2s_gaia", "i2s_ms", "base243", "bitcos", "csr_ternary",
           "block_adaptive")
BLOCK_TRITS = 256
_GAIA_ENC = {0: 0, 1: 1, -1: 2}; _GAIA_DEC = {0: 0, 1: 1, 2: -1}
_MS_ENC = {-1: 0, 0: 1, 1: 2}; _MS_DEC = {0: -1, 1: 0, 2: 1}

def check_trits(trits):
    out = []
    for t in trits:
        if isinstance(t, bool) or t not in (-1, 0, 1):
            raise ValueError(f"non-trit rejected, not repaired: {t!r}")
        out.append(int(t))
    return out

# --- I2_S ---
def pack_i2s(trits, mode="gaia"):
    trits = check_trits(trits)
    enc = _GAIA_ENC if mode == "gaia" else _MS_ENC if mode == "ms" else None
    if enc is None: raise ValueError(f"unknown i2s mode {mode!r}")
    vals = trits + [0] * ((4 - len(trits) % 4) % 4)
    out = bytearray(len(vals) // 4)
    for b in range(len(out)):
        acc = 0
        for k in range(4): acc |= enc[vals[b * 4 + k]] << (k << 1)
        out[b] = acc
    return bytes(out)

_I2S_TABLE = {}
for _mode, _dec in (("gaia", _GAIA_DEC), ("ms", _MS_DEC)):
    _I2S_TABLE[_mode] = tuple(
        None if 3 in ((b >> (k << 1)) & 3 for k in range(4))
        else tuple(_dec[(b >> (k << 1)) & 3] for k in range(4))
        for b in range(256))

def unpack_i2s(data, n, mode="gaia"):
    if mode not in _I2S_TABLE: raise ValueError(f"unknown i2s mode {mode!r}")
    if n < 0 or len(data) != (n + 3) // 4:
        raise ValueError(f"i2s length {len(data)} != exact {(n + 3) // 4}")
    table = _I2S_TABLE[mode]; out = []
    for byte in data:
        quad = table[byte]
        if quad is None: raise ValueError("i2s code 3 reserved/corrupt")
        out.extend(quad)
    if any(t != 0 for t in out[n:]):
        raise ValueError("i2s nonzero padding trit rejected")
    return out[:n]

# --- base243 ---
def pack_base243(trits):
    trits = check_trits(trits); out = bytearray()
    for i in range(0, len(trits), 5):
        chunk = [t + 1 for t in trits[i:i + 5]]
        chunk += [1] * (5 - len(chunk)); acc = 0
        for v in chunk: acc = acc * 3 + v
        out.append(acc)
    return bytes(out)

_B243_TABLE = tuple(
    tuple((b // 3 ** (4 - k)) % 3 - 1 for k in range(5)) for b in range(243))

def unpack_base243(data, n):
    if n < 0 or len(data) != (n + 4) // 5:
        raise ValueError(f"base243 length {len(data)} != exact {(n + 4) // 5}")
    out = []
    for b in data:
        if b > 242: raise ValueError("base243 byte >242: corrupt/reserved")
        out.extend(_B243_TABLE[b])
    if any(t != 0 for t in out[n:]):
        raise ValueError("base243 nonzero tail padding rejected")
    return out[:n]

# --- BITCOS ---
def pack_bitcos(trits):
    trits = check_trits(trits); n = len(trits)
    bitmap = bytearray((n + 7) // 8); signs = []
    for i, t in enumerate(trits):
        if t:
            bitmap[i // 8] |= 1 << (i % 8); signs.append(1 if t > 0 else 0)
    sb = bytearray((len(signs) + 7) // 8)
    for i, s in enumerate(signs):
        if s: sb[i // 8] |= 1 << (i % 8)
    return bytes(bitmap) + bytes(sb)

def unpack_bitcos(data, n):
    nb = (n + 7) // 8
    if n < 0 or len(data) < nb: raise ValueError("bitcos bitmap truncated")
    bitmap, sb = data[:nb], data[nb:]
    nnz = sum(bin(b).count("1") for b in bitmap)
    # padding bits beyond n must be zero
    if n % 8 and bitmap and bitmap[-1] >> (n % 8): raise ValueError("bitcos padding bits set")
    if len(sb) != (nnz + 7) // 8: raise ValueError("bitcos signs length not exact")
    if nnz % 8 and sb and sb[-1] >> (nnz % 8):
        raise ValueError("bitcos sign padding bits set")
    out, si = [], 0
    for i in range(n):
        if bitmap[i // 8] >> (i % 8) & 1:
            out.append(1 if sb[si // 8] >> (si % 8) & 1 else -1); si += 1
        else: out.append(0)
    return out

# --- CSR ternary ---
def pack_csr(trits):
    trits = check_trits(trits); out = bytearray(); signs = []; prev = -1
    for i, t in enumerate(trits):
        if t == 0: continue
        d = i - prev - 1; prev = i; signs.append(1 if t > 0 else 0)
        while True:
            b = d & 0x7F; d >>= 7
            out.append(b | (0x80 if d else 0))
            if not d: break
    sb = bytearray((len(signs) + 7) // 8)
    for i, s in enumerate(signs):
        if s: sb[i // 8] |= 1 << (i % 8)
    return bytes(out) + bytes(sb)

def unpack_csr(data, n, nnz):
    out = [0] * n; idx = []; pos = 0; cur = -1
    for _ in range(nnz):
        d = shift = groups = 0
        while True:
            if pos >= len(data): raise ValueError("csr truncated")
            b = data[pos]; pos += 1; groups += 1
            d |= (b & 0x7F) << shift; shift += 7
            if not b & 0x80:
                if groups > 1 and b == 0:
                    raise ValueError("csr non-canonical varint rejected")
                break
            if shift > 63: raise ValueError("csr varint overflow")
        cur += d + 1
        if cur >= n: raise ValueError("csr index out of range")
        idx.append(cur)
    sb = data[pos:]
    if len(sb) != (nnz + 7) // 8: raise ValueError("csr signs length not exact")
    if nnz % 8 and sb and sb[-1] >> (nnz % 8):
        raise ValueError("csr sign padding bits set")
    for i, j in enumerate(idx):
        out[j] = 1 if sb[i // 8] >> (i % 8) & 1 else -1
    return out


# --- block-adaptive compiler (v1.1): per-block min-bytes format choice ---
_BLOCK_CODE = {"base243": 0, "bitcos": 1, "csr_ternary": 2, "i2s_gaia": 3}
_BLOCK_FMT = {v: k for k, v in _BLOCK_CODE.items()}

def _pack_one(trits, fmt):
    return {"i2s_gaia": lambda: pack_i2s(trits, "gaia"),
            "i2s_ms": lambda: pack_i2s(trits, "ms"),
            "base243": lambda: pack_base243(trits),
            "bitcos": lambda: pack_bitcos(trits),
            "csr_ternary": lambda: pack_csr(trits)}[fmt]()

def pack_block_adaptive(trits, block=BLOCK_TRITS):
    """256-trit blocks; header 1B fmt + u16be payload len per block.
    Per-block format = argmin actual bytes (ties: base243<bitcos<csr<i2s).
    Mixed-z payloads beat any single global format; uniform payloads pay
    3B/256 header, so pack(auto) only selects this when strictly smaller."""
    trits = check_trits(trits)
    if block <= 0 or block > 65535: raise ValueError("block in [1,65535]")
    out = bytearray()
    for i in range(0, len(trits), block):
        chunk = trits[i:i + block]
        # exact size formulas; pack only the winner (compiler pass)
        nnz = sum(1 for t in chunk if t); m = len(chunk)
        csr_bytes = (nnz + 7) // 8; prev = -1
        for j, t in enumerate(chunk):
            if t:
                d = j - prev - 1; prev = j
                csr_bytes += 1 + (d >= 128) + (d >= 16384)
        sizes = {"base243": (m + 4) // 5,
                 "bitcos": (m + 7) // 8 + (nnz + 7) // 8,
                 "csr_ternary": csr_bytes, "i2s_gaia": (m + 3) // 4}
        best_fmt = min(sizes, key=lambda f: (sizes[f],
                       ("base243", "bitcos", "csr_ternary", "i2s_gaia").index(f)))
        best = _pack_one(chunk, best_fmt)
        assert len(best) == sizes[best_fmt]
        out.append(_BLOCK_CODE[best_fmt])
        out += struct.pack(">H", len(best)); out += best
    return bytes(out)

def unpack_block_adaptive(data, n, block=BLOCK_TRITS):
    if n < 0: raise ValueError("n>=0")
    out = []; pos = 0
    while len(out) < n:
        if pos + 3 > len(data): raise ValueError("block header truncated")
        code = data[pos]; (ln,) = struct.unpack(">H", data[pos + 1:pos + 3])
        pos += 3
        if code not in _BLOCK_FMT: raise ValueError(f"block fmt code {code} corrupt")
        fmt = _BLOCK_FMT[code]; chunk_n = min(block, n - len(out))
        payload = data[pos:pos + ln]
        if len(payload) != ln: raise ValueError("block payload truncated")
        pos += ln
        if fmt == "csr_ternary":
            # nnz unknown a priori: signs are trailing ceil(nnz/8); recover by
            # trying nnz consistent with exact varint+sign consumption.
            chunk = None
            for nnz in range(chunk_n + 1):
                try:
                    cand = unpack_csr(payload, chunk_n, nnz)
                except ValueError:
                    continue
                if sum(1 for t in cand if t) == nnz:
                    chunk = cand; break
            if chunk is None: raise ValueError("block csr payload corrupt")
        else:
            chunk = unpack(payload, chunk_n, fmt)
        out.extend(chunk)
    if pos != len(data): raise ValueError("block trailing bytes rejected")
    return out

# --- layout router ---
def choose_format(z, prev=None, use_case="cold"):
    if not 0.0 <= z <= 1.0: raise ValueError("z in [0,1]")
    if use_case == "hot": fmt = "i2s_gaia"
    elif z > 0.85: fmt = "csr_ternary"
    elif z <= 0.375: fmt = "base243"
    elif z >= 0.40: fmt = "bitcos"
    else: fmt = prev if prev in ("base243", "bitcos") else "base243"
    bpw = {"i2s_gaia": 2.0, "base243": 1.6}.get(fmt, round(2.0 - z, 4) if fmt == "bitcos" else None)
    return {"format": fmt, "bpw_theoretical": bpw, "zero_fraction": z,
            "crossover_z_exact": 0.40, "hysteresis_band": [0.375, 0.40]}

def pack(trits, fmt="auto", prev=None, use_case="cold"):
    trits = check_trits(trits); n = len(trits)
    z = sum(1 for t in trits if t == 0) / max(1, n)
    candidates = None
    if fmt == "auto":
        fmt = choose_format(z, prev, use_case)["format"]
        if use_case != "hot" and n > BLOCK_TRITS:
            global_data = _pack_one(trits, fmt)
            block_data = pack_block_adaptive(trits)
            candidates = {fmt: len(global_data),
                          "block_adaptive": len(block_data)}
            if len(block_data) < len(global_data):
                fmt, data = "block_adaptive", block_data
            else:
                data = global_data
        else:
            data = _pack_one(trits, fmt)
    elif fmt == "block_adaptive":
        data = pack_block_adaptive(trits)
    elif fmt in FORMATS:
        data = _pack_one(trits, fmt)
    else:
        raise ValueError(f"unknown format {fmt!r}; choose {FORMATS} or auto")
    nnz = sum(1 for t in trits if t)
    assert unpack(data, n, fmt, nnz) == trits, "roundtrip"
    return {"format": fmt, "n": n, "nnz": nnz, "zero_fraction": round(z, 6),
            "bytes": len(data), "actual_bpw": round(len(data) * 8 / max(1, n), 4),
            "candidates": candidates,
            "data": data, "data_hex": data.hex(), "roundtrip_exact": True}

def unpack(data, n, fmt, nnz=None):
    if fmt == "i2s_gaia": return unpack_i2s(data, n, "gaia")
    if fmt == "i2s_ms": return unpack_i2s(data, n, "ms")
    if fmt == "base243": return unpack_base243(data, n)
    if fmt == "bitcos": return unpack_bitcos(data, n)
    if fmt == "csr_ternary":
        if nnz is None: raise ValueError("csr requires nnz")
        return unpack_csr(data, n, nnz)
    if fmt == "block_adaptive": return unpack_block_adaptive(data, n)
    raise ValueError(f"unknown format {fmt!r}")

# --- junior_absmean quantizer (symbol locked, never rename) ---
def junior_absmean(values, winsor_p95=True):
    ws = [float(v) for v in values]; n = len(ws)
    if any(not math.isfinite(w) for w in ws):
        raise ValueError("non-finite rejected, not repaired")
    if n == 0:
        return {"scale": 0.0, "trits": [], "i2s_hex": "", "i2s_hex_ms": "",
                "pos_mask": 0, "neg_mask": 0, "energy": 0, "active": 0, "n": 0}
    if winsor_p95:
        s = sorted(abs(w) for w in ws); cap = s[int((n - 1) * 0.95)]
        clipped = [max(-cap, min(cap, w)) for w in ws]
    else: clipped = ws
    scale = sum(abs(w) for w in clipped) / n
    pos = neg = active = 0; trits = []
    if scale < 1e-12: trits = [0] * n
    else:
        th = 0.5 * scale
        for i, w in enumerate(clipped):
            t = 1 if w > th else -1 if w < -th else 0
            if t == 1: pos |= 1 << i; active += 1
            elif t == -1: neg |= 1 << i; active += 1
            trits.append(t)
    return {"scale": scale, "trits": trits,
            "i2s_hex": pack_i2s(trits, "gaia").hex(),
            "i2s_hex_ms": pack_i2s(trits, "ms").hex(),
            "pos_mask": pos, "neg_mask": neg,
            "energy": active, "active": active, "n": n}

# --- scorer: key = 11*dot - 9*ham_l1 (canonical); ham_pos legacy labelled ---
def planes(trits):
    trits = check_trits(trits); p = n_ = 0
    for i, t in enumerate(trits):
        if t == 1: p |= 1 << i
        elif t == -1: n_ |= 1 << i
    return p, n_, sum(1 for t in trits if t)

def dot_ham(a, b):
    if len(a) != len(b): raise ValueError("dim mismatch")
    ap, an, _ = planes(a); bp, bn, _ = planes(b)
    dot = ((ap & bp).bit_count() + (an & bn).bit_count()
           - (ap & bn).bit_count() - (an & bp).bit_count())
    ham = (ap ^ bp).bit_count() + (an ^ bn).bit_count()
    return dot, ham

def route_key(dot, ham_l1): return 11 * dot - 9 * ham_l1

def ham_pos(a, b):
    """Legacy positional count(x!=y); NOT the canonical scorer ham."""
    if len(a) != len(b): raise ValueError("dim mismatch")
    return sum(1 for x, y in zip(a, b) if x != y)

def route_key_planes(ap, an, bp, bn, ea, eb):
    """2 bit_counts: key = 29a - 11d - 9(ea+eb), a=agree, d=disagree."""
    a = ((ap & bp) | (an & bn)).bit_count()
    d = ((ap & bn) | (an & bp)).bit_count()
    return 29 * a - 11 * d - 9 * (ea + eb)

def key_upper_bound(ea, eb): return 29 * min(ea, eb) - 9 * (ea + eb)

def score(a, b, gate=-320):
    dot, ham_l1 = dot_ham(a, b); key = route_key(dot, ham_l1)
    hp = ham_pos(a, b)
    return {"dot": dot, "ham": ham_l1, "ham_l1": ham_l1, "ham_pos": hp,
            "key": key, "key_pos_legacy": 11 * dot - 9 * hp,
            "opposite_sign_d": ham_l1 - hp, "gate": gate,
            "pass": key >= gate, "dim": len(a)}

def scan(query, rows, gate=-320):
    """Exact scan; energy-bound prune (zero false negatives)."""
    qp, qn, eq = planes(query); out = []; pruned = 0
    for idx, r in enumerate(rows):
        if len(r) != len(query): raise ValueError("dim mismatch")
        rp, rn, er = planes(r)
        if key_upper_bound(eq, er) < gate: pruned += 1; continue
        key = route_key_planes(qp, qn, rp, rn, eq, er)
        if key >= gate: out.append({"idx": idx, "key": key})
    out.sort(key=lambda x: -x["key"])
    return {"hits": out, "pruned": pruned, "rows": len(rows), "gate": gate}


def scan_raw(query, rows, gate=-320, out_idx=None, out_key=None):
    """Zero-dict horizon scan (M4 v2: dict materialization 10.6-14.8x raw).

    Writes hits into caller-owned array('i') buffers (allocated if None),
    returns (count, pruned, out_idx, out_key); no per-hit dict, no sort
    (row order; caller sorts count entries only if needed). Exact same
    key/gate/prune semantics as scan(). Buffers reused across calls =
    zero allocation steady-state when capacity suffices.
    """
    from array import array
    if out_idx is None: out_idx = array("i")
    if out_key is None: out_key = array("i")
    qp, qn, eq = planes(query); count = 0; pruned = 0
    for idx, r in enumerate(rows):
        if len(r) != len(query): raise ValueError("dim mismatch")
        rp, rn, er = planes(r)
        if key_upper_bound(eq, er) < gate: pruned += 1; continue
        key = route_key_planes(qp, qn, rp, rn, eq, er)
        if key >= gate:
            if count < len(out_idx):
                out_idx[count] = idx; out_key[count] = key
            else:
                out_idx.append(idx); out_key.append(key)
            count += 1
    return count, pruned, out_idx, out_key

def argmax_raw(query, rows):
    """Zero-dict argmax: (best_idx, best_key), tie-first, no allocation."""
    qp, qn, eq = planes(query); bi = -1; bk = None
    for idx, r in enumerate(rows):
        if len(r) != len(query): raise ValueError("dim mismatch")
        rp, rn, er = planes(r)
        key = route_key_planes(qp, qn, rp, rn, eq, er)
        if bk is None or key > bk: bi, bk = idx, key
    return bi, bk

# --- .tpk container: MAGIC + u32be header_len + JSON header + payload + sha256(header+payload) ---
def compile_container(trits, fmt="auto", prev=None, use_case="cold", scale=None, source="trits"):
    p = pack(trits, fmt, prev, use_case)
    header = {"engine": "tritpack-compiler", "version": VERSION,
              "format": p["format"], "n": p["n"], "nnz": p["nnz"],
              "zero_fraction": p["zero_fraction"], "payload_bytes": p["bytes"],
              "actual_bpw": p["actual_bpw"], "source": source}
    if scale is not None: header["scale"] = scale
    hj = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body = hj + p["data"]
    return MAGIC + struct.pack(">I", len(hj)) + body + hashlib.sha256(body).digest(), header

def parse_container(blob):
    if len(blob) < 4 + 4 + 32 or blob[:4] != MAGIC:
        raise ValueError("not a TPK1 container")
    (hlen,) = struct.unpack(">I", blob[4:8])
    if len(blob) < 8 + hlen + 32: raise ValueError("container truncated")
    hj = blob[8:8 + hlen]; payload = blob[8 + hlen:-32]; digest = blob[-32:]
    if hashlib.sha256(hj + payload).digest() != digest:
        raise ValueError("container sha256 mismatch: corrupt/tampered")
    header = json.loads(hj)
    if len(payload) != header["payload_bytes"]:
        raise ValueError("payload length mismatch")
    trits = unpack(payload, header["n"], header["format"], header.get("nnz"))
    if sum(1 for t in trits if t) != header["nnz"]:
        raise ValueError("nnz mismatch")
    return header, trits

def verify_container(blob):
    header, trits = parse_container(blob)
    repack = pack(trits, header["format"])
    return {"ok": True, "header": header, "n": len(trits),
            "repack_exact": repack["data"] == blob[8 + struct.unpack(">I", blob[4:8])[0]:-32],
            "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}

# --- dual-parity Tanimoto lane (v1.3, dual_parity116; PARALLEL candidate,
#     legacy key/gate-320 remains canonical default, no silent flip) ---
# a=agree, d=disagree, dot=a-d, U=Eq+Er-a-d=|supp(q) union supp(r)|
# J=dot/U: J(-q,-r)=+J (even), J(q,-r)=-J (odd); |J| + polarity sgn(dot)
# lossless; |J|=1 (U>0) iff r=q (pol+1) or r=-q (pol-1); disjoint a=d=0
# => J=0, never passes tau>0 (legacy sparse Eq=Er=15 key=-270>=-320 FP).
# Exact integer gate q*|dot|>=p*U; zero-FN energy window
# Er in [ceil(p*Eq/q), floor(q*Eq/p)] for tau=p/q in (0,1].
def ad_counts(ap, an, bp, bn):
    return (((ap & bp) | (an & bn)).bit_count(),
            ((ap & bn) | (an & bp)).bit_count())

def tanimoto_rational(a, d, ea, eb):
    """(dot, U) exact rational J=dot/U; U=0 only for two zero rows."""
    return a - d, ea + eb - a - d

def dual_parity_score(x, y):
    if len(x) != len(y): raise ValueError("dim mismatch")
    xp, xn, ex = planes(x); yp, yn, ey = planes(y)
    a, d = ad_counts(xp, xn, yp, yn); dot, u = tanimoto_rational(a, d, ex, ey)
    return {"a": a, "d": d, "dot": dot, "union": u,
            "abs_num": abs(dot), "den": u,
            "polarity": 1 if dot > 0 else -1 if dot < 0 else 0,
            "j": dot / u if u else 0.0,
            "legacy_key": 29 * a - 11 * d - 9 * (ex + ey),
            "disjoint": a + d == 0}

def tanimoto_gate(dot, u, p=1, q=4, dual_parity=True):
    if q <= 0 or p < 0: raise ValueError("tau=p/q, q>0, p>=0")
    if u <= 0: return False
    return (q * abs(dot) >= p * u and (dot != 0 or p == 0)) if dual_parity \
        else (dot > 0 and q * dot >= p * u)

def energy_window(eq, p=1, q=4, dim=64):
    """Zero-FN Er interval for |J|>=p/q; (1,0) empty when eq=0/p>dim..."""
    if q <= 0 or p < 0: raise ValueError("tau=p/q, q>0, p>=0")
    if eq <= 0: return (1, 0)
    if p == 0: return (0, dim)
    return ((p * eq + q - 1) // q, min(dim, (q * eq) // p))

def _dp_cmp(x, y):
    lhs, rhs = x[1] * y[2], y[1] * x[2]
    if lhs != rhs: return -1 if lhs > rhs else 1
    if x[3] != y[3]: return -1 if x[3] > y[3] else 1
    return -1 if x[0] < y[0] else (1 if x[0] > y[0] else 0)

def topk_tanimoto(query, rows, p=1, q=4, dual_parity=True, top_k=8):
    """Exact rational top-k [(idx,abs_num,den,polarity)], order
    |J| desc, polarity desc (+1 before -1), idx asc. Full-corpus scan
    (energy window is a skip optimisation, FN=0, same result)."""
    from functools import cmp_to_key
    qp, qn, eq = planes(query); lo, hi = energy_window(eq, p, q, len(query))
    hits = []
    for idx, r in enumerate(rows):
        if len(r) != len(query): raise ValueError("dim mismatch")
        rp, rn, er = planes(r)
        if not lo <= er <= hi: continue
        a, d = ad_counts(qp, qn, rp, rn); dot, u = tanimoto_rational(a, d, eq, er)
        if tanimoto_gate(dot, u, p, q, dual_parity):
            hits.append((idx, abs(dot), u,
                         1 if dot > 0 else -1 if dot < 0 else 0))
    hits.sort(key=cmp_to_key(_dp_cmp))
    return hits[:top_k]

def scan_tanimoto_raw(query, rows, p=1, q=4, dual_parity=True,
                      out_idx=None, out_num=None, out_den=None, out_pol=None):
    """Zero-dict dual-parity gate scan into caller array('i') buffers.
    Returns (count, scanned, out_idx, out_num, out_den, out_pol);
    scanned = rows inside zero-FN energy window."""
    from array import array
    bufs = [b if b is not None else array("i")
            for b in (out_idx, out_num, out_den, out_pol)]
    qp, qn, eq = planes(query); lo, hi = energy_window(eq, p, q, len(query))
    count = scanned = 0
    for idx, r in enumerate(rows):
        if len(r) != len(query): raise ValueError("dim mismatch")
        rp, rn, er = planes(r)
        if not lo <= er <= hi: continue
        scanned += 1
        a, d = ad_counts(qp, qn, rp, rn); dot, u = tanimoto_rational(a, d, eq, er)
        if tanimoto_gate(dot, u, p, q, dual_parity):
            vals = (idx, abs(dot), u, 1 if dot > 0 else -1 if dot < 0 else 0)
            for buf, v in zip(bufs, vals):
                if count < len(buf): buf[count] = v
                else: buf.append(v)
            count += 1
    return (count, scanned, *bufs)
