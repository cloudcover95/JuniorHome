# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""kernel/tag/sha_tag.py -- unified JuniorHome sha256 tag form.

Port of goldend sha_tag126 (ecosystem 141), codified from the
SHA_ARCHITECTURE126 census: fifteen canonical_close definition sites
in four incompatible constructions, 1,809 truncated-tag sites storing
the 16-hex as identity. One tag function for new work:

    close_256  = sha256(prev_256 | canonical_json(body))  [full 64-hex]
    alias16    = close_256[:16]                           [display only]
    arc_key_16 = sha256(canonical_json(body))[:16]        [content address]

close_256 is the only chain identity. alias16 is a display/index
prefix and is never accepted where a prev_256 is required (fail-closed).
arc_key_16 addresses content, not position. No wall-clock field may
enter a sealed body, so a deterministic rerun reproduces closes
exactly.

Legacy canonical_close constructions are reproduced verbatim below
for verification of existing chains only. Legacy chains verify under
their legacy form forever; history is never rewritten. New seals
never use a legacy form.

Stdlib only. No network, no server, no SVD. Protocol
goldend-osai-omega/1, rate 0.05, loopback; flags mint/socket/fetch/
model_pull/ue5_launch/ml_kem/train all false.
"""
import hashlib
import json
import re

NAMES = {
    "module": "kernel.tag.sha_tag",
    "close_256": "chain identity: sha256(prev_256 | canonical_json(body)), full 64-hex, stored",
    "alias16": "display/index prefix close_256[:16]; never chain identity",
    "arc_key_16": "content address sha256(canonical_json(body))[:16]; distinct from chain identity",
    "canonical_json": "json.dumps(sort_keys=True, separators=(',', ':'))",
    "legacy_a_bytes": "sha256(prev.encode || pack_bytes || text.encode)[:16], no separators",
    "legacy_a_str": "sha256((prev || pack_str || text).encode)[:16], no separators, pack as text",
    "legacy_b": "sha256(prev || '||' || pack || '||' || note)[:16], literal double-pipe separators",
    "legacy_c": "sha256(f'{prev}|{pack}|{note}')[:16], single-pipe separators",
    "legacy_d": "brain.gaia_bus: prev.encode || bytes.fromhex(pack_hex) (str fallback) || note.encode, [:16]",
}

INVARIANTS = (
    "close_256 stored full 64-hex; alias16 display-only",
    "alias16 never accepted as prev_256 / chain identity",
    "no wall-clock field inside a sealed body (fail-closed)",
    "arc_key_16 (content) distinct from close_256 (position)",
    "legacy chains verify under their legacy form forever; never rewrite history",
    "seals over parsed core / manifest content, not volatile repo state",
    "deterministic rerun reproduces closes exactly",
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")

# Keys that carry wall-clock state. A body containing any of these,
# at any depth, is rejected: a close over wall time is not
# rerun-verifiable.
WALL_CLOCK_KEYS = frozenset({
    "ts", "timestamp", "wall_s", "wall_time", "time", "date",
    "created_at", "updated_at", "landed_at", "deployed_at",
    "confirmed_at", "sealed_at", "generated_at",
})


def canonical_json(obj):
    """The one canonical JSON spelling: sorted keys, compact separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _reject_wall_clock(obj, path="body"):
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in WALL_CLOCK_KEYS:
                raise ValueError(
                    f"wall-clock field {path}.{key} may not enter a seal")
            _reject_wall_clock(val, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, val in enumerate(obj):
            _reject_wall_clock(val, f"{path}[{i}]")


def _require_close_256(value, what="prev_256"):
    if not isinstance(value, str) or not _HEX64.match(value):
        if isinstance(value, str) and _HEX16.match(value):
            raise ValueError(
                f"{what} is a 16-hex alias; alias16 is display-only and "
                "is never accepted as chain identity")
        raise ValueError(f"{what} must be full 64-hex close_256")


def close_256(prev_256, body):
    """Unified chain close over a JSON-serializable body dict.

    sha256((prev + '|' + canonical_json(body)).encode()).hexdigest()
    """
    _require_close_256(prev_256)
    _reject_wall_clock(body)
    material = (prev_256 + "|" + canonical_json(body)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def alias16(close):
    """Display/index prefix of a close_256. Never chain identity."""
    _require_close_256(close, what="close")
    return close[:16]


def arc_key_16(body):
    """Content address of a body, independent of chain position."""
    _reject_wall_clock(body)
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()[:16]


def seal_entry(prev_256, body):
    """Seal one entry: full close stored, alias + arc key carried."""
    close = close_256(prev_256, body)
    return {
        "prev_256": prev_256,
        "close_256": close,
        "alias16": close[:16],
        "arc_key_16": arc_key_16(body),
        "body": body,
    }


def verify_chain(entries, genesis_256):
    """Verify seal_entry dicts chained from genesis_256.

    Returns (True, tip_256) or (False, failing_index). A 16-hex prev
    is a failure, not a shortcut.
    """
    _require_close_256(genesis_256, what="genesis_256")
    prev = genesis_256
    for i, entry in enumerate(entries):
        if entry.get("prev_256") != prev:
            return False, i
        try:
            expect = close_256(prev, entry["body"])
        except (ValueError, KeyError, TypeError):
            return False, i
        if entry.get("close_256") != expect:
            return False, i
        if "alias16" in entry and entry["alias16"] != expect[:16]:
            return False, i
        if "arc_key_16" in entry and entry["arc_key_16"] != arc_key_16(entry["body"]):
            return False, i
        prev = expect
    return True, prev


# --- Legacy canonical_close variants: verification only, verbatim ---
# A chain sealed under one variant fails verification under every
# other. Existing chains verify under their legacy form forever.

def legacy_close_a_bytes(prev, pack, text):
    """Variant A (pack as raw bytes, no separators) [:16]."""
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]


def legacy_close_a_str(prev, pack, text):
    """Variant A-str (pack as text, no separators) [:16]."""
    return hashlib.sha256(f"{prev}{pack}{text}".encode("utf-8")).hexdigest()[:16]


def legacy_close_b(prev, pack, note):
    """Variant B (literal '||' separators, pack as text) [:16]."""
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(b"||")
    h.update(pack.encode("utf-8"))
    h.update(b"||")
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def legacy_close_c(prev, pack, note):
    """Variant C (single '|' separators, pack as text) [:16]."""
    return hashlib.sha256(f"{prev}|{pack}|{note}".encode()).hexdigest()[:16]


def legacy_close_d(prev, pack_hex, note):
    """Variant D (brain/gaia_bus.py, dominant import) [:16].

    prev.encode || bytes.fromhex(pack_hex) || note.encode, silent
    fallback to pack_hex.encode on non-hex input.
    """
    h = hashlib.sha256()
    h.update((prev or "").encode("utf-8"))
    if pack_hex:
        try:
            h.update(bytes.fromhex(pack_hex))
        except ValueError:
            h.update(pack_hex.encode("utf-8"))
    h.update((note or "").encode("utf-8"))
    return h.hexdigest()[:16]


LEGACY_VARIANTS = {
    "a_bytes": legacy_close_a_bytes,
    "a_str": legacy_close_a_str,
    "b": legacy_close_b,
    "c": legacy_close_c,
    "d": legacy_close_d,
}


def _selftest():
    genesis = "0" * 64
    e1 = seal_entry(genesis, {"kind": "probe", "n": 1})
    e2 = seal_entry(e1["close_256"], {"kind": "probe", "n": 2})
    ok, tip = verify_chain([e1, e2], genesis)
    assert ok and tip == e2["close_256"], "unified seal/verify round-trip"
    assert alias16(tip) == tip[:16]
    assert arc_key_16({"kind": "probe", "n": 1}) == e1["arc_key_16"]
    # alias16 as prev: rejected fail-closed
    try:
        close_256(e1["alias16"], {"kind": "probe", "n": 3})
        raise AssertionError("alias-as-prev accepted")
    except ValueError:
        pass
    # wall-clock body: rejected at any depth
    try:
        close_256(genesis, {"kind": "probe", "meta": {"sealed_at": "x"}})
        raise AssertionError("wall-clock body accepted")
    except ValueError:
        pass
    # tamper fails
    bad = dict(e2, body={"kind": "probe", "n": 99})
    ok, idx = verify_chain([e1, bad], genesis)
    assert not ok and idx == 1, "tamper detection"
    # legacy variants verify own construction, diverge across forms
    prev, pack_hex, note = "a" * 16, "2401", "probe"
    closes = {
        "a_bytes": legacy_close_a_bytes(prev, bytes.fromhex(pack_hex), note),
        "a_str": legacy_close_a_str(prev, pack_hex, note),
        "b": legacy_close_b(prev, pack_hex, note),
        "c": legacy_close_c(prev, pack_hex, note),
        "d": legacy_close_d(prev, pack_hex, note),
    }
    for name, fn in LEGACY_VARIANTS.items():
        arg = bytes.fromhex(pack_hex) if name == "a_bytes" else pack_hex
        assert fn(prev, arg, note) == closes[name], f"legacy {name} own-form"
    # a_bytes == d on valid hex (documented accident); others distinct
    assert closes["a_bytes"] == closes["d"]
    assert len({closes["a_str"], closes["b"], closes["c"], closes["d"]}) == 4
    print("sha_tag selftest OK", alias16(tip))


if __name__ == "__main__":
    _selftest()
