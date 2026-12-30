# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""kernel/tag/tag_tools.py -- read-only tag verification surface.

Wraps kernel/tag/sha_tag.py (unified close form + legacy verifiers)
in structured, MCP-shaped read-only tools so trit_mcp can register
them without code change here:

    tag_close(prev_256, body)            -> {close_256, alias16, ...}
    tag_verify(prev_256, body, close)    -> {ok, expected, ...}
    legacy_verify(form, prev, pack, note, close16) -> {ok, form, ...}
    status()                             -> form registry + invariants

Read-only by construction: this module computes and verifies tags;
it writes nothing, seals no chain, and declares write_tools = [].
New seals use the unified form; legacy chains verify under their
legacy form forever (dispatch on the recorded form, never rewrite
history). alias16 is display-only and is rejected as chain identity
fail-closed by sha_tag itself.

Stdlib only. No network, no server, no SVD. Protocol
goldend-osai-omega/1, rate 0.05, loopback; flags mint/socket/fetch/
model_pull/ue5_launch/ml_kem/train all false.
"""
try:
    from kernel.tag.sha_tag import (
        INVARIANTS, LEGACY_VARIANTS, NAMES, alias16, arc_key_16,
        close_256,
    )
except ImportError:  # standalone / same-directory execution
    from sha_tag import (  # type: ignore[no-redef]
        INVARIANTS, LEGACY_VARIANTS, NAMES, alias16, arc_key_16,
        close_256,
    )

READ_ONLY = True
WRITE_TOOLS = []

# MCP-shaped descriptors: trit_mcp registers these as read-only
# tools; handlers are the functions below, resolved by name.
TOOL_DESCRIPTORS = [
    {
        "name": "tag_close",
        "description": "Compute the unified close_256 + alias16 for a "
                       "body chained from prev_256. Read-only.",
        "read_only": True,
        "input_schema": {
            "type": "object",
            "required": ["prev_256", "body"],
            "properties": {
                "prev_256": {"type": "string",
                             "description": "full 64-hex chain identity"},
                "body": {"type": "object",
                         "description": "JSON body; no wall-clock fields"},
            },
        },
    },
    {
        "name": "tag_verify",
        "description": "Verify a unified close_256 against prev_256 + "
                       "body. Read-only; tamper and alias-as-identity "
                       "fail closed.",
        "read_only": True,
        "input_schema": {
            "type": "object",
            "required": ["prev_256", "body", "close_256"],
            "properties": {
                "prev_256": {"type": "string"},
                "body": {"type": "object"},
                "close_256": {"type": "string",
                              "description": "full 64-hex close to check"},
            },
        },
    },
    {
        "name": "legacy_verify",
        "description": "Verify a legacy canonical_close (16-hex) under "
                       "its recorded form: a_bytes, a_str, b, c, or d. "
                       "Verification only; new seals never use legacy.",
        "read_only": True,
        "input_schema": {
            "type": "object",
            "required": ["form", "prev", "pack", "note", "close16"],
            "properties": {
                "form": {"type": "string",
                         "enum": ["a_bytes", "a_str", "b", "c", "d"]},
                "prev": {"type": "string"},
                "pack": {"type": "string",
                         "description": "pack text, or pack hex for "
                                        "a_bytes/d"},
                "note": {"type": "string"},
                "close16": {"type": "string",
                            "description": "recorded 16-hex legacy close"},
            },
        },
    },
    {
        "name": "tag_status",
        "description": "Form registry, invariants, and flag posture for "
                       "the tag surface. Read-only.",
        "read_only": True,
        "input_schema": {"type": "object", "properties": {}},
    },
]


def tag_close(prev_256, body):
    """Unified close for body chained from prev_256. Computes only."""
    close = close_256(prev_256, body)
    return {
        "form": "unified",
        "prev_256": prev_256,
        "close_256": close,
        "alias16": alias16(close),
        "arc_key_16": arc_key_16(body),
    }


def tag_verify(prev_256, body, close):
    """Verify a unified close; structured result, never raises on
    mismatch. Invalid prev/body (alias identity, wall-clock) is a
    failed verification with the reason named."""
    try:
        expected = close_256(prev_256, body)
    except (ValueError, TypeError) as exc:
        return {"ok": False, "form": "unified", "reason": str(exc)}
    ok = isinstance(close, str) and close == expected
    return {
        "ok": ok,
        "form": "unified",
        "expected_close_256": expected,
        "alias16": expected[:16],
        "reason": "match" if ok else "close mismatch (tamper or wrong prev/body)",
    }


def legacy_verify(form, prev, pack, note, close16):
    """Dispatch to the recorded legacy form's verifier. Unknown
    form is a failed verification, not a guess."""
    fn = LEGACY_VARIANTS.get(form)
    if fn is None:
        return {"ok": False, "form": form,
                "reason": f"unknown legacy form; known: {sorted(LEGACY_VARIANTS)}"}
    arg = pack
    if form == "a_bytes" and isinstance(pack, str):
        try:
            arg = bytes.fromhex(pack)
        except ValueError:
            return {"ok": False, "form": form,
                    "reason": "a_bytes pack must be hex when given as text"}
    try:
        expected = fn(prev, arg, note)
    except (ValueError, TypeError, AttributeError) as exc:
        return {"ok": False, "form": form, "reason": str(exc)}
    ok = isinstance(close16, str) and close16 == expected
    return {
        "ok": ok,
        "form": form,
        "expected_close16": expected,
        "reason": "match" if ok else "close mismatch under recorded form",
    }


def status():
    """Form registry + invariants + posture. Read-only."""
    return {
        "module": "kernel.tag.tag_tools",
        "read_only": READ_ONLY,
        "write_tools": list(WRITE_TOOLS),
        "tools": [d["name"] for d in TOOL_DESCRIPTORS],
        "forms": {
            "unified": NAMES["close_256"],
            "alias16": NAMES["alias16"],
            "arc_key_16": NAMES["arc_key_16"],
            "legacy": {name: NAMES[f"legacy_{name}"]
                       for name in sorted(LEGACY_VARIANTS)},
        },
        "invariants": list(INVARIANTS),
        "flags": {
            "mint": False, "socket": False, "fetch": False,
            "model_pull": False, "ue5_launch": False,
            "ml_kem": False, "train": False,
        },
        "protocol": "goldend-osai-omega/1",
        "rate": 0.05,
        "bind": "127.0.0.1",
    }


HANDLERS = {
    "tag_close": tag_close,
    "tag_verify": tag_verify,
    "legacy_verify": legacy_verify,
    "tag_status": status,
}


def _selftest():
    genesis = "0" * 64
    sealed = tag_close(genesis, {"kind": "probe", "n": 1})
    assert sealed["alias16"] == sealed["close_256"][:16]
    # round-trip verify
    res = tag_verify(genesis, {"kind": "probe", "n": 1},
                     sealed["close_256"])
    assert res["ok"], res
    # tamper fails
    res = tag_verify(genesis, {"kind": "probe", "n": 99},
                     sealed["close_256"])
    assert not res["ok"], res
    # alias16 as prev: fail-closed, structured
    res = tag_verify(sealed["alias16"], {"kind": "probe", "n": 2},
                     sealed["close_256"])
    assert not res["ok"] and "alias" in res["reason"], res
    # wall-clock body: fail-closed
    res = tag_verify(genesis, {"sealed_at": "x"}, sealed["close_256"])
    assert not res["ok"], res
    # legacy dispatch: each form verifies own, cross-form fails
    prev, pack_hex, note = "a" * 16, "2401", "probe"
    closes = {}
    for form, fn in LEGACY_VARIANTS.items():
        arg = bytes.fromhex(pack_hex) if form == "a_bytes" else pack_hex
        closes[form] = fn(prev, arg, note)
        res = legacy_verify(form, prev, pack_hex, note, closes[form])
        assert res["ok"], (form, res)
    res = legacy_verify("b", prev, pack_hex, note, closes["c"])
    assert not res["ok"], res
    res = legacy_verify("nope", prev, pack_hex, note, closes["b"])
    assert not res["ok"], res
    # descriptor shape + read-only posture
    assert WRITE_TOOLS == [] and READ_ONLY
    for desc in TOOL_DESCRIPTORS:
        assert desc["read_only"] is True
        assert desc["name"] in HANDLERS
        assert desc["input_schema"]["type"] == "object"
    st = status()
    assert st["write_tools"] == [] and st["flags"]["train"] is False
    assert set(st["forms"]["legacy"]) == set(LEGACY_VARIANTS)
    print("tag_tools selftest OK", sealed["alias16"])


if __name__ == "__main__":
    _selftest()
