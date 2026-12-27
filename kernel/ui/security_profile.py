"""Read-only security-profile surface for GET /api/protocol/status.

Codifies the truncated-close vs full SHA-256 security profile as status fields.
This module adds ZERO cryptography: it does not implement ML-DSA-65, Ed25519,
HMAC, or any signing / MAC / KEM primitive, and it claims none.

Rules reported:
  * close_16_hex: sha256(...)[:16] closes are display/index prefixes only. Safe
    for local-only tamper detection (127.0.0.1, peers=0, socket=false). Not an
    authorization primitive. Not for cross-boundary (VM, USB/fleet, network)
    acceptance.
  * cross_boundary_digest: cross-boundary state must chain/sign over the full
    64-hex (256-bit) sha256 digest. kernel/ui/identity_binding.py already keeps
    sha256_seal alongside identity_seal_16; both are retained here.
  * routing_math_invariant: I2_S / base243 / route_key / energy bounds are
    routing and locality math only, never a KEM key, chain address, MAC key,
    or signing key.
  * parity_oracle_policy: parity checks on public state (manifest hashes,
    base243 roundtrip) are fine; no parity oracle on secret material.
  * cross_boundary_auth: not_implemented_here / off_path.

The digest anchor is read live from identity_binding.build_identity_binding()
(dynamic call, not a static copy). Read-only, 127.0.0.1, no daemon, no model
pull, no network. Protocol: goldend-osai-omega/1.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


def _live_identity_anchor() -> Dict[str, Any]:
    """Call identity_binding.build_identity_binding() live and read both seals."""
    from kernel.ui import identity_binding as _ib

    binding = _ib.build_identity_binding()
    full = str(binding.get("sha256_seal") or "")
    short = str(binding.get("identity_seal_16") or "")
    return {
        "source": "kernel/ui/identity_binding.py build_identity_binding() (live call)",
        "dynamic_call": True,
        "identity_status": binding.get("status"),
        "sha256_seal": full,
        "sha256_seal_hex_chars": len(full),
        "sha256_seal_bits": 256,
        "identity_seal_16": short,
        "identity_seal_16_hex_chars": len(short),
        "identity_seal_16_retained": bool(short),
        "prefix_matches": bool(_HEX64.match(full) and _HEX16.match(short) and full[:16] == short),
        "auto_repair": False,
        "repaired": False,
    }


def build_security_profile(anchor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return the read-only security-profile report (no crypto, no signing)."""
    a = anchor if anchor is not None else _live_identity_anchor()
    full = a.get("sha256_seal", "")
    short = a.get("identity_seal_16", "")
    prefix_ok = a.get("prefix_matches") is True
    return {
        "field": "security_profile",
        "route": "/api/protocol/status",
        "read_only": True,
        "status": "reported" if prefix_ok else "anchor_mismatch",
        "ok": prefix_ok,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "peers": 0,
        "socket": False,
        "model_pull": False,
        "watts_measured": False,
        "m4_claimed": False,
        "home_is_linux_kernel_tree": False,
        "land_is_c_kernel": False,
        "sea_is_c_kernel": False,
        "c_kernel_owner": "goldend",
        "auto_repair": False,
        "new_daemon_started": False,
        "new_crypto_claimed": False,
        "identity_anchor": a,
        "close_16_hex": {
            "form": "sha256(...)[:16]",
            "hex_chars": 16,
            "role": "display_index_prefix_only",
            "display_or_index_prefix_only": True,
            "safe_for_local_only_tamper_detection": True,
            "local_only_scope": {"bind": BIND, "peers": 0, "socket": False},
            "authorization_primitive": False,
            "cross_boundary_acceptance": False,
            "cross_boundary_examples_excluded": ["vm", "usb_fleet", "network"],
            "alias_retained": True,
            "example_alias": "identity_seal_16",
            "example_value": short,
        },
        "cross_boundary_digest": {
            "requirement": "cross-boundary state must chain/sign over the full 64-hex (256-bit) sha256 digest",
            "required_hex_chars": 64,
            "required_bits": 256,
            "digest_anchor": "identity_binding.sha256_seal",
            "sha256_seal": full,
            "sha256_seal_hex_chars": len(full),
            "identity_seal_16": short,
            "identity_seal_16_hex_chars": len(short),
            "identity_seal_16_retained_as_alias": True,
            "prefix_matches": prefix_ok,
            "pattern_source": "kernel/ui/identity_binding.py keeps sha256_seal alongside identity_seal_16",
        },
        "routing_math_invariant": {
            "subjects": ["I2_S", "base243", "route_key", "energy_bounds"],
            "role": "routing_and_locality_math_only",
            "kem_key_allowed": False,
            "chain_address_allowed": False,
            "mac_key_allowed": False,
            "signing_key_allowed": False,
            "existing_stack_rule": "I2_S hex is already forbidden as a KEM key or chain address",
        },
        "parity_oracle_policy": {
            "public_state_parity_allowed": True,
            "public_state_examples": ["manifest_hashes", "base243_roundtrip"],
            "secret_material_parity_oracle_allowed": False,
            "distinguishable_timing_energy_or_error_on_secret_keys_or_signing_nonces": False,
            "secret_material_path_added": False,
        },
        "cross_boundary_auth": {
            "status": "not_implemented_here",
            "placement": "off_path",
            "implemented_primitives": [],
            "not_implemented": ["ML-DSA-65", "Ed25519", "HMAC"],
            "new_crypto_claimed": False,
            "digest_anchor": "identity_binding.sha256_seal",
            "digest_anchor_value": full,
            "note": "No signing implementation is added by this surface; the full 64-hex sha256_seal is the digest anchor only.",
        },
    }


def security_profile_status() -> Dict[str, Any]:
    """Entry point used by desktop_server._security_profile_safe()."""
    return build_security_profile()


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    print(json.dumps(security_profile_status(), indent=1, sort_keys=True))
