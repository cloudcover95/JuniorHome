# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
"""kernel/tag/capability_probe.py -- crash-safe native capability probe.

Standing rule (2026-12-30): probe capability through safe FFI before
loading any native library whose initialization can abort the
interpreter. Capability absent is a labelled skip in the receipt,
never a crash, never a silent fallback to a different result. The
Python reference path is canonical; a native path may serve only
after proving parity exact against it.

Origin: import mlx.core under a sandbox that hides Metal GPU
enumeration -- libmlx indexes an empty device array unchecked during
module init and the interpreter aborts (SIGABRT). The precheck below
asks the Metal framework for the default device through ctypes,
which returns None cleanly when no device is visible, so the
crash-prone library is never loaded.

This module never imports mlx, numpy, or any accelerator binding.
Checks are platform/filesystem/ctypes-FFI only. Stdlib only.
Protocol goldend-osai-omega/1, rate 0.05, loopback; flags
mint/socket/fetch/model_pull/ue5_launch/ml_kem/train all false.
"""
import ctypes
import os
import platform
import shutil

NAMES = {
    "module": "kernel.tag.capability_probe",
    "rule": "safe-FFI capability probe before any crash-prone native load",
    "absent": "SKIPPED_* label in receipt; canonical Python path serves",
    "native_serves": "only after parity_exact bit-exact vs Python reference",
}

# Capability identifiers probed by this module.
CAPABILITIES = ("metal_mlx", "c11_compiler", "neon")


def _result(capability, present, method, detail):
    return {
        "capability": capability,
        "present": bool(present),
        "label": "PRESENT" if present else f"SKIPPED_NO_{capability.upper()}",
        "method": method,
        "detail": detail,
    }


def probe_metal():
    """Metal device presence via ctypes; never imports mlx.

    On darwin, MTLCreateSystemDefaultDevice() returns NULL cleanly
    when the sandbox hides GPU enumeration. Only a non-null device
    licenses a later, child-isolated mlx import probe.
    """
    if platform.system() != "Darwin":
        return _result("metal_mlx", False, "platform",
                       f"system={platform.system()} not Darwin")
    try:
        metal = ctypes.CDLL(
            "/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        device = metal.MTLCreateSystemDefaultDevice()
    except (OSError, AttributeError) as exc:
        return _result("metal_mlx", False, "ctypes_metal_framework",
                       f"probe_error={type(exc).__name__}")
    if not device:
        return _result("metal_mlx", False, "ctypes_metal_framework",
                       "MTLCreateSystemDefaultDevice returned NULL")
    return _result("metal_mlx", True, "ctypes_metal_framework",
                   "default Metal device present; mlx import still "
                   "requires child-isolated probe")


def probe_c11_compiler():
    """C11 compiler presence via PATH lookup; compiles nothing."""
    for cc in ("cc", "clang", "gcc"):
        path = shutil.which(cc)
        if path:
            return _result("c11_compiler", True, "path_lookup",
                           f"{cc} at {path}")
    return _result("c11_compiler", False, "path_lookup",
                   "no cc/clang/gcc on PATH")


def probe_neon():
    """ARM NEON presence via platform machine + OS feature files."""
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return _result("neon", True, "platform_machine",
                       f"machine={machine} (NEON baseline on arm64)")
    if machine.startswith("arm"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8",
                      errors="replace") as fh:
                if "neon" in fh.read().lower():
                    return _result("neon", True, "proc_cpuinfo",
                                   f"machine={machine} neon flag present")
        except OSError:
            pass
        return _result("neon", False, "proc_cpuinfo",
                       f"machine={machine} no neon flag")
    return _result("neon", False, "platform_machine",
                   f"machine={machine} not ARM")


_PROBES = {
    "metal_mlx": probe_metal,
    "c11_compiler": probe_c11_compiler,
    "neon": probe_neon,
}


def capability_probe(capability=None):
    """Probe one capability by name, or all when None.

    Returns a structured dict (single) or dict of dicts (all).
    Unknown capability raises ValueError -- a typo must not read
    as a labelled skip.
    """
    if capability is None:
        return {name: fn() for name, fn in _PROBES.items()}
    if capability not in _PROBES:
        raise ValueError(
            f"unknown capability {capability!r}; known: {sorted(_PROBES)}")
    return _PROBES[capability]()


def native_may_serve(capability, parity_exact):
    """Gate for a native path: present AND parity proven exact."""
    probe = capability_probe(capability)
    if not probe["present"]:
        return {"serve": False, "label": probe["label"], "probe": probe}
    if not parity_exact:
        return {"serve": False, "label": "REFUSED_PARITY_UNPROVEN",
                "probe": probe}
    return {"serve": True, "label": "NATIVE_LICENSED", "probe": probe}


def _selftest():
    all_probes = capability_probe()
    assert set(all_probes) == set(CAPABILITIES)
    for name, res in all_probes.items():
        assert res["capability"] == name
        assert isinstance(res["present"], bool)
        assert res["label"] == (
            "PRESENT" if res["present"]
            else f"SKIPPED_NO_{name.upper()}")
        assert res["method"] and res["detail"]
    # single probe agrees with all-probe
    assert capability_probe("neon")["present"] == all_probes["neon"]["present"]
    # unknown capability fails loud, never a silent skip
    try:
        capability_probe("quantum_accel")
        raise AssertionError("unknown capability accepted")
    except ValueError:
        pass
    # native gate: absent capability never serves; parity required
    for name in CAPABILITIES:
        gate = native_may_serve(name, parity_exact=False)
        assert gate["serve"] is False
        gate2 = native_may_serve(name, parity_exact=True)
        assert gate2["serve"] == all_probes[name]["present"]
    # this module must not have imported crash-prone bindings
    import sys
    for banned in ("mlx", "mlx.core", "numpy", "torch"):
        assert banned not in sys.modules, f"{banned} imported by probe"
    labels = {n: r["label"] for n, r in all_probes.items()}
    print("capability_probe selftest OK", labels)


if __name__ == "__main__":
    _selftest()
