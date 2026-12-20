# Linux x86_64 Build Instructions
# JuniorHome Sovereign 1.58-bit Ternary (I2_S) MCP Kernel

SPDX-License-Identifier: MIT  
Copyright (c) 2026 JuniorCloud LLC (cloudcover95).  
Protocol: goldend-osai-omega/1

## Prerequisites

```bash
# Debian/Ubuntu / Linux Mint
sudo apt update
sudo apt install -y build-essential libsqlite3-dev python3

# Optional (GPU path on NVIDIA Ampere, e.g. RTX 3060 Ti)
# pip install torch triton   # only if you want the Triton kernel

# Optional (zero-crate Rust n≥1e5 arena)
# curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

C11 compiler (`cc` / `gcc` / `clang`), `libsqlite3`, and Python 3 are required.  
NEON is **not** available on x86_64; the kernel automatically falls back to the 64-bit SWAR popcount path (`JUNIOR_HAS_NEON=0`).

## Expected layout

The Makefile expects:

```
trit_mcp/
├── Makefile
├── include/
│   ├── junior_trit.h
│   └── junior_index.h
├── src/
│   ├── trit_kernel.c
│   ├── index_store.c
│   ├── mcp_server.c
│   ├── trit_cli.c
│   └── bench_trit.c
├── trit_mcp_server.py
├── kernels/triton_i2s_gemv.py   (optional)
├── tests/test_mcp_stdio.py      (optional)
└── rust/                        (optional)
    ├── Cargo.toml
    ├── build.rs
    ├── ffi.rs
    └── main.rs
```

If you have the sources flat, create the directories and move the files:

```bash
mkdir -p include src kernels tests rust
mv junior_trit.h junior_index.h include/
mv trit_kernel.c index_store.c mcp_server.c trit_cli.c bench_trit.c src/
# Python / Triton / Rust files as appropriate
```

## Build

```bash
make -j$(nproc)
# or the full gate (selftest + bench)
make gate
```

Outputs:

| Target                  | Path                          | Notes                                      |
|-------------------------|-------------------------------|--------------------------------------------|
| Shared library          | `build/libjunior_trit.so`     | T1 ctypes bridge                           |
| CLI                     | `build/trit_cli`              | `--selftest` / `--bench N`                 |
| MCP daemon              | `bin/junior_trit_mcpd`        | links `-lsqlite3`                          |
| MCP shared lib          | `bin/libjunior_trit_mcp.so`   |                                            |
| Native bench            | `bin/bench_trit_c`            | T0 + n≥1e5 gate                            |

## Self-test & bench (Linux x86_64)

```bash
./build/trit_cli --selftest
./build/trit_cli --bench 2048
./bin/bench_trit_c
python3 trit_mcp_server.py --selftest
# optional
python3 kernels/triton_i2s_gemv.py          # T0 path always; GPU only if Triton+CUDA present
```

On x86_64 you should see:

- `selftest: PASS`
- SWAR and scalar parity
- NEON timings absent or equal to SWAR (fallback)
- No Mach-O binaries involved

## Optional: Rust zero-crate layer

```bash
make rust
# or manually
cd rust && cargo test --release && cargo run --release -- --bench
```

Requires the shared library already built (`bin/libjunior_trit_mcp.so`).

## Optional: Triton GPU kernel

Only active when `torch.cuda.is_available()` and Triton is installed (Ampere SM86 tested).  
The Python self-test always runs the T0 SWAR path; the GPU kernel is exercised only if CUDA is present.

## Notes specific to x86_64

- `junior_i2s_dot_neon` / `junior_i2s_gemv` (NEON path) compile to the SWAR implementation.
- kqueue watchers are Darwin-only; `index_store.c` falls back to mtime polling on Linux (still correct, just not event-driven).
- All air-gap path filters, Flagstaff 6-vote gate, and canonical close logic are platform-independent.
- Do **not** use the attached Mach-O `.dylib` / binaries; they are Apple Silicon only. Rebuild from source.

## Clean

```bash
make clean
```
