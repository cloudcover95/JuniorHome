# JuniorHome Sovereign 1.58-bit Ternary (`I2_S`) MCP Kernel

SPDX-License-Identifier: MIT  
Copyright (c) 2026 JuniorCloud LLC (`cloudcover95`).  
Protocol: `goldend-osai-omega/1`

## Architecture

Self-contained local Model Context Protocol (`MCP` `2024-11-05` / `2025-03-26`) kernel inside `JuniorHome/kernel/trit_mcp/` exposing the local Git surface, working trees, code symbols, governance docs, skill-pins, and SHA-256 hash-chained ledgers over deterministic `stdio` JSON-RPC 2.0, powered by 1.58-bit packed ternary (`I2_S`) semantic scoring.

1. **C11 + ARM64 NEON Compute & MCP Daemon (`src/trit_kernel.c`, `src/index_store.c`, `src/mcp_server.c` -> `bin/junior_trit_mcpd`)**
   - **Wire Math:** Winsor-P95 clip -> `junior_absmean` scale (`gamma`) -> `{-1, 0, +1}` -> 2-bit `I2_S` (`00=0, 01=+1, 10=-1`, 4 trits/byte = **16.0x compression** vs `FP32`).
   - **Adjacent-Bit-Swap `I2_S` SIMD Identity:** Pre-sanitizes query bytes (`11 -> 00`) and precomputes adjacent-crumb-swapped query vectors (`((qc & 0x55) << 1) | ((qc >> 1) & 0x55)`) in NEON registers once outside the batch loop so each 256-trit row executes only `vld1q_u8` + `vandq_u8` + `vcntq_u8` + `vsubq_s8` + `vaddlvq_s8` with zero `sqrtf`/`fdiv` calls inside the candidate loop.
   - **Incremental Data Surface:** System `libsqlite3` (`WAL` mode) paired with non-blocking macOS `kqueue` (`EVFILT_VNODE`) directory watchers and an L2-resident contiguous RAM `I2_S` signature arena (`ram_sigs`), materializing full SQLite metadata only for top-`K` primary-key winners.
   - **Fail-Closed Air-Gap:** Blocks `01_Legal`, `02_Assets`, `Financial`, `juniorcloud-ops`, `juniorcloud-legal`, `.env*`, `.ssh`, `*.pem`, `*.key`, and path traversal at the C `realpath()` boundary; executes `git` read tools via `fork`/`execvp` (`shell=False`).
2. **Tier T0/T1/T2 Python Bridge & Flagstaff 6-Vote Server (`trit_mcp_server.py` + `build/libjunior_trit.dylib`)**
   - Automatically binds `build/libjunior_trit.(dylib|so)` via `ctypes` (`T1`) and falls back cleanly to pure Python (`T0`) if uncompiled.
   - Enforces live Tier `T2` Flagstaff 6-vote `AND` verification (`rate=0.05`, `mint=false`, `socket=false`, `layer_one=false`, `model_pull=false`, `ue5_launch=false`, `bind=127.0.0.1`) and canonical receipt close `sha256(prev || pack || text)[:16]`.
3. **Triton 32-Bit Vectorized GPU Kernel (`kernels/triton_i2s_gemv.py`)**
   - `@triton.autotune` + `@triton.jit` `_triton_i2s_u32_popcount_gemv_kernel` targeting RTX 3060 Ti (Ampere SM86, 32 GB Linux Mint box).
   - Loads coalesced `uint32` words (**16 trits/lane**) and evaluates the Adjacent-Bit-Swap `I2_S` identity via zero-multiply 32-bit register SWAR popcounts, verified bit-exact against `T0` Python and `T1` C11/NEON on `--selftest`.
4. **Zero-Crate `std`-Only Rust Safe FFI & Batch Arena Layer (`rust/`)**
   - `Cargo.toml` carries **zero external crates** (honoring `juniorcloud-stack.md`: no Arrow, Parquet, or Tokio).
   - Combines `#[repr(C, align(64))]` pure-Rust `u64::count_ones()` SWAR64 (`PreparedQuerySwar64`) with safe zero-copy `libjunior_trit_mcp` NEON FFI (`rank_arena`, `gemv_arena_ffi`) and an MCP JSON-RPC 2.0 `stdio` server for `n >= 1e5` (`N = 131,072`) batch workloads.

---

## Observed Hardware Benchmarks (Apple M4 MacBook Air, 16 GB, Single Thread, `-O3 -mcpu=apple-m4`)

All figures below are real monotonic wall-clock measurements from `make gate` (`./bin/bench_trit_c`, `./build/trit_cli --bench 2048`, `kernels/triton_i2s_gemv.py --selftest`, `tests/test_mcp_stdio.py`):

| Workload | Scalar Skip-Zero C11 | 64-bit SWAR Popcount | ARM64 NEON (`dot_neon`) | ARM64 NEON Batch (`gemv`, Reg-Prepped) | Speedup / Throughput |
| --- | --- | --- | --- | --- | --- |
| **`T0` Corpus (`N = 1,024 x 256` trits, 64 KB `I2_S`)** | `0.5962 ms` | `0.0135 ms` | `0.0076 ms` | **`0.0032 ms` (`3.2 us`)** | **188.98x** vs scalar (`3.1 ns/note`) |
| **`n >= 1e5` Gate (`N = 131,072 x 256` trits, 8.0 MB `I2_S` vs 128 MB `FP32`)** | — | `1.7641 ms` (`19.02 GOPS`) | `0.9649 ms` (`34.77 GOPS`) | **`0.4053 ms`** | **`82.80 Ternary GOPS`**, **16.0x** memory cut |
| **Python `T0` vs `T1` Batch `ctypes` (`1,024` notes)** | `1.3197 ms` (Python `T0`) | — | `0.5418 ms` (per-row FFI) | **`0.0045 ms` (`4.5 us`)** | **293.3x** faster than Python `T0` |
| **Winsor-P95 + `junior_absmean` Quantizer (`256` floats -> `64 B`)** | — | — | — | **`3.534 us / note`** | Zero heap allocation (`<= 1024` stack) |
| **2-Stage `[256 x 512]` `I2_S` Code Chunk Embedder** | — | — | — | **`15.486 us / chunk`** | L1-resident `32 KB` ternary projection |
| **MCP `stdio` End-to-End `semantic_search` RPC (15 repos)** | — | — | `1.906 ms` (SQLite scan) | **`0.545 ms` (`545 us`)** | **3.5x** faster via L2 RAM arena + `kqueue` |
| **MCP `stdio` `ping` / `rank_context` RPC** | — | — | — | **`0.041 ms` / `0.115 ms`** | Newline JSON-RPC & `Content-Length` |

---

## Exposed MCP Surface (`bin/junior_trit_mcpd`)

- **14 Tools:** `list_repos`, `get_repo_tree`, `read_file_range`, `get_file_symbols`, `search_code`, `semantic_search`, `rank_context`, `git_status`, `git_diff`, `git_log`, `git_blame`, `get_skill_pins`, `get_ledger`, `propose_context_pack`.
- **First-Class Resources & Templates:** `repo://juniorcloud/agents`, `repo://juniorcloud/ecosystem-map`, `repo://juniorcloud/roadmap`, `repo://juniorcloud/llc-guards`, `repo://juniorcloud/architecture-brief`, `repo://juniorcloud/automation-direction`, `file://{repo}/{path}`, `git://{repo}/head`.
- **Prompts:** `audit_repo_slice`, `pack_ternary_context`.

---

## Build, Verify & One-Line Client Launch

```zsh
# Build C11/NEON binaries + shared libs and run all 6 selftest & benchmark gates (macOS M4 or Linux Mint)
make -C /Users/nico/Documents/JuniorCloud/JuniorHome/kernel/trit_mcp gate

# Optional: build & benchmark zero-crate Rust n >= 1e5 arena harness (when cargo/rustc is installed)
make -C /Users/nico/Documents/JuniorCloud/JuniorHome/kernel/trit_mcp rust
```

### Client MCP Configuration (Antigravity / Continue / Claude Desktop)

```json
{
  "mcpServers": {
    "juniorhome-trit-c": {
      "command": "/Users/nico/Documents/JuniorCloud/JuniorHome/kernel/trit_mcp/bin/junior_trit_mcpd",
      "args": [
        "--workspace",
        "/Users/nico/Documents/JuniorCloud",
        "--db",
        "/Users/nico/Documents/JuniorCloud/.agents/receipts/trit_mcp_index.sqlite3"
      ]
    }
  }
}
```
