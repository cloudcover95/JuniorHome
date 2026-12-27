# Trit pack score / filter / compile roadmap

Date: 2026-12-27. Protocol: goldend-osai-omega/1. Rate 0.05. model_pull false. Bind 127.0.0.1.
Aligned to `ui/desktop.html` tokens. Additive only. No new registry slot.

## Tokens (from desktop)

| Role | Token | Hex |
|------|-------|-----|
| Base | --bg | #0c0f14 |
| Text | --text | #dce3ec |
| Accent | --cyan | #58c4dd |
| Land | --maroon / --gold | #8b2346 / #d4af37 |
| Sea | --sea-purple / --sea-violet / --sea-cyan | #7c4dff / #b78cff / #4fe3d0 |
| Pass | --emerald | #38c982 |
| Warn | --amber | #e2a44b |

## What the module does

`kernel/bench/trit_score_filter.py`

1. Score: Winsor-P95, gamma, trit {-1,0,1}, I2_S hex. Trit energy = non-zero / n.
2. Filter: keep rows whose energy is in [lo, hi]. Default 0.15–0.85. Zero-energy and saturated rows drop.
3. Compile: map domain and layer to a desktop payload. Land → maroon/gold. Sea → purple/violet/cyan. Pass → emerald. Fallback → amber.

No model pull. No C kernel. L0 always. L1 numpy optional, kept only on exact parity.

## Phases

| Phase | Work | Gate |
|-------|------|------|
| 0 | Module + selftest. Desktop token map. | PASS, close recorded. |
| 1 | Wire a read-only payload into the desktop status or a telemetry line. No HTML rewrite. | Token hex matches desktop.css root. |
| 2 | Feed land pins (Omega, EngrTools, Climbs, Drive) and the sea domain envelope through the filter. | No sea registry slot added. |
| 3 | Optional L1 path only when parity holds. | Fallback to L0 on mismatch. |
| 4 | Larger robotics data (Open X-Embodiment slices) only with operator approval. No Gemini weight pull. | model_pull remains false. |

## Constraints

- Home is not a Linux kernel tree.
- Land and Sea are not C kernels. C kernel is goldend only.
- No HID on equity. Watts unmeasured. No M4 numbers on x86 without a rerun.
- Additive only. No pin_registry.toml sea slot.

## Current closes (2026-12-27, `main` `3088698`)

`kernel/bench/trit_score_filter.py` selftest PASS on x86_64 (watts unmeasured): Land close `8328162180324b3d`, sea close `a310437101d52562`, kept 33/40 (7 dropped) for both domains. Canonical Winsor-P95 I2_S, energy-band filter 0.15-0.85 on top, chained close `sha256(prev || pack || note)[:16]`. `docs/ROADMAP.md` records the same closes.

## Pack 80 Horizon Trit-Pack Scoring, Filtering & Inference Math (2026-12-27)

Codified in `kernel/bench/horizon_trit_math.py` (pure stdlib, zero SVD, loopback `127.0.0.1`, `model_pull=false`, `watts_measured=false`, rejected-not-repaired) and wired additively into `kernel/bench/trit_score_filter.py`, `ports/compute_env.py` (`task="horizon_pack80"`), `ports/telemetry_rail.py` (`--horizon-pack80`), `ports/mcp_os_mce_rail.py` (`trinity_horizon_pack80_status`), and `GET /api/trit/horizon`:

- **Bit-plane 2-`bit_count` route key (pack76, bench close `a625c5e3b8c3ab3c`):** `route_key_planes` computes `key = 11*dot - 9*ham = 29*a - 11*d - 9*(ea + eb)` in 2 `bit_count` calls (down from 6), paired with exact energy-bound pruning (`29*min(ea, eb) - 9*(ea + eb)`, pack44 close `a45acba3fd3c442f`).
- **Pure-distance linear matrix scan (pack77, bench close `c4c02b22eb07aaed`):** `2*key = 11*eq - D` with per-coordinate table `DIST_C` and exact early-abandon lower bound `S - 11*rem_qnz` (`query_first` / `ltr` / `rtl`).
- **Across-matrix event-horizon abstention & meteor curriculum (pack79, bench close `ce40169671daa2d9`):** exact across asymmetry `D(q,r) - D(r,q) = 11*(eq - er)`; horizon radius `D_h = 11*eq - 2*g` classifying `inside` / `photon` / `escaped` with monotonic coverage-vs-accuracy abstention (`signal=0` when no row is inside); deterministic kinematic meteor weighting (`meteor_weight` 0.4963 vs full-A 0.5007 at half rows).
- **JuniorMemSys-style inference & curation (pack78, bench close `fdde8c0c0e65883d`):** `topk_exact` (v2 inline bound + 2 `bit_count`s, ~1.90x vs brute sort), greedy skip-oversize `context_pack` (+19.6% records packed), greedy `ham<=20` round-robin `curate_ham_diversity`, and exact near-dupe `delta_etch`.
- **View-space stellation filter (pack80, bench close `ee643d616abfa6f6`):** fixed view-space `stell-02-great-icosa` filter (+0.0283 over base dim32).
- **Measured negative-result guardrails (NOT wired):** no `photon_first` training (0.4078 destroys centroid), no per-row `best_of_10` or `TOP3` fold routing (0.3339 / 0.1925), no serving inference retrieval from deduped training sets (0.3688 vs 0.5209; keep curated set for training diversity only), and no general-store `delta_etch` (near-dupe clusters `ham<=20` only).
