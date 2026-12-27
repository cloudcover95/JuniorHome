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
