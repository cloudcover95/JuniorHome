# Weekly audit 2026-11-30 17:09 MST

TZ America/Denver. Owner cloudcover95. Loopback only. No product work. No deletes. No .github.
Window: 2026-11-23 → 2026-11-30.
Dual autonomy: LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.

## Automations (live list)

Six active, APP_ONLY. Overnight is a pre-window guard (01:00), 19:00 is an evening guard.

| name | schedule | note |
|------|----------|------|
| junioros-core-weekly | Sat 11:00 Denver | weekly core check |
| omega-obj-weekly | Sat 10:00 Denver | weekly Omega |
| JuniorCloud weekly audit | Mon 17:00 Denver | this run; writes docs/WEEKLY_AUDIT.md |
| JuniorCloud daily audit | daily 16:45 Denver | daily table; AUTOMATION_AUDIT.md |
| JuniorCloud slot 19:00 | daily 19:00 Denver | evening guard |
| JuniorCloud overnight build | daily 01:00 Denver | pre-window guard |

No 07:00 or 13:00 in catalog. Do not recreate paused slots. LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05. Overnight is a pre-window guard. 19:00 is an evening guard.

## GitHub last 7 days

JuniorHome tip `e854ff17` (2026-12-01 00:07 UTC) scripts: advance i2sd userspace 127.0.0.1:8767 named ROADMAP #3. Numerous advance_*.py scripts for ROADMAP order items (T13+ juniorctl skill-pin height overnight owns, GGUF operator sets JUNIOR_GGUF bots do not download, i2sd userspace 127.0.0.1:8767 no docker.sock, Asahi MLX probe only from automations, bitnetd 127.0.0.1:8765, JuniorOS overlay, Not this roadmap 0.0.0.0 SaaS/4B pulls/MP/KAYA/second bot, ledger waves 02:05/05:05/10:05/14:05, daily automation audit 2026-11-30 16:45 MST tip a70e7f1). All additive, opt-in AntiCon, one trit pack, base rate 0.05, pool held, mint false, socket false, no model pull, no UE boot, stdlib only, loopback.

JuniorLLM tip `e11032d6` (2026-11-30 22:18 UTC) vault: 2026-11-30_1448 group-blocked t4 decode + K-blocked prefill (viable on memory, misses <=1.0x decode). Many osai vault benches on group-blocked t4 / in-place shared layer / arithmetic base-3 unpack / lean per-worker arena / tm4 decode + 4-trit LUT-expand / T-MAC 4-trit uint8 / 64-row sub-ranges / shrunk kernel scratch / chunked prefill / end-to-end request (mix of viable on memory and not-viable as improvement). Rails additions (onepush offline no-force, one-shallow-clone git log guard, nolaunch no Metro/UE5). Loopback only, rate 0.05, no model pull, no remote script.

Public repos: 26. Compute stays pointed at Home + JuniorLLM.

## Shipped

- Daily AUTOMATION_AUDIT.md updates through 2026-11-30 16:45 MST (tip a70e7f1).
- Multiple advance_ scripts on JuniorHome advancing ROADMAP order items (T13+, GGUF operator, i2sd userspace, Asahi MLX probe, bitnetd loopback, overlays, guards, paused slots do not recreate).
- JuniorLLM OSai vault benches and rails for live beta / overlay (trit packing / arena / LUT / chunked viability checks, offline guards).
- Guards held: loopback only, no .github, no deletes, no remote script exec, dual autonomy windows, no product work started.
- This WEEKLY_AUDIT.md additive section.

## Skipped

- New product features beyond named ROADMAP advances.
- Recreating missing 07:00/13:00 slots (audit does not create; paused per ROADMAP).
- Any model pulls, GGUF downloads by bots, UE5 launches, docker.sock, public binds, force-push, deletes.
- Starting product work outside the audit. Do not skip because a tip is recent. No remote script download/execute.

## Gaps

1. llama GGUF still operator-set only (JUNIOR_GGUF); bots do not download. Expected.
2. 07:00 and 13:00 slots absent from catalog; paused per ROADMAP. Capacity plan incomplete vs original four-slot intent.
3. Stale nextRun times in automation UI vs actual fires (common across slots).
4. Additive probes / handshakes / advance_ scripts continue; full end-to-end JuniorOS overlay integration remains open. Mix of viable (memory) and not-viable (speed/decode) benches.
5. Dual autonomy windows enforced; personal quant waves logged as idle / timeline entries in ledger.
