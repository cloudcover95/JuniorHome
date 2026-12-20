# Trit MCP Kernel — Phase 0 Foundation

Local-first MCP server skeleton for the JuniorCloud full stack.

## Protocol
- goldend-osai-omega/1
- Loopback 127.0.0.1 only
- No sockets opened by default
- mint false, socket false, no model pull, no UE boot

## Files (additive)
- `.trit/mcp.toml` — project-scoped config
- `trit_mcp/kernel_core.py` — Winsor-P95 → trit → I2_S packing
- `trit_mcp/server_stdio.py` — minimal stdio MCP (ping, rank_context stub, invoke_harness stub)

## Next
- Port highest-value harnesses (JuniorLLM FieldCore, OSai goldens, FrameForge devolved kernel)
- Wire receipts into `~/.juniorhome/gaia_mesh/*.jsonl`
- Add real C kernel for junior_absmean / ff_trit_step under rails/linux (optional .so)
- Flip community grok-cli to trit backend once Phase 1 surface is live

All changes additive. Existing advance_*.py seals and probes untouched.
