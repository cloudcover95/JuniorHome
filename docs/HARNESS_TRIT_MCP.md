# Home Harness Wiring for trit MCP Kernel

Protocol: goldend-osai-omega/1  
Status: additive adapter landed

Existing JuniorHome harnesses (alongside the six runtimes: vault, media, notes, stock, cad, os) should call the new trit MCP kernel instead of older bitnetd or ad-hoc local endpoints.

## Adapter

`kernel/trit_mcp/harness_adapter.py` provides:

- `ping()`
- `rank_context(query, repo=None, max_hits=8)`
- `invoke_tool(name, args)`
- `home_runtime_tick(runtime)` — thin wrapper for the six runtimes

It prefers the compiled `bin/junior_trit_mcpd` and falls back to the Python bridge.

## Integration points

| Harness / module | Suggested call |
|------------------|----------------|
| juniorhome.runtime_tick | `home_runtime_tick("os")` (or vault/media/notes/stock/cad) |
| osai.goldens_audit | `invoke_tool("osai.goldens_audit", {})` |
| goldend.handshake | `invoke_tool("goldend.handshake", {})` |
| juniorllm.fieldcore | `rank_context(...)` or `invoke_tool("juniorllm.fieldcore", ...)` |
| junioromega.gaia_tick | `invoke_tool("junioromega.gaia_tick", {})` |
| terraforms.stage_ablation | `invoke_tool("terraforms.stage_ablation", {})` |

All calls stay on 127.0.0.1 / stdio. No model pull, no socket bind, mint=false.

## Next additive patches

- Land remaining `mcp_server.c` and `trit_mcp_server.py` so the adapter has a live binary.
- Emit Gaia-mesh receipts after each harness tick.
- Keep air-gap and Flagstaff 6-vote gates intact.
