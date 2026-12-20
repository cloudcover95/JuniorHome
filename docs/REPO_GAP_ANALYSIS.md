# Repo Gap Analysis vs Developed Capabilities

Protocol: goldend-osai-omega/1  
Date: 2026-12-20

## Capabilities already in JuniorHome

- Trit MCP kernel (C11/NEON/SWAR, stdio MCP, air-gap)
- Harness adapter + Gaia receipt emitter
- Privilege-split gate (TradeIntent / deterministic gate / least-privilege execution)
- Quant-brain Obsidian vault, groupings, utility hooks
- Gaia mesh consensus
- Rust concurrent trit pack (zero-crate)
- Prototype test bench
- Icosahedron golden-rectangle trit-pack math
- Pin-driven layer (skill pins, fixtures, agreement seeds)
- Envelope builder (local model / automation / bot specs)
- End-user weight formulation + tritvec DB / index / compiler
- Adjacent quantizers (per-channel, group-wise)
- Local edge-native model writer
- JuniorCloud SDK compiler (IR, lower, pipeline)
- Goldend MLIR-style dialects + homogeneous identity
- Dialect terraform (phase 0 / 1)
- Engine runtime mapping (Fetch → notes, Drive → cad, Python → os)

## Repos with thin pointers already

JuniorLLM, JuniorOmega, JuniorStock, JuniorQuant, web3node, JuniorFetch, JuniorDrive, JuniorPython-Suite

## Repos still missing pointers / integration notes

| Repo | Natural mapping | Missing |
|------|-----------------|---------|
| JuniorMemSys-Suite | notes + tritvec | Pointer to tritvec DB / index; memory palace vectors can land in tritvec |
| JuniorAGI_SDK / AGI_SDK | os + dialects | Pointer to dialect identity and local model writer |
| BitNet-mlx | trit kernel | Pointer to I2_S pack / adjacent quantizers (per-channel, group-wise) |
| JuniorClimbs | notes / os | Pointer to Obsidian groups + Gaia receipts for local ops |
| JuniorCoach | notes | Same |
| JuniorSOL / JuniorSolana | web3node decouple | Pointer to equity/on-chain decouple note (already in web3node) |
| JuniorEngrTools | cad | Pointer to cad runtime + optional drive module |
| JuniorPoker | os (local game) | Pointer to optional consumer pattern (like FrameForge) |
| JuniorPiThon / JuniorPiPython | os | Pointer to python_adapter |
| crispy-mouse | os / media | Pointer to HMI notes under os; no HID for equity |
| stocksnode | stock | Pointer to privilege-split + quant-brain vault |
| FrameForge / FrameForge2D | optional consumer | Already harvested; can add dialect note if desired |

## Not found

- StoneField — no public repo
- JCLLCDrive — covered by JuniorDrive

## Recommended next additive steps

1. Add one-line HOME pointers to the repos in the table above.
2. Keep all new engines as modules under the existing six runtimes.
3. Route any new vectors through tritvec; route any new audit through Gaia mesh.

No new core runtimes required.
