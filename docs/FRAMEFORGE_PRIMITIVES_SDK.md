# FrameForge / FrameForge2D Primitives → JuniorCloud SDK & JuniorHome

Protocol: goldend-osai-omega/1  
Status: harvested local-compute features only (not a standalone game kernel)

FrameForge and FrameForge2D contribute seven local-compute primitives that map directly onto JuniorHome's six runtimes (`vault`, `media`, `notes`, `stock`, `cad`, `os`) and the broader SDK without adding cloud, GPU, or third-party library dependencies.

## Primitive Map

| Primitive | Local-Compute Trait | SDK / JuniorHome Application |
|-----------|---------------------|------------------------------|
| Skip-Zero Ternary Intent (`trit(v, -0.2, 0.2)`) | Zero continuous float multiplies on the `trit=true` hot path; BitNet scores CPU intent only | Discrete policy/action quantization for JuniorLLM, BitNet-mlx, crispy-mouse HMI, FieldCore ticks |
| Fixed-Step 60 Hz Integer Integrator (`FP_SHIFT=6`) | Bit-exact deterministic stepping; shift-based decay | Reproducible multi-agent rollout, regression soak, replay auditing across os, media, AGI_SDK, trit-grok |
| Zero-Heap Flat State Layout | Stack-allocated platform arrays, flat `int32_t` body structs, zero per-frame allocs | Scales into optional T1 C batch stepper for n≥1e5 sweeps on the 45W / M4 envelope |
| Swept AABB & Legal-Floor Bounds (`-232/232/212/-128`) | Pure-integer collision and boundary checks | Spatial constraint solver for cad DXF guards, JuniorOmega bounds, JuniorClimbs clearance |
| Knockback Decay & LIF Threshold Integrator | Pure-Python impulse-decay and LIF wake thresholds | Event-driven anomaly scoring in stock, alert hysteresis in notes/vault, agentic wake triggers |
| Strict Sim / Render Decoupling | Headless sim isolated from rendering (`ue5_launch: false`) | Heavy stepping stays inside trit_mcp; JuniorHome UI remains a thin 127.0.0.1 viewport |
| OSai Golden Verifiers & I2_S State Traces | Winsor-P95 → trit {-1,0,1} → I2_S hex + hashlib receipts | Plugs into goldend-osai-omega/1 and `~/.juniorhome/gaia_mesh/*.jsonl` for offline replay |

## Architectural Properties

1. **3-way bit-exact parity**: Python T0, optional C T1, and browser JS share identical `FP_SHIFT=6` signed right-shift arithmetic.
2. **MCP-native compute bus**: Exposed over stdio JSON-RPC from `trit_mcp` to any JuniorHome runtime without a browser or Unreal Editor.
3. **Stdlib-lean portability**: Python stdlib-only and plain Canvas means any cloudcover95 repo can import the math or state-machine primitives with zero venv overhead.

These remain optional consumers of the trit MCP kernel. The kernel and trit-grok CLI flip stay centered on JuniorHome and the full JuniorCloud SDK.
