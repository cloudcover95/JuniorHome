# SVD_REDUNDANCY120 — cull manifest

Rule (Cloud 2026-12-30): cull SVD code unless accepted by gate,
not calls. Accepted = JUNIOR_SVD gate mentions, audit docs, the
goldend forbidden-token scanner and its tests. Everything else
with an SVD call surface is copied verbatim into
bench/svd_archive120/ as the redundancy record; originals in
module repos are NOT deleted from this VM — per-repo cull
commits follow Cloud direction repo by repo.

| module | file | disposition |
|---|---|---|
| JuniorHome | repos/JuniorHome/docs/ENGINE_PLATE.md | ACCEPTED (audit documentation) |
| JuniorHome | repos/JuniorHome/docs/SVD_AUDIT.md | ACCEPTED (audit documentation) |
| JuniorHome | repos/JuniorHome/kernel/engines/omni_svd_tda.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/kernel/ui/desktop_server.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/src/physiomanifold/tda_svd_core/manifold_collapse.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/web3node/bench_web3node.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/web3node/ph_infer.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/web3node/rsvd_metal.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/web3node/svd_metal.py | CULLED to redundancy archive (ungated call surface) |
| JuniorHome | repos/JuniorHome/web3node/svd_residual_tick.py | CULLED to redundancy archive (ungated call surface) |
| BitNet-mlx | repos/BitNet-mlx/src/inference/proprietary_blackbox.py | CULLED to redundancy archive (ungated call surface) |
| BitNet-mlx | repos/BitNet-mlx/src/quantization/manifold_quantizer.py | CULLED to redundancy archive (ungated call surface) |
| JuniorMemSys-Suite | repos/JuniorMemSys-Suite/junior_memsys_suite/core/omni_math_fallback.py | CULLED to redundancy archive (ungated call surface) |
| JuniorClimbs | repos/JuniorClimbs/core/spatial_automata.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/sdk.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/blackbox/strategy_container.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/math/omni_math.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/pipelines/market_mesh_harvester.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/security/mempool_anomaly.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/src/juniorstock/core/jc_omni/mlx_manifold.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/src/juniorstock/engines/swarm/consensus_graph.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/src/juniorstock/engines/swarm/trading_agents.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/src/physiomanifold/tda_svd_core/koopman_market.py | CULLED to redundancy archive (ungated call surface) |
| JuniorStock | repos/JuniorStock/src/physiomanifold/tda_svd_core/manifold_collapse.py | CULLED to redundancy archive (ungated call surface) |
| JuniorQuant | repos/JuniorQuant/.secure_vault/jc_quant/core/atml_modulator.py | CULLED to redundancy archive (ungated call surface) |
| stocksnode | repos/stocksnode/src/jc_omni/sov_omni_kernel.py | CULLED to redundancy archive (ungated call surface) |
| web3node | repos/web3node/JuniorCloud_Omni/jc_omni/jcllc_profit_simulator.py | CULLED to redundancy archive (ungated call surface) |
| web3node | repos/web3node/JuniorCloud_Omni/jc_omni/omni_math.py | CULLED to redundancy archive (ungated call surface) |
| web3node | repos/web3node/JuniorCloud_Omni/jc_omni/r1_environment.py | CULLED to redundancy archive (ungated call surface) |
| JuniorAGI_SDK | repos/JuniorAGI_SDK/ARCHITECTURE.md | CULLED to redundancy archive (ungated call surface) |
| JuniorAGI_SDK | repos/JuniorAGI_SDK/src/junioragi/reflection_engine.py | CULLED to redundancy archive (ungated call surface) |
| JuniorDrive | repos/JuniorDrive/docs/SVD_RINSE.md | ACCEPTED (audit documentation) |
| JuniorPython-Suite | repos/JuniorPython-Suite/tools/11_data_manifold.py | CULLED to redundancy archive (ungated call surface) |
| JuniorPython-Suite | repos/JuniorPython-Suite/tools/22_mlx_compiler.py | CULLED to redundancy archive (ungated call surface) |
| goldend | goldend/goldend/ecosystem.py | ACCEPTED (gate/scanner/tests, not a call path) |
| goldend | goldend/tests/test_blackbox.py | ACCEPTED (gate/scanner/tests, not a call path) |
| goldend | goldend/tests/test_omni_legacy117.py | ACCEPTED (gate/scanner/tests, not a call path) |

## MemSys x goldend optimization check (2026-12-30)
- goldend suite re-run this slice (see stage report).
- MemSys two-stage rerank (0.5315 candidate) + I2_S 8x embedding
  arithmetic from memsys_bitnet120 stand; no new regression.
- Optimization gaps carried from QUANT_AUDIT120: STARS layouts
  goldend-only, junior_absmean in 5/28 modules, Tanimoto in
  goldend only on own surface.
