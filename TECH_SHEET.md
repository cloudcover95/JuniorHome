# JuniorHome — Tech Sheet
<!-- adroit-equal: MIT where LICENSE present; loopback-only; goldend-osai-omega/1 -->
| Field | Value |
|---|---|
| Slot / plane / role | 1 / os / index |
| Pin / image | pin:live / lean |
| Registry binding | `kernel/runtimes/orchestrator.py ui/desktop.html ports/osai` |
| Protocol | `goldend-osai-omega/1` rate `0.05` bind `127.0.0.1` |
| Flags | mint/socket/fetch/model_pull/ue5_launch/ml_kem = false |
| Python files / test files | 2637 / 24 |
| README bytes | 3632 |
| LICENSE file | present |
| Gaia modules | `brain/gaia_bus.py`, `ports/gaia_proto.py`, `scripts/advance_deck_controls_gaia_helper_separate_named.py`, `scripts/climbs_gaia_prod.py`, `scripts/gaia_dash_prod.py` |

## Run / test (verified paths, not executed here)
- Entry candidates: `README.md`, `SECURITY.md`, `advance_asahi_mlx_named_20261215.py`, `advance_asahi_mlx_probe_only_local_arch_named_20261218.py`, `advance_asahi_mlx_probe_only_local_arch_seal_named_20261221.py`, `advance_asahi_mlx_probe_only_local_cpu_count_seal_named_20261223.py`, `advance_asahi_mlx_probe_only_local_machine_processor_seal_named_20261224.py`, `advance_asahi_mlx_probe_only_local_machine_seal_named_20261220.py`, `advance_asahi_mlx_probe_only_local_machine_seal_named_20261223.py`, `advance_asahi_mlx_probe_only_local_os_release_seal_named_20261220.py`, `advance_asahi_mlx_probe_only_local_platform_node_seal_named_20261224.py`, `advance_asahi_mlx_probe_only_local_platform_score_named_20261219.py`
- Tests: `catalog/test_catalog.py`, `junioros/tests/test_thermal_power_governor.py`, `kernel/tests/test_linux_kernel_infra.py`, `kernel/trit_mcp/tests/test_mcp_stdio.py`, `native/tests/test_depth_core.py`, `native/tests/test_jhcore.py`
- Test cmd: `python3 -m pytest -q` if pytest installed, else sandbox swarm plane vote.
- Serve: loopback only; never 0.0.0.0. Transient self-check, kill after.

## Honest labels
- Watts measured=false unless wall-measured on named host.
- I2_S internal gaia mapping (-1→10,0→00,+1→01 LSB-first); MS mapping only at GGUF/bitnetd export.
- No commits from automation; milestone pack/email deployment.
