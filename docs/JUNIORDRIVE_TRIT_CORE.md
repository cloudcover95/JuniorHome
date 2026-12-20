# JuniorDrive Trit Kinematic Core

Protocol: goldend-osai-omega/1

JuniorDrive `core/trit_kinematic.py` replaces the previous SVD mesh path with Winsor-P95 → trit → I2_S packing and an active-trit structural score.

- No scipy SVD
- Packs are compatible with the trit MCP kernel and tritvec DB
- Telemetry continues to map into the **cad** runtime via `kernel/engines/drive_adapter.py`

Full gym / PPO / ONNX paths remain operator-local.
