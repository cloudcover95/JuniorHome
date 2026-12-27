# Land vs Sea workflow

Protocol: goldend-osai-omega/1

1. Registry pins stay in `config/pin_registry.toml`. Do not add a sea slot.
2. Land-side pins: JuniorOmega, JuniorEngrTools, JuniorClimbs, JuniorDrive.
3. Sea is a domain engine (`JuniorSea`, `bench/landsea/sea_engine.py`). Not a pin.
4. Bench: `python3 kernel/bench/registry_landsea.py`. Report this host. Do not copy M4 numbers.
5. Envelope placement: `goldend.compute_envelope.place`. L3 is goldend only.
6. Protocol agent: `goldend.landsea_swarm.run_landsea`. Not a Grok bot.
7. crispy-mouse is probe-only and off the equity path.
8. model_pull false. Bind 127.0.0.1.
