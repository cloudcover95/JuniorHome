# Land vs Sea swarm

Protocol: goldend-osai-omega/1

Not a Grok bot. The protocol agent lives in goldend:

```python
from goldend.landsea_swarm import run_landsea
run_landsea("shoreline handoff")
```

Peers: land_hephaestus, sea_poseidon, shoreline_bridge, trit_infer, chronus_critic.

- C trit kernel is goldend, not Land or Sea
- Land and Sea are Python domain engines
- Home is the session. It does not own the kernel
- No HID on equity. model_pull false
