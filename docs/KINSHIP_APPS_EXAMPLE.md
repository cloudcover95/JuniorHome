# Kinship Apps Example

```python
from kernel.kinship.apps import (
    workflow_coord,
    research_group,
    agent_seed,
    skill_decoration,
)

wf = workflow_coord("nightly_notes", ["collect", "pack", "receipt"], owner="user")
rg = research_group("phase0", ["alice", "bob"])
seed = agent_seed(["agent_a", "agent_b"], "tritvec_sync")
dec = skill_decoration("fieldcore_tick", "local only")

print(wf["pin"], seed["pin"])
```

Each call writes a Gaia receipt and an Obsidian note. Non-binding.
