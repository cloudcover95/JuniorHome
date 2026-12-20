# Kinship Pin-Driven Applications

Protocol: goldend-osai-omega/1

## Location

`kernel/kinship/apps.py` (JuniorHome orchestration)

Consumes the general kinship pin pattern from JuniorLLM. Home provides the receipt and Obsidian surface.

## Applications

| Function | Use |
|----------|-----|
| `workflow_coord(name, steps, owner)` | End-user workflow coordination |
| `research_group(name, members)` | Research group with member pins |
| `agent_seed(agents, context)` | Multi-agent agreement seed |
| `skill_decoration(skill, note)` | Skill-pin utility decoration |

All non-binding, non-custodial. Each lands a Gaia receipt and an Obsidian note under `~/.juniorhome/notes/quant_brain/kinship_apps/`.

## Stack

- JuniorLLM owns the base kinship pin primitive.
- JuniorHome owns the application orchestration and vault.
- Six runtimes can call these apps; no new core runtime.
- No model pull.
