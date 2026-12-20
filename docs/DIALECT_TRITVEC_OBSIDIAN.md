# Dialect Terraform → Tritvec Obsidian Brain

Protocol: goldend-osai-omega/1

Phase-1 dialect lowering writes:

- A tritvec entry (`tritvec.jsonl`) with runtime + phase meta
- An Obsidian note under the matching group (`runtime/`, `dialects/`, etc.)
- A Gaia receipt
- A line in `dialect_terraform.jsonl`

The Obsidian vault (`~/.juniorhome/notes/quant_brain/`) is the human-readable brain; the tritvec DB is the machine-readable index; the Gaia mesh is the audit trail.

Home six runtimes can call `kernel/terraform/dialects/phase1_lower.py` to terraform a workflow into that brain.
