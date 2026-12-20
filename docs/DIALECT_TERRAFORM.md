# Dialect Terraform

Protocol: goldend-osai-omega/1

## Purpose

Bring the goldend MLIR-style dialects into the same phase-gated layout used by Terraforms / `rd/terraform_pack/training/`, and land their outputs in the tritvec Obsidian brain.

## Phases

| Phase | Scope | Output |
|-------|-------|--------|
| 0 | Inventory + identity stability | Dialect ops emit stable signature hashes; fixture close matches |
| 1 | Small ablation | Home workflow → trit/tritvec lowering on repo-scale data; receipts in Gaia mesh |
| 2+ | External compute | Operator-gated. Not run locally. |

Phase 0 and small phase 1 stay on-device. Larger phases remain marked for approval.

## Layout

```
kernel/terraform/dialects/
  phase0_identity.py      # stable identity fixture
  phase1_lower.py         # small lowering ablation
  README.md
```

Results append to:
- `~/.juniorhome/gaia_mesh/dialect_terraform.jsonl`
- Obsidian groups under `~/.juniorhome/notes/quant_brain/` (`dialects/`, `tritvec/`, `runtime/`)

## Integration

- Dialect identity → tritvec insert (optional vector + meta)
- Successful lowering → Obsidian note + Gaia receipt
- Pin ledger records the phase and close
- Home six runtimes can request a dialect terraform tick

## Constraints

- model_pull: false
- loopback only
- Additive. Existing kernels and gates unchanged.
