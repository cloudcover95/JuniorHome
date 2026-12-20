# Gaia Receipt Standard

Protocol: goldend-osai-omega/1

## Required fields

Every Gaia receipt (JSONL line under `~/.juniorhome/gaia_mesh/`) must include:

| Field | Type | Rule |
|-------|------|------|
| `ts` | float | Unix time |
| `note` | string | Short human-readable |
| `close` | string | 16-hex SHA-256 over canonical material |
| `protocol` | string | `goldend-osai-omega/1` |
| `model_pull` | bool | Must be `false` |

## Optional but recommended

- `prev` — previous close for chaining
- `pack` — I2_S hex if a trit pack is involved
- `pin` — kinship or skill pin if the action is pin-driven
- `runtime` — one of the six Home runtimes

## Close computation

```
close = sha256(canonical_json(material))[:16]
```

Canonical material is sorted-key JSON of the semantic payload (excluding `close` itself).

## Emitter

`kernel/trit_mcp/gaia_receipt_emitter.py` remains the canonical writer. New surfaces should call it rather than writing mesh files directly.
