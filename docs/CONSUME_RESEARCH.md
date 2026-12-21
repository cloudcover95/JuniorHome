# Consume Research Payload

Protocol: goldend-osai-omega/1

`kernel/stock/consume_research.py`

- Skips HOLD / zero qty
- Otherwise runs paper-gate runtime and tritvec ingest
- Forces `hardware_allowed: false`

No broker. No model pull.
