# Example: Write a Local Edge-Native Model

```python
from kernel.models.local_writer import write_local_model

envelope = write_local_model(
    name="user_notes_retriever",
    layers=[
        {"in": 64, "out": 128, "name": "fc1"},
        {"in": 128, "out": 32, "name": "fc2"},
    ],
    pin="optional_agreement_seed",
    quant="groupwise",
)
print(envelope["weights_id"])
```

The envelope lands in `~/.juniorhome/notes/quant_brain/models/` and is appended to the pin ledger. It can be handed to the trit MCP kernel or used as a phase-0 fixture.
