# Compiler Pipeline Example

```python
from kernel.compiler.pipeline import compile_workflow

result = compile_workflow(
    name="user_notes_retriever",
    layers=[
        {"in": 64, "out": 128, "name": "fc1"},
        {"in": 128, "out": 32, "name": "fc2"},
    ],
    quant="winsor_p95",
    pin="optional_pin",
)
print(result["lowered"]["close"])
print(result["gaia_close"])
```

The lowered op sequence is written under `~/.juniorhome/notes/quant_brain/compiler/` and a Gaia receipt is emitted. Phase-0 fixtures can assert that the close is stable.
