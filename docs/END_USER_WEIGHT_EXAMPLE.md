# Example: Formulate Weights + Trit Vectors

```python
from kernel.weights.formulate import formulate
from kernel.tritvec.db import insert, search_by_meta
from kernel.tritvec.compiler import compile_spec

# 1. Formulate a tiny local envelope
weights = formulate(
    name="user_tiny",
    layers=[{"in": 32, "out": 64, "name": "fc1"}, {"in": 64, "out": 8, "name": "fc2"}],
    pin="optional_pin_here",
)

# 2. Insert a trit vector
insert("a1b2c3d4", meta={"source": "user_note", "runtime": "notes"})

# 3. Compile
spec = compile_spec(weights, vectors=search_by_meta("runtime", "notes"))
print(spec["weights_id"])
```

All artifacts land under `~/.juniorhome/notes/quant_brain/`. The compiled spec can be passed to the trit MCP kernel or used as a phase-0 fixture.
