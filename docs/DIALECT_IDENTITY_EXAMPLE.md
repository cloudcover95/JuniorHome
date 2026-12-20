# Dialect Identity Example

```python
from kernel.dialects.ops import home_infer, trit_i2s_gemv
from kernel.dialects.identity import same_identity, is_refinement
from kernel.dialects.lower_home import lower_home_infer

env = {
    "layers": [{"name": "fc1", "in": 64, "out": 128}],
    "quant": "winsor_p95",
    "vector_count": 0,
}
ops = lower_home_infer(env)
print(ops[0]["identity"])

# trit.i2s_gemv is a declared refinement of home.infer
parent = home_infer("env123")
child = trit_i2s_gemv("fc1", 64, 128)
print(is_refinement(child["identity"], parent["identity"]))
```

Identity is backend-agnostic. The same high-level meaning can lower to Python T0 or the C kernel while the signature hash stays stable.
