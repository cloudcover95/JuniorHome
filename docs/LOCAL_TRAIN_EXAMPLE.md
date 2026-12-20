# Local Train + Distill Example

```python
from kernel.train.tiny_trainer import train_tiny
from kernel.train.distill_local import distill_checkpoint

# Phase-0: train on user data
data = [
    ([0.1, -0.2, 0.3, 0.0], [1.0, 0.0]),
    ([0.5, 0.1, -0.4, 0.2], [0.0, 1.0]),
]
result = train_tiny("user_tiny", data, hidden=8, steps=30)
print(result)

# Distill a checkpoint already on disk
# distill_checkpoint("/path/to/local_weights.json", name="from_disk")
```

Both stay local. No model pull.
