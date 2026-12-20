# Pin-Driven Security Defaults

Protocol: goldend-osai-omega/1

## Defaults (applied unless explicitly overridden by operator)

| Flag | Default | Meaning |
|------|---------|---------|
| `binding` | `false` | Pin does not create a binding obligation |
| `custodial` | `false` | No custody of third-party funds or assets |
| `model_pull` | `false` | No remote model download |
| `mint` | `false` | No token mint |
| `socket` | `false` | No external socket; loopback / stdio only |
| `rate` | `0.05` | Compatibility marker |
| `paper` | `true` | Research / paper path unless operator toggles |

## Pin derivation

```
pin = sha256(f"{domain}|{name}|{relation}")[:16]
```

Domain separates use cases (`workflow`, `research`, `agent`, `skill`, etc.).

## Enforcement

`kernel/kinship/defaults.py` supplies `secure_entry()` which injects the defaults into any pin-driven payload before it is receipted.

Kinship apps and future pin surfaces should pass through `secure_entry()` before calling the Gaia emitter.
