# Security Policy — JuniorHome (`cloudcover95`)

## Local-First & Fail-Closed Posture
- **Loopback Only:** All local services, RPC bridges, and userspace hooks bind strictly to `127.0.0.1`. External interface binds are prohibited.
- **Zero Untrusted Remote Execution:** Automatic weight downloads (`model_pull: false`), piped remote scripts, and `docker.sock` mounts are disabled across all tiers (`T0`–`T3`).
- **Locked Runtime Flags:** `mint: false`, `socket: false`, `layer_one: false`, `ue5_launch: false`, `ml_kem: false`, `rate: 0.05`, `pool: held`.
- **Cryptographic Receipts:** State transitions require real 6-vote Flagstaff AND verification and canonical `sha256(prev || pack || text)[:16]` structured close receipts (`goldend-osai-omega/1`).
- **Air-Gap Isolation:** Private LLC directories and credentials are never read, staged, or committed.

## Verification
Run the deterministic local verification gate before committing or merging:

```bash
make gate
```

## Reporting Issues
Report security or invariant concerns directly to JuniorCloud LLC (`cloudcover95`) via GitHub private vulnerability reporting on `github.com/cloudcover95/JuniorHome`.
