# Security Policy

SPDX-License-Identifier: MIT

## Posture

- Loopback only: services bind `127.0.0.1`. Binding
  `0.0.0.0` is rejected by protocol invariant.
- `docker.sock` access is rejected; no Docker default.
- Hard flags stay false: `mint`, `socket`, `fetch`,
  `model_pull`, `ue5_launch`, `ml_kem`, `train`.
- Secrets never enter the tree: the local pre-commit
  hook (`scripts/hooks/pre-commit`, enabled via
  `scripts/setup_hooks.sh`) scans staged files for
  credential patterns before every commit.
- Air-gapped areas (`01_Legal/`, `02_Assets/`,
  `Financial/`) are out of scope for tooling traversal.

## Reporting

Report vulnerabilities through GitHub's private
vulnerability reporting on this repository
(Security -> Report a vulnerability). No public issues
for security reports.
