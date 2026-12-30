# SPDX-License-Identifier: MIT
"""kernel.plugins — open-source plugin contract for
JuniorHome, shaped after the JuniorEats plugin
(ingest options -> validate against a declared spec
-> seal a receipt -> pool into kernel.ledgers).
Each plugin is one stdlib module exposing OPTIONS and
run(payload) -> dict. Fail-closed: unknown options
are rejected, never ignored. Plugins never fetch,
never pull, never phone home."""
