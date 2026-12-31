# Services across the automative development cycle

Audit date 2026-12-30, evidence measured-here. Full document
with tech sheet: JuniorAssets `docs/SERVICES_WORKFLOWS128.md`;
machine-readable cull manifest: JuniorAssets
`archive/legacy_2026/ARCHIVE_INDEX.json` (index body sha256
`1176f18ac6117c459259520a7fcd1f2c9efd69ae836f2de27ee2f0d7a7cd1d76`).
MIT.

## Protocol (tech sheet summary)

`goldend-osai-omega/1`, rate 0.05, loopback 127.0.0.1 only.
Flags false: mint/socket/fetch/model_pull/ue5_launch/ml_kem/
train. `close_256` authoritative, `close` display alias only,
no wall-clock/float in seals, normalized close shape for new
records. `junior_absmean` frozen; gaia I2_S internal 0x24,
MS export-only 0x49 labelled; trit-only, JUNIOR_SVD=0.
Flagstaff 6-vote AND fail-closed; Chronos canonical; MCE
strand-qualified. Registry 28 slots / 22 pin:live, parity on
parsed cores, divergences reported never flipped. Native code
behind capability probe; Python stdlib oracle, C11 production
licensed by bit-exact parity + probe.

## Scheduler spine (5+1, Drive-pack-only)

Zero automated git commits since 2026-12-30ff; git only on
explicit operator release cut from a verified Drive pack.
compile-swarm (stage only), pack-chain (sole builder, guard
v4, MANIFEST-<stem>.json, close_256 chain), drive-deploy
(sole Drive publisher, flat MANIFEST + LATEST_PACK_POINTER.md
sidecars, verify size/MD5/SHA-256, never public-share/delete),
trit-kernel (stage only), daily-audit (read-only),
weekly-chief. Sixteen lanes paused, definitions archived
byte-exact, reversible, nothing deleted. Guard v4: landed =
chat-confirmed OR Drive-verified exact archive; email off.

## Advance seal bots — census and cull contract

Pin-driven bots seal one local fact per dated file (probe-only,
rate 0.05). Census at main `ad85c34`: 2,923 Python files /
332,016 LOC; advance/seal family **1,439 files (49.2%) /
191,760 LOC (57.8%)** (scripts 618, root 421, web3node 355,
ports 44, src 1). Largest: i2sd 235, juniorctl skill-pin 205,
gguf 205, ue5 gate 142, asahi_mlx 135. Non-advance core:
1,484 files / 140,256 LOC.

Cull contract: move the family to `archive/legacy_2026/`, one
directory per category, ARCHIVE_INDEX.json mapping old path
-> archive path -> sha256. Archive, never delete; legacy
verifiers stay read-only in `kernel/tag/sha_tag.py`;
pyproject exposes only the stdlib-first core
(dependencies = []).

Honest route: push-files cannot move ~1,439 files and no cull
is faked. Execution is one explicit operator release cut —
local `git mv` (operator machine / Antigravity M4) or GitHub
tree-API commit — using the JuniorAssets index as manifest.
Seal bots stop minting dated files per tick; each family's
invariant moves to one parametrized probe sealed into the
canonical ledger.
