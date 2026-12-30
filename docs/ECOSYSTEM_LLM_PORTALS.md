# JuniorCloud LLC — LLM Portal Status (portal_harness120 / rope_harness120)

## What the portals ARE (as of 2026-12-30)
The three portals are MCP local-model inference injection
hooks, implemented in goldend portal_harness120 and braided
through the MCE strands by rope_harness120 (web3node
inference mirrors). Portal names are ADAPTATION TARGETS —
they name the external model family a portal adapts toward.
No external weights are present, pulled, or claimed:
model_pull=false. A portal with no registered local backend
reports backend="absent" and falls back to the deterministic
Track C. The JuniorLLM overlay remains absent (slot=None).

## Router flow (implemented, tested)
1. JuniorGuard safety classifier runs first on every
   request (injection / wildcard-bind / force-push veto,
   fail-closed).
2. Portal selection by task shape:
   - long-horizon / high-stakes -> Safety Portal
   - long-context / MoE -> JuniorPortal-K3
   - default -> JuniorGemma-4
3. Injection into registered LOCAL backends only (Track A);
   gated external teacher labels are Track B (names only);
   no silent A/B cross-fallback.
4. Fallback to the deterministic manifold (Track C).

### 1. JuniorPortal-K3 (adaptation target: Moonshot Kimi K3)
Target profile: open MoE, long-context/MoE routing.
Status: hook + selection live; backend absent (Track C).

### 2. JuniorLLM Safety Portal (long-horizon rigid)
Behavioral/architectural adaptation target (no public
weights). Status: the guard + selection side is the
implemented surface; backend absent (Track C).

### 3. JuniorGemma-4 (adaptation target: Google Gemma)
Gemma weights are openly available under the Gemma Terms
of Use (not Apache 2.0 — corrected 2026-12-30).
Status: hook + selection live; backend absent (Track C).

## Shared foundation
BitNet 1.58 ternary core (model_stack120: tokenizer/vocab/
parser, RoPE, ternary projection, nibble4 packing + norm,
residual/bypass pipes), JUNIOR_SVD=0, TDA trit-only,
goldend-osai-omega/1, Flagstaff 6-vote AND, loopback only.

## History note
The 2026-07-28 version of this doc described the portals
as completed production wiring inside JuniorLLM. That
framing was ahead of the codebase and is superseded by
this version; the harness above is the real surface.
