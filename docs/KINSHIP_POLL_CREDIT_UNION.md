# Goldend Kinship-Style Polling (Research Credit-Union Model)

Protocol: goldend-osai-omega/1

## What it is

A local, non-binding simulation of member relations and community polls for research purposes. Uses kinship-style pins (name + relation → stable pin) and records everything to the Gaia mesh and Obsidian.

## What it is not

- Not a regulated credit union
- Not custodial
- Not a pool of third-party funds
- Not a binding vote on real capital
- Not personalized investment advice

## Module

`kernel/sol/kinship_poll.py`

- `member_pin(name, relation)` — local research member pin
- `cast_poll(question, choice, member_pin)` — non-binding vote record
- `tally(question)` — local count only

All entries carry `binding: false` and `custodial: false`. Paper / research only. No model pull. No new runtime.
