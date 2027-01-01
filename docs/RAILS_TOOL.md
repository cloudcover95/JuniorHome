# rails tool — research tooling

Stage247. Planner only; nothing opens a device.
Wiring not recorded, `wired=false actuate=false`.
AS IS, not responsible. Verify independently;
if unsure, do not wire or run hardware.

## What
Tool layer beside rails163 (`ports/rails/rails.py`
live JuniorHome b088d5b9): catalog, plan
validation, conflicts, watt budget, trit packet,
score, pore, record, protect, telemetry.
Standalone MIT stdlib, no I/O, no sibling import.

## Rails
| rail | strand | plane |
|---|---|---|
| gpio | mce:actives | os |
| i2c | mce:temporals | vault |
| spi | mce:temporals | notes |
| uart | mce:temporals | media |
| pwm | mce:temporals | cad |
| usbc | mce:actives | stock |

Bare `mce` refused. Boards pi5/pico/zero2w/
esp32/atmega32u4/teensy41 (recorded inventory,
wiring not recorded). 5V->3.3V without shift =
pore deny. USB-C PD steps 5/9/15/20V, watts vs
45W envelope deny-not-trim. Ident conflicts
(board+rail+ident) held, reported.

## Research suite
Steps ingest->score->pore->decide->record, pure
tuple work. Packet dim64 trit, junior_absmean
Winsor-P95 strict deadband, magnitude milli
outside, hard split_id, present_mask absent
null never measured zero, scorer 11dot-9ham
gate-320 margin0 tie photon-held, vote_mask
pore candidate deny=held not wired, Gaia I2_S
0x24 internal / MS 0x49 export-labelled,
summary close=None not a record, seal once,
float/bool refused in, bools boundary only.
Protect: actuate/wired/open_device/write/flash/
fetch/socket/train/advice held, personal keys
held, unknown photon. Probe skip_absent, native
only after bit-exact parity. Desktop216 tab row.
Goldend slot28 consumed never forked, registry
28/22, JuniorHome slot1, JUNIOR_SVD=0,
train=false, weights absent Track C.

## Run
```
python3 tool.py
python3 -m unittest test_tool
```
Synthetic bench labelled; no accuracy claim;
custody overlap185/split198 unchanged.
Destined JuniorHome `ports/rails/tool.py` +
`ports/rails/test_tool.py` + `docs/RAILS_TOOL.md`
on Cloud's word. Rides pack124.
