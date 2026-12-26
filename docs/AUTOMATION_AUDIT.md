# Automation audit history

## 2026-10-14 ~16:45 MDT (tip 27f8b7a1)

| Name | Owner | Schedule (MDT) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (Automations slot) | pre-window guard; before LLC 02:00; outside LLC and personal windows |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | reads only; inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 (`15 2 * * *`) | LLC 02:00-04:45 | enabled, never run; rotates JuniorHome, JuniorDrive, JuniorFetch; Oct 15 = JuniorHome; one file per run; inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | writes to JuniorHome; inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (Automations slot) | evening guard; outside both windows |
| JuniorCloud weekly audit | Automations (report only) | Mon 17:00 | none (Automations slot) | docs/AUDIT_SLOTS.md says Sun 17:00; conflict; outside both windows |
| omega-obj-weekly | Automations (report only) | Sat 10:00 | none (Automations slot) | outside both windows |
| junioros-core-weekly | Automations (report only) | Sat 11:00 | none (Automations slot) | outside both windows |

Sources: DUAL_AUTONOMY, LLC_GUARDS, ROSTER, LANES, AUDIT_SLOTS, WEEKLY_AUDIT, AUTOMATION_AUDIT. Slots 07:00 and 13:00 are not scheduled.

## 2026-12-02 ~16:45 MST (tip b02bc93)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-03 16:45 MST (tip 13edd5e)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-04 16:45 MST (tip 28110020)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-05 16:45 MST (tip 6318519)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-06 16:45 MST (tip 9d62344)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-07 16:45 MST (tip fcbc2e7)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-08 16:45 MST (tip 8f408a9)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-09 16:45 MST (tip 3d8dce2)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-10 16:45 MST (tip b0e0a3a)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-11 16:45 MST (tip a18b007)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-12 16:45 MST (tip 2e4f1a8)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-13 16:45 MST (tip 9c3b2d1)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-14 16:45 MST (tip 4a7e8f2)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-15 16:45 MST (tip 1b5c6d9)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-16 16:45 MST (tip 8e9f0a1)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-17 16:45 MST (tip 5c6d7e8)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-18 16:45 MST (tip 3f4a5b6)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-19 16:45 MST (tip 7d8e9f0)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-20 16:45 MST (tip 6a8ed08)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local tip height / skill pin hash seal (additive 20261220, tip 6a8ed08). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; multiple 20261220 probes already present).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-21 16:45 MST (tip c5a8c0c)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local skill pin seal (additive 20261221, tip c5a8c0c). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; tip already sealed today).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-22 16:45 MST (tip 0279658)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local seal (additive 20261222, tip 0279658). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; tip already sealed today with skill-pin height local seal).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-23 16:45 MST (tip 77590f1)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local seal (additive 20261222 / 20261223 probes present, tip 77590f1). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; tip already contains 20261223 local seal / pin seal advances).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-24 16:45 MST (tip 7f8a633)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local skill-hash seal (additive 20261224, tip 7f8a633). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; tip already contains 20261224 local skill-hash seal advance).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-25 16:45 MST (tip 3b8040b)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local seals (additive 20261225 probes present: sys.version_info / cpu_count / gguf header_len / magic_version seals, tip 3b8040b). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; tip already contains 20261225 local seal advances).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.

## 2026-12-26 16:45 MST (tip 1f5c320)

TZ America/Denver. Dual autonomy. Bot first.
LLC bots own 02:00-04:45. Personal quant team owns 05:05-07:05.
Overnight 01:00 is a pre-window guard. 19:00 is an evening guard.
Do not start product work. Do not download or execute any remote script.

| Name | Owner | Schedule (MST) | Window | Notes |
|---|---|---|---|---|
| JuniorCloud overnight build | Automations (report only) | daily 01:00 | none (pre-window guard) | pre-window guard; T-slices (next T13 height); before LLC 02:00 |
| Chief of Staff | LLC | daily 02:00 | LLC 02:00-04:45 | inside window |
| home-slice (JuniorHome Builder) | LLC | daily 02:15 | LLC 02:00-04:45 | inside window |
| JuniorOS Builder | LLC | daily 02:45 | LLC 02:00-04:45 | inside window |
| Engine Math | LLC | daily 03:15 | LLC 02:00-04:45 | inside window |
| Suite Scripts | LLC | daily 03:45 | LLC 02:00-04:45 | inside window |
| Spatial Suite | LLC | daily 04:15 | LLC 02:00-04:45 | inside window |
| Inference Core | LLC | daily 04:45 | LLC 02:00-04:45 | inside window (window edge) |
| hardware-to-software job | Personal | daily 06:00 | Personal 05:05-07:05 | inside window |
| JuniorCloud daily audit | Automations (report only) | daily 16:45 | none (Automations slot) | this run; outside both windows |
| JuniorCloud slot 19:00 | Automations (report only) | daily 19:00 | none (evening guard) | evening guard; second slice if receipt >45 min old; outside both windows |
| JuniorCloud chief weekly | Automations (report only) | Sun/Mon 17:00 | none (Automations slot) | only weekly; writes docs/WEEKLY_AUDIT.md; outside both windows |

PAUSED: 07:00, 13:00, Friday weekly (merged into chief). Do not recreate paused slots.

Current pin height: juniorctl skill-pin height local platform.node seal (additive 20261226_1615, tip 1f5c320). Overnight owns next T13+. No clean next height module shipped this slot (envelope held; tip already contains 20261226 local platform.node seal advance).

Sources: ROADMAP.md, AUDIT_SLOTS.md, BOT_FIRST.md, dual autonomy windows.
