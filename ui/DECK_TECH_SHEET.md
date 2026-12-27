# JuniorDeck Tech Sheet
Live production local music AI synth, BitNet b1.58 trit-pack ternary Python. M1-M4 / Pi4-5, air-gapped, loopback 127.0.0.1, Goldend goldend-osai-omega/1 rate 0.05, MIT adroit-equal.
## DSP
Winsor-P95 -> junior_absmean {-1,0,1} -> I2_S gaia LSB-first 0->00 +1->01 -1->10 (MS export at boundary). Trit-wave sin+drift clip, ham_pq bit-plane filtering. analog_ok(): CV +-5V, audio 2Vpp, 10kohm, 48kHz. n=32 fieldcore, trit_cache+receipt_cache.
## Modularity
Flagstaff 6-vote gate before mount. deck_port 24mm mounts, 2.54mm 2x8 grid, cad/deck_shell_field.scad geode. Ardour Lua ardour_ext/juniordeck.lua, Hydrogen scripts/deck_pi_host.py, receipts ~/.juniorhome/gaia_mesh/deck.jsonl.
## Hardware
MIDI2 UMP/MIDI-CI/MPE/OSC loopback, Eurorack CV/Gate, USB-C audio/MIDI, Pico PIO, ATmega32U4/MPU-6050 crispy-mouse, wired low-RF.
## Chassis
252x411.4 wall3 h16; pads well104 pitch24 d18 rings d24/d28; keys 158.4 pitch19.05 cut14; ADC26-29 d8 gamma/filter/clock/mix; display 218x137 10.1in DSI; 80 cells -> 20B I2_S.
## M4 fallback (measured M4, not host)
4B 3.322B TQ2_0 1.032GB, resident 3.657GB@32k, headroom 12.343/16GB, Betti 1/67, FEP .186->.004, tripack c869849457b76fd5 drift0.
## Calendar ET
07:05 QuantLock, 08:00 FSD, 12:00 PinSync, 13:00 T67, 16:45 Audit.
Flags false: mint/socket/fetch/model_pull/ue5/ml_kem/flashed/live/dma/admit; watts measured=false unless M4-labelled.
## Verified vs tree 2026-12-26
analog_ok PRESENT (config/deck_port.toml, web3node/deck_port.py, scripts/deck_usb_prod.py, osai_gate_prod.py); ardour lua PRESENT; deck_pi_host PRESENT; trit_cache PRESENT (web3node + gaia_bus receipt_cache cap64; note cap64 in code vs n32 fieldcore spec).
## Automation record
7 crons (01:00 T-slice,03:00 train,09:50 micro-macro,16:45 audit,19:00 slice2,22:00 night,Sun17 chief), corpus 5,222 files ~3.18M tokens, pack12 close 838437d041fa5766 held, alignment rc0, Flagstaff 6/6, no commits.
