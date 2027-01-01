# rails — JuniorCloud rails to MCE

MIT. Stdlib planner, no I/O, nothing actuates. Short names.

## Honest state
Boards recorded: Pi 5, Pico, Zero 2 W, ESP32, ATmega32U4,
Teensy 4.1, MPU-6050. Rails were missing to MCE; this is the
binding, not wiring. `wired=false`, `actuate=false` sealed.

## Rails
GPIO (actives), USB-C PD (actives), I2C / SPI / UART / PWM
(temporals: clock, baud, freq). Strand-qualified MCE only,
bare MCE refused. Timing and state never share one record
unnamed.

## Rules
3.3V boards vs 5V ATmega32U4: 5V into 3.3V without level
shift is a pore deny. Trit GPIO: +1 high, -1 low, 0 hi-z
(released, not 0V). Common ground on every non-USB rail.
USB-C PD 5/9/15/20V counts at contract watts vs ~45W
envelope, same as PoE PSE rule. I2C addr / SPI CS / PWM ch /
GPIO pin reuse and UART baud mismatch are plan conflicts.

## Use
`plan(links)` -> per-link pore verdict + deny reasons,
conflicts, PD total, envelope verdict, close seal.
`verify(rec)` tamper-check. Demo: MPU-6050 I2C, servo PWM,
ESP32 UART, Teensy SPI, GPIO relay hi-z, Pi 5 USB-C 25W.
