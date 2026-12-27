/* See landsea_kernel.h. C11, libm only, no allocation, no I/O,
 * no network. Deterministic: same op order as bench/landsea/sim.py
 * (Python reference); parity is tested, not assumed. */
#include "landsea_kernel.h"
#include <math.h>

const char *ls_kernel_identity(void) {
    return "JuniorLandSea|no-slot|media|pin:probe-only|"
           "goldend-osai-omega/1|rate0.05|A=left|dt1/60|"
           "land484/513.1583|sea561/427.9377|kernel_c11_v2|"
           "python_reference_sim.py|arena_frameforge_untouched";
}

static double clampd(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

int ls_step(ls_state *s, int kind, int throttle, int steer,
            double dt, double current_x, double current_z) {
    if (!s || (kind != 0 && kind != 1)) return -1;
    if (throttle < -1 || throttle > 1 || steer < -1 || steer > 1)
        return -1;
    if (dt > 0.1) dt = 0.1;                 /* DT_CAP */
    if (kind == 0) {                        /* JuniorLand Touring */
        s->speed += throttle * 6.0 * dt;    /* accel */
        s->speed = clampd(s->speed, -4.0, 8.0);
        if (throttle == 0) {
            double f = 1.0 - 1.5 * dt;
            s->speed *= f > 0.0 ? f : 0.0;
        }
        double sf = clampd(s->speed / 2.0, -1.0, 1.0);
        s->yaw += steer * 1.6 * sf * dt;    /* turn_rate */
        s->x += -sin(s->yaw) * s->speed * dt;
        s->z += -cos(s->yaw) * s->speed * dt;
    } else {                                /* SeaCraft */
        s->speed += (throttle * 4.0 - 0.35 * s->speed
                     - 0.02 * s->speed * fabs(s->speed)) * dt;
        s->speed = clampd(s->speed, -5.0, 10.0);
        double sf = clampd(s->speed / 2.5, -1.0, 1.0);
        s->yaw += steer * 1.1 * sf * dt;
        s->x += (-sin(s->yaw) * s->speed + current_x) * dt;
        s->z += (-cos(s->yaw) * s->speed + current_z) * dt;
        double ay = -18.0 * s->y - 6.0 * s->vy;   /* buoyancy */
        s->vy += ay * dt;
        s->y += s->vy * dt;
    }
    s->step_count += 1;
    return 0;
}

int64_t ls_rollout(ls_state *s, int kind, const int8_t *throttle,
                   const int8_t *steer, int64_t n, double dt,
                   double current_x, double current_z) {
    for (int64_t i = 0; i < n; i++)
        if (ls_step(s, kind, throttle[i], steer[i], dt,
                    current_x, current_z) != 0)
            return -1;
    return n;
}

int64_t ls_rollout_trace(ls_state *s, int kind,
                         const int8_t *throttle, const int8_t *steer,
                         int64_t n, double dt, double current_x,
                         double current_z, ls_state *trace_out) {
    if (!s || !trace_out || n < 0) return -1;
    for (int64_t i = 0; i < n; i++) {
        trace_out[i] = *s;
        if (ls_step(s, kind, throttle[i], steer[i], dt,
                    current_x, current_z) != 0)
            return -1;
    }
    trace_out[n] = *s;
    return n;
}

int64_t ls_rollout_batch(const int8_t *kinds,
                         const int8_t *throttle, const int8_t *steer,
                         int64_t m, int64_t n, double dt,
                         const double *currents, const double *y0,
                         const double *vy0, ls_state *states_out) {
    if (!kinds || !states_out || m < 0 || n < 0) return -1;
    for (int64_t e = 0; e < m; e++) {
        ls_state s = {0.0, y0 ? y0[e] : 0.0, 0.0, 0.0, 0.0,
                      vy0 ? vy0[e] : 0.0, 0};
        double cx = currents ? currents[2 * e] : 0.0;
        double cz = currents ? currents[2 * e + 1] : 0.0;
        if (ls_rollout(&s, kinds[e], throttle + e * n,
                       steer + e * n, n, dt, cx, cz) != n)
            return -1;
        states_out[e] = s;
    }
    return m;
}

int64_t ls_trit_key(const int8_t *a, const int8_t *b, int64_t n,
                    int64_t *dot_out, int64_t *ham_out) {
    int64_t dot = 0, ham = 0;
    for (int64_t i = 0; i < n; i++) {
        dot += (int64_t)a[i] * (int64_t)b[i];
        ham += a[i] != b[i];
    }
    if (dot_out) *dot_out = dot;
    if (ham_out) *ham_out = ham;
    return 11 * dot - 9 * ham;
}

void ls_trit_filter(const int8_t *query, const int8_t *records,
                    int64_t m, int64_t dim, int64_t *keys_out) {
    for (int64_t r = 0; r < m; r++)
        keys_out[r] = ls_trit_key(query, records + r * dim, dim,
                                  0, 0);
}
