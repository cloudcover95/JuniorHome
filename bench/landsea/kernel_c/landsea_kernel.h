/* JuniorLand Touring / SeaCraft compiled kernel prototype.
 * Optional accelerator ONLY: Python sim.py stays the reference and
 * the fallback (Linux image / smaller-model Python workflows run
 * without a compiler). Arena FrameForge core is NOT touched --
 * constraints/game core are not this kernel's business.
 * Math mirrors sim.py operation-for-operation in double precision:
 * A=left steer +1, yaw CCW +Y, forward=(-sin yaw,0,-cos yaw),
 * dt capped 0.1, trit throttle/steer in {-1,0,1}.
 * Also: trit scoring/filtering for the 4B identity path --
 * exact integer key 11*dot-9*ham (goldend scorer), no SVD. */
#ifndef LANDSEA_KERNEL_H
#define LANDSEA_KERNEL_H
#include <stdint.h>

typedef struct {
    double x, y, z, yaw, speed, vy;
    int64_t step_count;
} ls_state;

/* One tick. kind: 0=land (JuniorLand Touring), 1=sea (SeaCraft).
 * current_x/z used by sea only. Returns 0 ok, -1 bad trit/kind. */
int ls_step(ls_state *s, int kind, int throttle, int steer,
            double dt, double current_x, double current_z);

/* Batch rollout: n ticks of trit script, same dt/current.
 * Returns ticks executed, or -1 on first bad input (state then
 * holds the last good tick). */
int64_t ls_rollout(ls_state *s, int kind, const int8_t *throttle,
                   const int8_t *steer, int64_t n, double dt,
                   double current_x, double current_z);

/* Trace rollout: writes n+1 states to trace_out -- pre-step state
 * for each tick (JEPA episode shape: state[t] then step) plus the
 * final state. Returns ticks executed, or -1 on bad input. */
int64_t ls_rollout_trace(ls_state *s, int kind,
                         const int8_t *throttle, const int8_t *steer,
                         int64_t n, double dt, double current_x,
                         double current_z, ls_state *trace_out);

/* Batch rollout: m independent episodes of n ticks each.
 * kinds[m] 0/1, throttle/steer flat [m*n], currents flat [m*2],
 * y0/vy0[m]; final states written to states_out[m]. One call for
 * desktop/JEPA batch generation. Returns m, or -1 on bad input. */
int64_t ls_rollout_batch(const int8_t *kinds,
                         const int8_t *throttle, const int8_t *steer,
                         int64_t m, int64_t n, double dt,
                         const double *currents, const double *y0,
                         const double *vy0, ls_state *states_out);

/* Canonical module identity, static string, pipe-delimited:
 * name|slot|runtime|pin|protocol|rate|control|dt|baselines|
 * kernel|reference|arena. Bridge verifies against
 * registry_entry.json; a stale .so fails identity, not silently. */
const char *ls_kernel_identity(void);

/* Trit scoring: dot/ham over n trits in {-1,0,1}; key=11*dot-9*ham.
 * Returns key; dot/ham written when non-NULL. */
int64_t ls_trit_key(const int8_t *a, const int8_t *b, int64_t n,
                    int64_t *dot_out, int64_t *ham_out);

/* Filter: score query against m records of dim trits, write keys.
 * Goldend registry filtering primitive (strat cap64/plane, TOP3). */
void ls_trit_filter(const int8_t *query, const int8_t *records,
                    int64_t m, int64_t dim, int64_t *keys_out);

#endif
