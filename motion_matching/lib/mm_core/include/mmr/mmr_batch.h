/* mm-core batch interface for RL (docs/mm-nav-intent.md §11): N independent runtimes on one shared package, stepped by one call.
 *
 *  - Each environment is a full mmr_runtime (its own Driver, official state, NavIntent goal / queue / results, mm-input and history);
 *    the package (clips, search features and indices, RuntimeData) is opened once and shared read-only by every environment.
 *  - mmr_batch_step advances every selected environment by `ticks` 50 Hz control ticks (5 ticks = 3 core steps = 0.1 s), through the
 *    same public calls a device adapter makes per tick: mmr_runtime_step (control mode, neutral manual input) and, with
 *    MMR_BATCH_WINDOW, mmr_runtime_reference (the deployment's 50 Hz reference window, preview included). Without the flag only the
 *    core (MM search, transitions, NavIntent) advances, which is what kinematic RL needs.
 *  - Work is spread over a persistent pool of `threads` workers (0 = one per hardware thread), environments handed out in chunks of
 *    `chunk` from an atomic counter (dynamic: search steps are uneven). One environment is only ever stepped by one worker at a time;
 *    results do not depend on the thread count or the schedule (each environment is deterministic and independent).
 *  - Batch calls must not overlap (one caller thread). Arrays are caller-owned, structure of arrays, environment-major.
 *  - Not built for WASM (no threads); links Threads. Separate library libmmr_batch.a / libmmr_batch.so: libmmr_core.a is unchanged.
 */
#ifndef MMR_MMR_BATCH_H
#define MMR_MMR_BATCH_H

#include "mmr/mmr.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmr_batch mmr_batch;

#define MMR_BATCH_WINDOW 1u /* mmr_batch_step: generate the 50 Hz reference window after every tick (deployment cost) */

typedef struct mmr_batch_options {
  uint32_t struct_size;
  uint32_t num_envs;  /* >= 1 */
  uint32_t threads;   /* worker threads; 0 = std::thread::hardware_concurrency() */
  uint32_t chunk;     /* environments per work item; 0 = 8 */
  uint32_t flags;     /* MMR_BATCH_WINDOW: the environments can generate reference windows (full runtimes); without it they are
                       * core-only (MMR_RUNTIME_CORE_ONLY, about half the memory) and mmr_batch_step refuses MMR_BATCH_WINDOW */
} mmr_batch_options;

/* Observation arrays, each optional (NULL = not written); sizes per environment in brackets. */
typedef struct mmr_batch_obs {
  uint32_t struct_size;
  uint64_t* k;                 /* [1] official core steps committed */
  double* character;           /* [3] reference character x, y, yaw (stance anchor, reference yaw) - the NavIntent frame */
  double* root_pos;            /* [3] published root position */
  double* root_quat;           /* [4] published root orientation wxyz */
  double* joints;              /* [joint_count] published joints, package order */
  uint32_t* nav_state;         /* [1] MMR_NAV_* of the active goal (IDLE without one) */
  uint32_t* nav_law;           /* [1] mmr_nav_status.law */
  uint64_t* nav_id;            /* [1] the active / last goal */
  double* nav_error;           /* [2] reference position error (m), yaw error (rad) */
  uint32_t* nav_queue;         /* [1] queued goals */
  mmr_nav_result* nav_last;    /* [1] newest result (seq 0: none) */
  double* window_root;         /* [3 * (F + 1)] last reference window root positions (written only after a MMR_BATCH_WINDOW step) */
  uint64_t* state_hash_core;   /* [1] mmr_runtime_state_hash_core */
} mmr_batch_obs;

/* Timing of the last mmr_batch_step (seconds, steady clock) and the work it did. */
typedef struct mmr_batch_stats {
  uint32_t struct_size;
  uint32_t threads;
  double wall_s;               /* the call */
  double busy_s;               /* sum over workers of time spent stepping environments */
  uint64_t env_ticks;          /* environment ticks done */
  uint64_t core_steps;         /* official core steps committed */
  uint64_t windows;            /* reference windows generated */
} mmr_batch_stats;

MMR_API mmr_status mmr_batch_create(const mmr_package* p, const mmr_batch_options* o, mmr_batch** out, mmr_error* err);
MMR_API void mmr_batch_destroy(mmr_batch* b);
MMR_API uint32_t mmr_batch_size(const mmr_batch* b);
/* The runtime of environment i (for the single-environment calls of mmr.h between batch calls; never during one). */
MMR_API mmr_runtime* mmr_batch_runtime(mmr_batch* b, uint32_t i);
/* mmr_runtime_reset of the environments with mask[i] != 0 (NULL: all); parallel. */
MMR_API mmr_status mmr_batch_reset(mmr_batch* b, const uint8_t* mask, mmr_error* err);
/* mmr_nav_submit of intents[i] for the environments with mask[i] != 0 (NULL: all); applied at each environment's next core step. */
MMR_API mmr_status mmr_batch_submit(mmr_batch* b, const mmr_nav_intent* intents, const uint8_t* mask, mmr_error* err);
/* mmr_nav_cancel(ids[i]) (ids NULL: 0 = everything) for mask[i] != 0. */
MMR_API mmr_status mmr_batch_cancel(mmr_batch* b, const uint64_t* ids, const uint8_t* mask, mmr_error* err);
/* Advances the environments with mask[i] != 0 (NULL: all) by `ticks` control ticks. flags: MMR_BATCH_WINDOW. On an error the first
 * failing environment's error is returned (the others completed the call). */
MMR_API mmr_status mmr_batch_step(mmr_batch* b, uint32_t ticks, uint32_t flags, const uint8_t* mask, mmr_error* err);
/* Writes the observation arrays of every environment (parallel). */
MMR_API mmr_status mmr_batch_read(mmr_batch* b, mmr_batch_obs* out);
MMR_API mmr_status mmr_batch_stats_get(const mmr_batch* b, mmr_batch_stats* out);

#ifdef __cplusplus
}
#endif
#endif
