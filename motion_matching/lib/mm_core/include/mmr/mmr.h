/* mm-core C ABI, version 1 (docs/mm-runtime-contract.md, mmr-semantics/1).
 *
 * Rules (contract C-50, C-51):
 *  - Every function returns mmr_status; MMR_OK is 0.
 *  - Every struct starts with struct_size; callers set it to sizeof(the struct they compiled against).
 *  - Buffers are owned by the caller and passed with explicit capacities.
 *  - mmr_runtime_step / mmr_runtime_reference / mmr_runtime_trace never allocate, lock or touch files.
 *  - A runtime handle is used from one thread at a time.
 *
 * Status in this source tree (2026-10-21, R2): timebase, window assembly, package open (mmrs- pinned-sources and mmrp-
 * compiled packages, every verify level), mmr_compile (stage 2, C-31a / C-33), runtime create / reset / step / reference
 * / trace / snapshot / restore / state hash, mm-input and the tracker interface / verification check (C-38 rev 2) are
 * implemented (core/src/abi.cpp, core/src/compile.cpp, core/src/package/tracker.cpp).
 *
 * Per control tick w (50 Hz) the adapter calls, in this order:
 *   1. mmr_input_step(r, pad, &control)   optional: holds this tick's pad sample (pad mode); `control` is what mm-input
 *                                         would give the next core step (computed on a copy, nothing is committed);
 *   2. mmr_runtime_step(r, c, fb, &out)   advances w (0 on the first call after create / reset) and commits the official
 *                                         core steps due, k = K_off(w-1)+1 .. K_off(w) (0 or 1, C-12). c == NULL: pad
 *                                         mode, the official mm-input steps with the held pad sample; c != NULL: control
 *                                         mode, the Control is used as given (mm-input is not used);
 *   3. mmr_runtime_reference(r, w, &win)  previews s_{K_off+1} .. s_{ceil(3(w+F)/5)} on a replica holding the same
 *                                         sample and assembles the window (C-19, C-20); the official state is unchanged
 *                                         (C-21); win->flags bit 1 = a preview step held a clip end;
 *   4. mmr_runtime_trace(r, rows, n, err) the official step committed by the last mmr_runtime_step (rows[0].valid = 0
 *                                         when none).
 */
#ifndef MMR_MMR_H
#define MMR_MMR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define MMR_API __declspec(dllexport)
#else
#define MMR_API __attribute__((visibility("default")))
#endif

#define MMR_ABI_VERSION 1u
#define MMR_SEMANTICS "mmr-semantics/1"
#define MMR_MAX_ERROR_PATH 256
#define MMR_MAX_ERROR_MESSAGE 512

typedef enum mmr_status {
  MMR_OK = 0,
  MMR_E_INVALID_ARGUMENT = 1,
  MMR_E_BUFFER_TOO_SMALL = 2,
  MMR_E_STRUCT_SIZE = 3,         /* struct_size does not match this ABI */
  MMR_E_NOT_IMPLEMENTED = 4,
  MMR_E_IO = 10,                 /* package files unreadable (open only) */
  MMR_E_CHECKSUM = 11,           /* CHECKSUMS.sha256 or content_hash mismatch */
  MMR_E_FORMAT = 12,             /* malformed JSON / binary layout */
  MMR_E_VERSION = 13,            /* package format, ABI or semantics not supported */
  MMR_E_CAPABILITY = 14,         /* requires is not a subset of mmr_capabilities() */
  MMR_E_MISSING_FIELD = 15,      /* resolved.json lacks a key of defaults_table@1 */
  MMR_E_UNKNOWN_FIELD = 16,      /* resolved.json has a key this semantics does not define */
  MMR_E_PLAN_MISMATCH = 17,      /* recompiled plan differs from plan/plan.bin */
  MMR_E_INDEX_MISMATCH = 18,     /* rebuilt index differs from index/ */
  MMR_E_ROBOT_MISMATCH = 19,     /* joint names / URDF hash do not match the caller */
  MMR_E_TRACKER_MISMATCH = 20,   /* the tracker is incompatible with the package's reference window interface (C-38 rev 2);
                                  * never because tracker model / configuration hashes differ */
  MMR_E_NON_FINITE = 30,         /* a non-finite value was produced; step result is invalid */
  MMR_E_STATE = 31,              /* call not valid in the current state (e.g. step before reset) */
  MMR_E_PREVIEW_IMPURE = 32      /* internal check: preview changed the official state (C-21) */
} mmr_status;

typedef struct mmr_error {
  uint32_t struct_size;
  mmr_status status;
  char path[MMR_MAX_ERROR_PATH];       /* e.g. "resolved.json#/chooser/rules/2/when/foo" */
  char message[MMR_MAX_ERROR_MESSAGE];
} mmr_error;

/* ---- versions and capabilities --------------------------------------------------------------------- */
MMR_API uint32_t mmr_abi_version(void);
MMR_API const char* mmr_core_version(void);        /* "<semver>+<commit>" */
MMR_API const char* mmr_semantics_supported(void); /* JSON array, e.g. ["mmr-semantics/1"] */
MMR_API const char* mmr_capabilities(void);        /* JSON array of capability strings (capabilities-1.json) */

/* ---- timebase (contract §2.1-2.2, C-10..C-14, rev 2 "real clock") -------------------------------------- */
/* K_off(w) = floor(3w/5): the official core holds states up to this tick at control tick w (t_k <= tau_w). */
MMR_API uint64_t mmr_official_tick_for(uint64_t wbc_tick);

/* Interpolation source of the reference point at control tick w (C-19, C-23):
 * a = K_off(w) (official), b = a+1 (preview replica) and u_num = 3w-5a in 1..4 (u = u_num/5); when 3w is a multiple
 * of 5 the point is exactly the official state a (a == b, u_num = 5). lag_q = tau_w - t_a in 1/150 s (C-14). */
typedef struct mmr_point_source {
  uint32_t struct_size;
  uint64_t state_a;
  uint64_t state_b;
  uint32_t u_num;
  uint32_t lag_q;
} mmr_point_source;
MMR_API mmr_status mmr_reference_point_for(uint64_t wbc_tick, mmr_point_source* out);

/* Which core states the runtime commits and which it previews at control tick w for a window of F future points. */
typedef struct mmr_schedule {
  uint32_t struct_size;
  uint64_t official_target;   /* commit official steps up to this tick (K_off(w)) */
  uint64_t preview_first;     /* official_target + 1 */
  uint64_t preview_last;      /* ceil(3(w+F)/5); preview_first > preview_last never happens for F >= 0 except w%5==0, F==0 */
} mmr_schedule;
MMR_API mmr_status mmr_schedule_for(uint64_t wbc_tick, uint32_t future_points, mmr_schedule* out);

/* ---- reference window assembly (contract §2.4) ------------------------------------------------------ */
/* One core state as published by the runtime: root pose in the core world frame and joints in package order. */
typedef struct mmr_core_state_view {
  uint32_t struct_size;
  uint64_t k;                 /* core tick of this state */
  const double* root_pos;     /* [3] */
  const double* root_quat;    /* [4] wxyz */
  const double* joints;       /* [joint_count] */
  double reference_yaw;
} mmr_core_state_view;

/* A window of F+1 points at tfs = j*0.02 s (C-18). Arrays are caller-owned, row-major. */
typedef struct mmr_reference_window {
  uint32_t struct_size;
  uint64_t w;
  uint32_t joint_count;
  uint32_t point_capacity;    /* number of points the arrays can hold */
  uint32_t point_count;       /* written: F+1 */
  double* tfs;                /* [point_capacity] */
  double* root_pos;           /* [point_capacity*3] */
  double* root_quat;          /* [point_capacity*4] wxyz, canonical w>0 (C-23) */
  double* joints;             /* [point_capacity*joint_count] */
  double* reference_yaw;      /* [point_capacity] */
  uint32_t flags;             /* bit1 preview_end_hold (set by the runtime) */
} mmr_reference_window;

/* Assemble the window for control tick w from the official state s_{K_off(w)} and preview states
 * s_{K_off+1}..s_{ceil(3(w+F)/5)} (C-19, C-20). states[] must be ordered by k and contain every k from K_off(w) to
 * ceil(3(w+F)/5); entries are only read; the caller decides which are official and which are preview (mmr_schedule_for).
 * Fails with MMR_E_INVALID_ARGUMENT if a needed k is missing. */
MMR_API mmr_status mmr_reference_assemble(uint64_t wbc_tick, uint32_t future_points,
                                          const mmr_core_state_view* states, uint32_t state_count,
                                          mmr_reference_window* out, mmr_error* err);

/* ---- package and runtime (declared; implemented in S4) ---------------------------------------------- */
typedef struct mmr_package mmr_package;
typedef struct mmr_runtime mmr_runtime;

typedef enum mmr_verify_level { MMR_VERIFY_HASH = 0, MMR_VERIFY_RECOMPILE_PLAN = 1, MMR_VERIFY_REBUILD_INDEX = 2 } mmr_verify_level;

/* verify (C-33): MMR_VERIFY_HASH checks CHECKSUMS and identity and, for an mmrp- package, uses compiled/ directly (no
 * feature build); MMR_VERIFY_RECOMPILE_PLAN / MMR_VERIFY_REBUILD_INDEX also rebuild the features from the sources and
 * compare them with compiled/ bit for bit (MMR_E_INDEX_MISMATCH on any difference; an mmrs- package is built anyway). */
typedef struct mmr_open_options {
  uint32_t struct_size;
  mmr_verify_level verify;
  const char* tracker_experiment_dir; /* optional (deprecated, use mmr_tracker_check): the tracker experiment directory; the
                                       * open runs the interface check of mmr_tracker_check against it (no verification
                                       * records) and fails with MMR_E_TRACKER_MISMATCH when incompatible. Tracker file hashes
                                       * are never compared (C-38 rev 2; before rev 2 this was the tracker/profile.json
                                       * file-hash binding, for every options version). NULL skips */
  /* ---- version 2 (R2): reserved button combos of the WBC configuration (joy_sources), added to the input-device
   * profile's reserved_for_wbc (C-62): names as in input-device/xbox-wbc-1.json ("lb+rb+x", "back", ...). A caller built
   * against version 1 passes struct_size = MMR_OPEN_OPTIONS_V1_SIZE. */
  const char* const* reserved_combos;
  uint32_t reserved_combo_count;
} mmr_open_options;
#define MMR_OPEN_OPTIONS_V1_SIZE (offsetof(mmr_open_options, reserved_combos))

typedef struct mmr_package_info {
  uint32_t struct_size;
  char package_id[32];
  char content_hash[65];
  char semantics[32];
  char robot[8];
  char tracker_profile[64];
  uint32_t joint_count;
  uint32_t future_points;
  const char* const* joint_names;     /* valid while the package is open */
  const double* startup_joints;       /* [joint_count], WBC warm-up target (C-26) */
  /* ---- version 2 (R2). A caller built against version 1 passes struct_size = MMR_PACKAGE_INFO_V1_SIZE. */
  uint8_t compiled;                   /* 1: mmrp- package opened from compiled/ (C-31a) */
  char build_digest[65];              /* compiled/compiled.json build_digest ("" for an mmrs- package) */
  char source_package_id[32];         /* the mmrs- package an mmrp- package was compiled from ("" otherwise) */
  uint8_t has_tracker_profile;        /* 1: the package carries the legacy tracker/profile.json (tracker_profile is its id): a
                                       * provenance hint since C-38 rev 2, never a binding; tracker_profile reads heft_t3_14cat@1
                                       * for every package (the window F below) */
  uint32_t tracker_file_count;        /* entries of tracker_file_names / tracker_file_sha256 (0 without a profile) */
  const char* const* tracker_file_names;   /* valid while the package is open */
  const char* const* tracker_file_sha256;  /* 64 lowercase hex digits each */
} mmr_package_info;
#define MMR_PACKAGE_INFO_V1_SIZE (offsetof(mmr_package_info, compiled))

/* Canonical pad state from the input-device profile (C-62). */
typedef struct mmr_pad_state {
  uint32_t struct_size;
  double lx, ly, rx, ry, l2, r2;
  uint64_t buttons;     /* bit per canonical button: a b x y lb rb back start guide ls rs up down left right */
  double age_s;         /* input age at the consuming tick; >= run.input.loss_timeout_s means lost */
  uint8_t connected;
} mmr_pad_state;

typedef struct mmr_control {
  uint32_t struct_size;
  double cmd[3];        /* vx, vy, wz in the reference frame */
  uint32_t mode;        /* 0 root_yaw_rate, 1 heading, 2 face_and_go */
  double heading;
  uint8_t turn_active;
  double turn_remaining;
  uint64_t epoch;
  uint8_t stopped;
  /* ---- version 2 (NavIntent, 2026-10-28): every field of the core Control mm-input produces, so a recorded web step (mmw-control/2)
   * replays bit for bit through control mode; and the NavIntent arbitration value (N-40). A caller built against version 1 passes
   * struct_size = MMR_CONTROL_V1_SIZE and gets the version 1 semantics (no user mode, idle style undefined, nav_manual derived). */
  uint8_t has_user_mode;
  uint32_t user_mode;   /* 0 root_yaw_rate, 1 heading, 2 face_and_go */
  int32_t idle_style;   /* -1 undefined, 0 lively, 1 still */
  uint8_t turn_hold;
  uint8_t turn_has_next;
  double turn_next;
  double turn_aim;
  double raw[2];        /* filtered stick lx, ly (NaN: absent) */
  uint8_t has_bearing;
  double bearing;
  uint8_t has_intent_speed;
  double intent_speed;
  int32_t nav_manual;   /* NavIntent manual input (N-40): 0 derive from cmd / turn_active (a zero-initialized struct), 1 neutral,
                         * 2 active (the raw-input value pad mode used, for replays) */
} mmr_control;
#define MMR_CONTROL_V1_SIZE (offsetof(mmr_control, has_user_mode))

typedef struct mmr_feedback mmr_feedback; /* phase 1: always NULL (feedback.none@1) */

typedef struct mmr_step_out {
  uint32_t struct_size;
  uint64_t k;
  uint8_t searched;
  uint8_t decision;
  int64_t committed_global_index;
  uint64_t state_hash;
} mmr_step_out;

/* One official core step, the fields of a core_ticks.bin row (mm-runtime-log-1.json). Fixed capacities: joints holds the
 * first min(joint_count, MMR_TRACE_MAX_JOINTS) joints (mmr_runtime_trace_joints returns all of them, for any joint count);
 * topk holds MMR_TRACE_TOPK entries. */
#define MMR_TRACE_MAX_JOINTS 48
#define MMR_TRACE_TOPK 8
typedef struct mmr_trace_row {
  uint32_t struct_size;
  uint8_t valid;                  /* 1: the last mmr_runtime_step committed this step */
  uint64_t k;
  uint64_t w_exec;                /* control tick that executed this step */
  double pad_state[8];            /* lx, ly, rx, ry, l2, r2, buttons bitmask, age_s (NaN in control mode) */
  double control[8];              /* cmd vx, vy, wz, mode code, heading, turn_active, turn_remaining, epoch */
  int32_t rule_index;
  uint64_t candidate_db_mask;
  uint8_t searched;
  uint8_t decision;               /* 0 continue, 1 switch, 2 end_hold, 3 no_rule, 4 hold_min_interval, 5 excluded_forced */
  int64_t topk_global_index[MMR_TRACE_TOPK];  /* -1 padded */
  double topk_cost[MMR_TRACE_TOPK];           /* NaN padded */
  double continuing_cost;         /* NaN: none */
  int64_t committed_global_index;
  int32_t play_db, play_clip, play_frame;
  double root_pos[3];
  double root_quat_wxyz[4];
  uint32_t joint_count;
  double joints[MMR_TRACE_MAX_JOINTS];
  double reference_yaw;
  uint32_t notify_bits;           /* bit i: notify item i of the playing clip is active at the displayed frame */
  int32_t motion_unit_state[2];   /* unit start frame, complete frame (-1, -1: none) */
  uint64_t state_hash;            /* mmr_runtime_state_hash after the step */
  /* ---- row version 2 (B2 runtime, ea362c0): closed-loop record of the step (runtime.ts row.closedLoop), exclusion
   * counts (row.excluded, slot 10 = below the rule's candidate speed), Motion Unit chain point, stance position.
   * A caller built against version 1 passes struct_size = MMR_TRACE_ROW_V1_SIZE and receives the version 1 prefix only.
   * NaN = absent / null (JS null); enum codes as in the layer dumps (mm-runtime-layers layout.json enums). */
  uint32_t row_version;           /* 2 */
  uint32_t cl_flags;              /* MMR_TRACE_CL_* bits */
  double steer_step_rad;          /* alignment yaw change of this step: output yaw steering + pursuit steering */
  double steered_rad;             /* accumulated steering */
  double offset_step_m;           /* lateral output shift of this step along the output line normal */
  double output_offset_m;         /* accumulated lateral output shift */
  double output_shift[2];         /* world shift of this step (NaN: none) */
  double output_line[3];          /* output line point x, y and direction (NaN: no line) */
  int32_t line_event;             /* -1 none, 0 latched, 1 relatched, 2 ended */
  int32_t line_event_reason;      /* -1 none, 0 straight command started, 1 command direction changed, 2 translation released,
                                   * 3 target turn, 4 turning toward a new goal, 5 yaw input (curve), 6 slip budget give-up */
  double line_event_line[3];      /* the latched / ended line: point x, y, direction (NaN: no event) */
  double line_give_up_dir;        /* direction of the segment given up by the slip budget (NaN: none) */
  double reseed[8];               /* reseed event: offset, held_s, before x, y, target x, y, keep, completion offset (NaN: none) */
  double bone_offset_m;           /* Simulation Bone cross-track offset from the root anchor (NaN: no translation command) */
  double line_offset_m;           /* published root cross-track offset from the command line (NaN: no translation command) */
  double command_line[2];         /* SimulationBone.line after the step */
  double foot_hold[5];            /* planted-foot hold: step d, step yaw (NaN: no hold this step), held yaw, x, y */
  double smoothed_root[2];        /* published rp (stance position; NaN: absent) */
  int32_t unit_chain_at;          /* Motion Unit held-chain frame (-1: none) */
  int32_t fag_moving;             /* Face and Go turn latch: -1 none, 0 from standstill, 1 while moving */
  int64_t excluded[11];           /* search exclusion counts by reason (-1: no search this step) */
  /* mm-input link of the step (pad mode; control mode: 0xFF): 0 absent, 1 ok, 2 lost_disconnected, 3 lost_stale,
   * 4 recovering, 5 awaiting_neutral; the loss / recovery events of the step (C-28, log events input_lost / input_restored). */
  uint8_t input_link;
  uint8_t input_loss_event;
  uint8_t input_recover_event;
  double input_age_s;             /* pad age at the step (NaN in control mode) */
} mmr_trace_row;
#define MMR_TRACE_ROW_VERSION 2
/* Size of the version 1 row (every field up to state_hash). */
#define MMR_TRACE_ROW_V1_SIZE (offsetof(mmr_trace_row, row_version))
#define MMR_TRACE_CL_RESEED_EVENT 0x1u   /* a bounded reseed started this step */
#define MMR_TRACE_CL_RESEED_PENDING 0x2u /* reseed easing still running after the step */
#define MMR_TRACE_CL_RESEED_DONE 0x4u    /* reseed easing completed this step */
#define MMR_TRACE_CL_FOOT_LOCK 0x8u      /* planted-foot inertialization active (Face and Go) */
#define MMR_TRACE_CL_BUDGET_HELD 0x10u   /* the slip budget limited this step's shift */
#define MMR_TRACE_CL_STANCE_POS 0x20u    /* stance position (smoothed_root valid) */

MMR_API mmr_status mmr_package_open(const char* dir, const mmr_open_options* opt, mmr_package** out, mmr_error* err);
MMR_API mmr_status mmr_package_info_get(const mmr_package* p, mmr_package_info* out);
MMR_API void mmr_package_close(mmr_package* p);
MMR_API mmr_status mmr_runtime_create(const mmr_package* p, mmr_runtime** out, mmr_error* err);
MMR_API void mmr_runtime_destroy(mmr_runtime* r);
/* mmr_runtime_create with options. MMR_RUNTIME_CORE_ONLY: no preview runtime is allocated and mmr_runtime_reference returns
 * MMR_E_STATE (the official core steps, NavIntent and the trace are unchanged); for many environments that never need the 50 Hz
 * reference window (kinematic RL, mmr_batch.h), about half the memory of a runtime. */
#define MMR_RUNTIME_CORE_ONLY 1u
typedef struct mmr_runtime_options {
  uint32_t struct_size;
  uint32_t flags;
} mmr_runtime_options;
MMR_API mmr_status mmr_runtime_create_ex(const mmr_package* p, const mmr_runtime_options* o, mmr_runtime** out, mmr_error* err);
MMR_API mmr_status mmr_runtime_reset(mmr_runtime* r, mmr_error* err);
MMR_API mmr_status mmr_input_step(mmr_runtime* r, const mmr_pad_state* pad, mmr_control* out);
MMR_API mmr_status mmr_runtime_step(mmr_runtime* r, const mmr_control* c, const mmr_feedback* fb, mmr_step_out* out, mmr_error* err);
MMR_API mmr_status mmr_runtime_reference(const mmr_runtime* r, uint64_t wbc_tick, mmr_reference_window* out, mmr_error* err);
MMR_API mmr_status mmr_runtime_trace(const mmr_runtime* r, mmr_trace_row* out, size_t capacity, mmr_error* err);
/* All joint values of the latest trace row (the committed official step's published joints, package joint order; the
 * values row.joints holds, without its MMR_TRACE_MAX_JOINTS capacity). *count = the joint count, 0 when the row is not
 * valid; MMR_E_BUFFER_TOO_SMALL (nothing written) when capacity < *count. */
MMR_API mmr_status mmr_runtime_trace_joints(const mmr_runtime* r, double* out, uint32_t capacity, uint32_t* count, mmr_error* err);
MMR_API mmr_status mmr_runtime_snapshot(const mmr_runtime* r, void* buf, size_t cap, size_t* len, mmr_error* err);
MMR_API mmr_status mmr_runtime_restore(mmr_runtime* r, const void* buf, size_t len, mmr_error* err);
MMR_API uint64_t mmr_runtime_state_hash(const mmr_runtime* r);
/* The state hash without the mm-input state: equal for a pad-mode step and its control-mode replay with the recorded Control
 * (the web row stateHash of NavIntent packages; device replays compare it step by step). */
MMR_API uint64_t mmr_runtime_state_hash_core(const mmr_runtime* r);
/* The published pose of the official state (the core output of the last committed step; the startup pose after create / reset):
 * root position, root orientation wxyz, joints in package order (joints may be NULL; *count = the joint count; MMR_E_BUFFER_TOO_SMALL
 * when capacity < *count, nothing written to joints then). */
MMR_API mmr_status mmr_runtime_published(const mmr_runtime* r, double root_pos[3], double root_quat[4], double* joints, uint32_t capacity, uint32_t* count);
/* Restores a core-state snapshot of the web runtime (core/web mmw_snapshot: "MMWWEBS1", the first 8 hex digits of the package
 * content_hash, the state words) into the official state and positions the control-tick driver at the last tick w whose
 * K_off(w) equals the snapshot's core tick: the next mmr_runtime_step continues the session's timebase (C-10, C-12). Held input,
 * one-shot events and the preview cache are cleared. MMR_E_FORMAT for another layout, MMR_E_STATE for another package. */
MMR_API mmr_status mmr_runtime_restore_core(mmr_runtime* r, const void* buf, size_t len, mmr_error* err);

/* ---- NavIntent v1: local goal-pose control (docs/mm-nav-intent.md, `nav-intent/1`) -------------------------------------
 * Needs a package with run.nav_intent.enabled 1 (defaults_table@10, capability input.nav_intent@1); otherwise every call
 * below returns MMR_E_CAPABILITY and nothing changes. submit / cancel / set_alignment / set_measured only queue an event
 * (no core step, no allocation): the next official core step applies the queued events in call order (N-55), so a preview
 * of the current tick already sees them. Acceptance or rejection is reported through mmr_nav_results / mmr_nav_status_get
 * after that step. The behaviour (goal fixing, the goal-conditioned query rollout, arrival, alignment, settling, passing,
 * stalls, timeouts) is decided on the reference state only; the measured pose is reported, never fed back (N-50, N-51). */
enum {
  MMR_NAV_OP_REPLACE = 0, MMR_NAV_OP_APPEND = 1,
  MMR_NAV_FRAME_REFERENCE_WORLD = 0, MMR_NAV_FRAME_REFERENCE_LOCAL = 1, MMR_NAV_FRAME_ODOM = 2, MMR_NAV_FRAME_ROBOT_LOCAL = 3,
  MMR_NAV_FACING_TRAVEL = 0, MMR_NAV_FACING_INDEPENDENT = 1,
  MMR_NAV_ARRIVAL_STOP = 0, MMR_NAV_ARRIVAL_PASS = 1
};
/* mmr_nav_status.state and mmr_nav_result.state */
enum {
  MMR_NAV_IDLE = 0, MMR_NAV_APPROACHING = 1, MMR_NAV_ALIGNING = 2, MMR_NAV_SETTLING = 3, MMR_NAV_ARRIVED = 4, MMR_NAV_PASSED = 5,
  MMR_NAV_CANCELLED = 6, MMR_NAV_FAILED = 7, MMR_NAV_REJECTED = 8
};
/* mmr_nav_result.reason (N-36) */
enum {
  MMR_NAV_REASON_NONE = 0, MMR_NAV_REASON_REPLACED = 1, MMR_NAV_REASON_CANCEL_REQUEST = 2, MMR_NAV_REASON_MANUAL_OVERRIDE = 3,
  MMR_NAV_REASON_STOP_EVENT = 4, MMR_NAV_REASON_MODE_SWITCH = 5, MMR_NAV_REASON_RESET = 6, MMR_NAV_REASON_TIMEOUT = 7,
  MMR_NAV_REASON_STALLED = 8, MMR_NAV_REASON_HEADING_NOT_REACHED = 9, MMR_NAV_REASON_POSITION_NOT_REACHED = 10,
  MMR_NAV_REASON_NO_SUCCESSOR = 11, MMR_NAV_REJECTED_INVALID = 20, MMR_NAV_REJECTED_STALE_ID = 21, MMR_NAV_REJECTED_NO_ALIGNMENT = 22,
  MMR_NAV_REJECTED_OUT_OF_RANGE = 23, MMR_NAV_REJECTED_QUEUE_FULL = 24, MMR_NAV_REJECTED_STOPPED = 25
};

typedef struct mmr_nav_intent {
  uint32_t struct_size;
  uint32_t op;           /* MMR_NAV_OP_*: replace the goal and the queue, or append behind the plan */
  uint64_t id;           /* > every id this runtime received before (else rejected_stale_id) */
  int64_t stamp_ns;      /* sender clock; recorded, never read by the behaviour */
  uint32_t frame;        /* MMR_NAV_FRAME_*; converted once into a fixed reference-world goal when accepted (N-10) */
  uint32_t facing;       /* MMR_NAV_FACING_* */
  uint32_t arrival;      /* MMR_NAV_ARRIVAL_*: stop and settle, or pass at pass_speed_mps (N-20) */
  uint32_t has_yaw;      /* 1: arrive with heading `yaw` (stop goals); 0: no final heading */
  double x, y, yaw;      /* m, m, rad (Z up, yaw counter-clockwise from +x) in `frame` */
  double origin_x, origin_y, origin_yaw;  /* MMR_NAV_FRAME_ROBOT_LOCAL: the measured body pose (odom) the offset is relative to */
  int64_t origin_stamp_ns;
  double speed_mps;      /* planar speed cap; 0 = run.nav_intent.speed_default_mps, at most speed_max_mps */
  double timeout_s;      /* validity from activation; 0 = run.nav_intent.timeout_s */
} mmr_nav_intent;

/* A planar pose in the odometry frame with the sensor time stamp (alignment and measured feedback). */
typedef struct mmr_pose2 {
  uint32_t struct_size;
  double x, y, yaw;
  int64_t stamp_ns;
} mmr_pose2;

typedef struct mmr_nav_result {
  uint64_t seq;               /* increasing per runtime */
  uint64_t id;
  uint32_t state;             /* MMR_NAV_ARRIVED .. MMR_NAV_REJECTED */
  uint32_t reason;            /* MMR_NAV_REASON_* */
  uint64_t k;                 /* core step of the decision */
  double position_error_m;    /* reference character to the goal at the decision */
  double yaw_error_rad;
} mmr_nav_result;

typedef struct mmr_nav_status {
  uint32_t struct_size;
  uint8_t available;          /* the package enables NavIntent */
  uint8_t active;             /* a goal is active */
  uint8_t driving;            /* NavIntent drove the last official step */
  uint8_t law;                /* 0 none, 1 travel (Face and Go law), 2 independent (heading), 3 final target turn, 4 settle */
  uint32_t state;             /* MMR_NAV_* of the active goal (MMR_NAV_IDLE without one) */
  uint64_t id;                /* the active goal, else the last goal */
  uint64_t k;                 /* official core steps committed */
  double goal_x, goal_y, goal_yaw;  /* reference world (fixed at acceptance) */
  uint8_t has_yaw, facing, arrival, reserved0;
  uint32_t queue_length, pending_events, retries_used, reserved1;
  double speed_cap_mps, speed_command_mps;
  double reference_x, reference_y, reference_yaw;  /* the reference character the decisions use (stance anchor, reference yaw) */
  double position_error_m, yaw_error_rad;          /* reference character to the goal */
  double elapsed_s, timeout_s;                      /* since activation, core time */
  uint8_t has_alignment, has_measured, robot_arrived, reserved2;
  uint32_t reserved3;
  double alignment[3];        /* T_ref<-odom: x, y, yaw */
  double measured_age_s;      /* core time since the measured pose was applied */
  double robot_position_error_m, robot_yaw_error_rad;  /* measured body (via the alignment) to the goal; NaN without both */
  uint64_t result_seq;        /* seq of the newest result (0: none) */
  mmr_nav_result last_result;
} mmr_nav_status;

MMR_API mmr_status mmr_nav_submit(mmr_runtime* r, const mmr_nav_intent* intent, mmr_error* err);
/* id 0 or the active goal: the goal and the whole queue; a queued id: it and every goal behind it (N-37). */
MMR_API mmr_status mmr_nav_cancel(mmr_runtime* r, uint64_t id, mmr_error* err);
/* The odometry pose that corresponds to the reference character at the next official step (N-12). */
MMR_API mmr_status mmr_nav_set_alignment(mmr_runtime* r, const mmr_pose2* odom, mmr_error* err);
/* The latest measured body pose (odometry), reported against the goal (N-51); recorded input, never fed back. */
MMR_API mmr_status mmr_nav_set_measured(mmr_runtime* r, const mmr_pose2* odom, mmr_error* err);
MMR_API mmr_status mmr_nav_status_get(const mmr_runtime* r, mmr_nav_status* out);
/* Results with seq > after_seq, oldest first (the runtime keeps the last 16). */
MMR_API mmr_status mmr_nav_results(const mmr_runtime* r, uint64_t after_seq, mmr_nav_result* out, uint32_t capacity, uint32_t* count);
/* ---- tracker interface and verification (contract C-38 rev 2; core/contract/tracker-interfaces/, ------------------------
 * tracker-descriptor-1.schema.json, tracker-check-1.schema.json, verification-record-1.schema.json)
 * Three separate checks: the package self-check is mmr_package_open; the INTERFACE check asks whether a tracker can consume
 * this package's reference window (robot, joints by name, units, frame, control_dt, consumed steps vs F, future sampling,
 * quaternion order, observation items) - tracker model / configuration hashes never make it fail; the VERIFICATION lookup
 * asks whether a closed-loop record exists for exactly this package content_hash x these tracker file hashes x interface x
 * core version - nothing is inferred, a corrupted record is reported and ignored.
 * Both read files (the experiment directory, the ledger); never call them from a control tick. */
#define MMR_TRACKER_INTERFACE_HEFT_1 "heft-reference-window@1"
/* heft-reference-window@2: @1 with the package window length F (run.reference_window.future_points, 6..50). */
#define MMR_TRACKER_INTERFACE_HEFT_2 "heft-reference-window@2"
MMR_API const char* mmr_tracker_interfaces(void); /* JSON array of the interface ids this core checks */
/* The tracker-side facts of a tracker experiment directory for interface_id, as mm-tracker-descriptor/1 JSON (NUL-terminated,
 * *length = strlen). heft-reference-window@1 reads a t_heft experiment: metadata.json (arch, robot, joint_names,
 * anchor_body_name, student_future_steps, observation_items), t_heft.yaml (control_dt, teleop_future_from_first_point) and
 * records the sha256 of policy.onnx, policy.onnx.data, metadata.json, t_heft.yaml. MMR_E_BUFFER_TOO_SMALL: *length is
 * the size needed minus one. MMR_E_VERSION unknown interface; MMR_E_IO / MMR_E_FORMAT unreadable / not such an experiment. */
MMR_API mmr_status mmr_tracker_describe(const char* interface_id, const char* experiment_dir, char* out, size_t capacity, size_t* length,
                                        mmr_error* err);
/* Interface check of the package against a descriptor (mmr_tracker_describe output, or one the adapter built), plus the
 * verification lookup in verification_dir (NULL: not checked; mm_root/verifications/ on the device). Writes the
 * mm-tracker-check/1 report (interface.status compatible | incompatible with every reason; verification.status verified |
 * unverified | not_checked with the record or the reason, and the records ignored as corrupted). Returns MMR_OK when
 * compatible (whatever the verification status: refusing an unverified tracker is the caller's policy),
 * MMR_E_TRACKER_MISMATCH when incompatible (err: the reasons), MMR_E_BUFFER_TOO_SMALL (report not written). */
MMR_API mmr_status mmr_tracker_check(const mmr_package* p, const char* descriptor_json, const char* verification_dir, char* report,
                                     size_t capacity, size_t* length, mmr_error* err);

/* Stage 2 (C-31a / C-33): compiles the mmrs- package at sources_dir into out_root/mmrp-<id>/ (the source files, compiled/,
 * new CHECKSUMS.sha256 and package.json); reserved must be NULL. The source is checked as mmr_package_open checks it.
 * mmr_compile_package also returns the new package_id. Idempotent for the same source and compiler. */
MMR_API mmr_status mmr_compile(const char* sources_dir, const char* reserved, const char* out_root, mmr_error* err);
MMR_API mmr_status mmr_compile_package(const char* sources_dir, const char* out_root, char package_id_out[32], mmr_error* err);

/* ---- SHA-256 (FIPS 180-4) ------------------------------------------------------------------------------------------
 * The hash mm-core uses for CHECKSUMS.sha256, content_hash and package ids (contract C-31), for adapters that record
 * identity and log hashes (input-device profile, controller yaml, core binary, mm-runtime-log/2 file and window hashes)
 * with the same implementation. Additive to ABI 1. Not for a control tick when reading files (mmr_sha256_file).
 * Incremental use: set ctx.struct_size = sizeof(mmr_sha256_ctx), mmr_sha256_init, mmr_sha256_update any number of times,
 * mmr_sha256_final once (the context is then finished; init it again to reuse it). The context is caller-owned, never
 * allocates, holds no pointers (a copy of a context continues independently) and is used from one thread at a time. */
typedef struct mmr_sha256_ctx {
  uint32_t struct_size;
  uint32_t reserved;   /* set by mmr_sha256_init */
  uint64_t opaque[16]; /* implementation state; do not read or write */
} mmr_sha256_ctx;
#define MMR_SHA256_DIGEST_SIZE 32
#define MMR_SHA256_HEX_SIZE 65 /* 64 lowercase hex digits + NUL */
MMR_API mmr_status mmr_sha256_init(mmr_sha256_ctx* ctx);
MMR_API mmr_status mmr_sha256_update(mmr_sha256_ctx* ctx, const void* data, size_t len); /* data may be NULL when len == 0 */
MMR_API mmr_status mmr_sha256_final(mmr_sha256_ctx* ctx, uint8_t digest[MMR_SHA256_DIGEST_SIZE]);
/* One buffer. */
MMR_API mmr_status mmr_sha256(const void* data, size_t len, uint8_t digest[MMR_SHA256_DIGEST_SIZE]);
/* A whole file (read in binary mode). MMR_E_IO when it cannot be opened or a read fails (digest is then zeroed). */
MMR_API mmr_status mmr_sha256_file(const char* path, uint8_t digest[MMR_SHA256_DIGEST_SIZE]);
/* Lowercase hex of a digest, NUL-terminated (the form of CHECKSUMS.sha256 and every *_sha256 field). */
MMR_API mmr_status mmr_sha256_hex(const uint8_t digest[MMR_SHA256_DIGEST_SIZE], char hex[MMR_SHA256_HEX_SIZE]);

#ifdef __cplusplus
}
#endif
#endif /* MMR_MMR_H */
