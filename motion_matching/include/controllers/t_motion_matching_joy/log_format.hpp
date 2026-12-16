#pragma once
// t_motion_matching_joy step log, format "mm-runtime-log/2" (motion-library-workbench core/contract/
// mm-runtime-log-2.json, contract C-70..C-76). Row layouts of wbc_ticks.bin, core_ticks.bin, closed_loop.bin and
// windows.bin: fixed-size little-endian rows, no padding, fields in the order of the contract file. wbc_ticks.bin,
// core_ticks.bin and windows.bin keep their /1 layouts (a /1 reader reads them unchanged); closed_loop.bin@2 is new
// in /2 (one row per official core step, every session). This header is shared by the controller (writer) and by
// readers/replayers, so both pack and unpack through the same code.
//
// Dimensions recorded in header.json: J (package joints), F (package window future points), T = MMR_TRACE_TOPK (8),
// A = 8 joystick axes, B = 16 joystick buttons (JoyState entries beyond A / B are not recorded; the input-device profile
// may only reference indices below A / B, checked at init).
//
// wbc_ticks.bin flags (u32): bit0 handed_over, bit1 preview_end_hold, bit2 preview_revision, bit3 error, bit4 overrun,
// bit5 input_lost, bit6 point0_identical_to_previous, bit7 joy_present (extension of this writer: a JoyState was
// available this tick; replay needs it because a missing JoyState maps to a disconnected pad).
// bit5 input_lost is the mm-input link state recorded by mm-core (mmr_trace_row.input_link, never inferred by the
// adapter): set while the link of the latest committed official step (this tick's, or the last one before it in this
// session) is lost_disconnected, lost_stale, recovering or awaiting_neutral (2..5), i.e. between the input_lost and
// input_restored events.
//
// Window hash (wbc_ticks.bin window_sha256_prefix = first 16 bytes, windows.bin capture=hash window_sha256 = all 32):
// sha256 over the windows.bin capture=full row without its leading w, i.e. root_pos f64[F+1][3], root_quat_wxyz
// f64[F+1][4], joints f64[F+1][J].

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

#include "mmr/mmr.h"

namespace tars::wbc::t_motion_matching_joy
{

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "mm-runtime-log rows are little endian; host byte order is used");

constexpr const char *kLogFormat = "mm-runtime-log/2";
constexpr std::uint32_t kClosedLoopVersion = 2;

constexpr std::uint32_t kLogAxes = 8;     // A
constexpr std::uint32_t kLogButtons = 16; // B
constexpr std::uint32_t kLogTopK = MMR_TRACE_TOPK;
constexpr std::uint32_t kMaxPoints = 64;  // Log buffer capacity in F + 1 points; enforced by StepLog::start.

enum WbcFlag : std::uint32_t
{
    kFlagHandedOver = 1u << 0,
    kFlagPreviewEndHold = 1u << 1,
    kFlagPreviewRevision = 1u << 2,
    kFlagError = 1u << 3,
    kFlagOverrun = 1u << 4,
    kFlagInputLost = 1u << 5,
    kFlagPoint0Identical = 1u << 6,
    kFlagJoyPresent = 1u << 7,
    // MM stopped (mm-input stop: run.input.pad_stop, resumed by pad_resume once the sticks are centred). Taken from
    // mmr_input_step's control on the ticks that commit an official step (its state is then the committed one), held
    // between them. Operator indication only; never an input to MM or WBC.
    kFlagMmStopped = 1u << 8,
};

// The raw JoyState of one tick as recorded (and as mapped: the controller maps this capture, not the JoyState, so a
// replay from the log maps exactly the same values).
struct JoyCapture
{
    bool present = false;
    std::int64_t stamp_ns = 0;
    float axes[kLogAxes] = {};
    std::int32_t buttons[kLogButtons] = {};
};

// mm-input link codes (mmr_trace_row.input_link).
enum InputLink : std::uint8_t
{
    kLinkAbsent = 0,
    kLinkOk = 1,
    kLinkLostDisconnected = 2,
    kLinkLostStale = 3,
    kLinkRecovering = 4,
    kLinkAwaitingNeutral = 5,
    kLinkControlMode = 0xFF,
};
inline bool link_lost(std::uint8_t link) { return link >= kLinkLostDisconnected && link <= kLinkAwaitingNeutral; }
inline const char *link_name(std::uint8_t link)
{
    switch (link)
    {
    case kLinkAbsent: return "absent";
    case kLinkOk: return "ok";
    case kLinkLostDisconnected: return "lost_disconnected";
    case kLinkLostStale: return "lost_stale";
    case kLinkRecovering: return "recovering";
    case kLinkAwaitingNeutral: return "awaiting_neutral";
    case kLinkControlMode: return "control_mode";
    default: return "unknown";
    }
}

// One wbc_ticks.bin row before packing.
struct WbcTick
{
    std::uint64_t w = 0;
    std::int64_t monotonic_ns = 0;
    std::int64_t state_stamp_ns = 0;
    JoyCapture joy;
    std::int64_t joy_age_ns = 0;
    std::uint64_t k_before = 0, k_after = 0;
    std::uint8_t lag_q = 0;
    std::uint64_t preview_last = 0;
    std::uint8_t u_num = 0;
    double point0_root_pos[3] = {};
    double point0_root_quat[4] = {};
    std::vector<double> point0_joints; // J (size_joints)
    std::uint8_t window_sha256_prefix[16] = {};
    std::uint32_t flags = 0;
    std::uint32_t point0_identical_run = 0;
    double preview_revision_norm = 0;
    std::uint32_t step_us = 0, reference_us = 0, handover_us = 0, total_us = 0;
    std::vector<double> state_q;  // J
    std::vector<double> state_dq; // J
    double imu_quat_wxyz[4] = {};
    double imu_gyro[3] = {};

    // The per-joint fields hold the package's J joints (any joint count); sized once at init.
    void size_joints(std::uint32_t J)
    {
        point0_joints.assign(J, 0.0);
        state_q.assign(J, 0.0);
        state_dq.assign(J, 0.0);
    }
    // Every field back to its initial value, keeping the joint buffers (no allocation on the per-tick path).
    void clear()
    {
        std::vector<double> a = std::move(point0_joints), b = std::move(state_q), c = std::move(state_dq);
        *this = WbcTick{};
        std::fill(a.begin(), a.end(), 0.0);
        std::fill(b.begin(), b.end(), 0.0);
        std::fill(c.begin(), c.end(), 0.0);
        point0_joints = std::move(a);
        state_q = std::move(b);
        state_dq = std::move(c);
    }
};

// Byte writer / reader over a caller buffer (no allocation).
class RowOut
{
  public:
    explicit RowOut(std::uint8_t *p) : p_(p) {}
    template <typename T>
    void put(const T &v)
    {
        std::memcpy(p_ + n_, &v, sizeof(T));
        n_ += sizeof(T);
    }
    template <typename T>
    void put_n(const T *v, std::size_t count)
    {
        std::memcpy(p_ + n_, v, sizeof(T) * count);
        n_ += sizeof(T) * count;
    }
    std::size_t size() const { return n_; }

  private:
    std::uint8_t *p_;
    std::size_t n_ = 0;
};

class RowIn
{
  public:
    explicit RowIn(const std::uint8_t *p) : p_(p) {}
    template <typename T>
    T get()
    {
        T v;
        std::memcpy(&v, p_ + n_, sizeof(T));
        n_ += sizeof(T);
        return v;
    }
    template <typename T>
    void get_n(T *v, std::size_t count)
    {
        std::memcpy(v, p_ + n_, sizeof(T) * count);
        n_ += sizeof(T) * count;
    }
    // Advance over count values of T without copying them (fields a reader does not need).
    template <typename T>
    void skip(std::size_t count)
    {
        n_ += sizeof(T) * count;
    }

  private:
    const std::uint8_t *p_;
    std::size_t n_ = 0;
};

inline std::size_t wbc_row_size(std::uint32_t J)
{
    return 8 * 5 + 4 * kLogAxes + 4 * kLogButtons + 8 + 8 + 1 + 8 + 1 + 8 * 3 + 8 * 4 + 8 * J + 16 + 4 + 4 + 8 + 4 * 4 +
           8 * J * 2 + 8 * 4 + 8 * 3;
}
// Offset of window_sha256_prefix inside a wbc_ticks.bin row (the writer thread fills it).
inline std::size_t wbc_hash_offset(std::uint32_t J)
{
    return 8 * 5 + 4 * kLogAxes + 4 * kLogButtons + 8 + 8 + 1 + 8 + 1 + 8 * 3 + 8 * 4 + 8 * J;
}
inline std::size_t core_row_size(std::uint32_t J)
{
    return 8 + 8 + 8 * 8 + 8 * 8 + 4 + 8 + 1 + 1 + 8 * kLogTopK + 8 * kLogTopK + 8 + 8 + 4 * 3 + 8 * 3 + 8 * 4 + 8 * J + 8 + 4 +
           4 * 2 + 8;
}
inline std::size_t window_full_row_size(std::uint32_t J, std::uint32_t F)
{
    return 8 + static_cast<std::size_t>(F + 1) * 8 * (3 + 4 + J);
}
constexpr std::size_t kWindowHashRowSize = 8 + 32;
// closed_loop.bin@2 (mm-runtime-log-2.json): k, cl_flags, 4 steering / offset scalars, output_shift[2], output_line[3],
// line_event, line_event_reason, line_event_line[3], line_give_up_dir, reseed[8], bone_offset_m, line_offset_m,
// command_line[2], foot_hold[5], smoothed_root[2], unit_chain_at, fag_moving, excluded[11], input_link,
// input_loss_event, input_recover_event, input_age_s.
constexpr std::size_t kClosedLoopRowSize = 8 + 4 + 8 * 4 + 8 * 2 + 8 * 3 + 4 + 4 + 8 * 3 + 8 + 8 * 8 + 8 + 8 + 8 * 2 + 8 * 5 +
                                           8 * 2 + 4 + 4 + 8 * 11 + 1 + 1 + 1 + 8;
static_assert(kClosedLoopRowSize == 383, "closed_loop.bin@2 row size");

inline std::size_t pack_wbc_row(const WbcTick &t, std::uint32_t J, std::uint8_t *out)
{
    RowOut o(out);
    o.put(t.w);
    o.put(t.monotonic_ns);
    o.put(t.state_stamp_ns);
    o.put(t.joy.present ? t.joy.stamp_ns : std::int64_t{0});
    o.put(t.joy_age_ns);
    o.put_n(t.joy.axes, kLogAxes);
    o.put_n(t.joy.buttons, kLogButtons);
    o.put(t.k_before);
    o.put(t.k_after);
    o.put(t.lag_q);
    o.put(t.preview_last);
    o.put(t.u_num);
    o.put_n(t.point0_root_pos, 3);
    o.put_n(t.point0_root_quat, 4);
    o.put_n(t.point0_joints.data(), J);
    o.put_n(t.window_sha256_prefix, 16);
    o.put(t.flags);
    o.put(t.point0_identical_run);
    o.put(t.preview_revision_norm);
    o.put(t.step_us);
    o.put(t.reference_us);
    o.put(t.handover_us);
    o.put(t.total_us);
    o.put_n(t.state_q.data(), J);
    o.put_n(t.state_dq.data(), J);
    o.put_n(t.imu_quat_wxyz, 4);
    o.put_n(t.imu_gyro, 3);
    return o.size();
}

// core_ticks.bin row from the mm-core trace of the official step committed this tick; joints = the step's J joints
// (mmr_runtime_trace_joints: c.joints holds at most MMR_TRACE_MAX_JOINTS).
inline std::size_t pack_core_row(const mmr_trace_row &c, const double *joints, std::uint32_t J, std::uint8_t *out)
{
    RowOut o(out);
    o.put(c.k);
    o.put(c.w_exec);
    o.put_n(c.pad_state, 8);
    o.put_n(c.control, 8);
    o.put(c.rule_index);
    o.put(c.candidate_db_mask);
    o.put(c.searched);
    o.put(c.decision);
    o.put_n(c.topk_global_index, kLogTopK);
    o.put_n(c.topk_cost, kLogTopK);
    o.put(c.continuing_cost);
    o.put(c.committed_global_index);
    o.put(c.play_db);
    o.put(c.play_clip);
    o.put(c.play_frame);
    o.put_n(c.root_pos, 3);
    o.put_n(c.root_quat_wxyz, 4);
    o.put_n(joints, J);
    o.put(c.reference_yaw);
    o.put(c.notify_bits);
    o.put_n(c.motion_unit_state, 2);
    o.put(c.state_hash);
    return o.size();
}

// closed_loop.bin@2 row from the mm-core trace (row version 2) of the official step committed this tick.
inline std::size_t pack_closed_loop_row(const mmr_trace_row &c, std::uint8_t *out)
{
    RowOut o(out);
    o.put(c.k);
    o.put(c.cl_flags);
    o.put(c.steer_step_rad);
    o.put(c.steered_rad);
    o.put(c.offset_step_m);
    o.put(c.output_offset_m);
    o.put_n(c.output_shift, 2);
    o.put_n(c.output_line, 3);
    o.put(c.line_event);
    o.put(c.line_event_reason);
    o.put_n(c.line_event_line, 3);
    o.put(c.line_give_up_dir);
    o.put_n(c.reseed, 8);
    o.put(c.bone_offset_m);
    o.put(c.line_offset_m);
    o.put_n(c.command_line, 2);
    o.put_n(c.foot_hold, 5);
    o.put_n(c.smoothed_root, 2);
    o.put(c.unit_chain_at);
    o.put(c.fag_moving);
    o.put_n(c.excluded, 11);
    o.put(c.input_link);
    o.put(c.input_loss_event);
    o.put(c.input_recover_event);
    o.put(c.input_age_s);
    return o.size();
}

// The closed_loop.bin@2 fields a reader needs for events.jsonl (line / reseed / reseed_done / input_lost /
// input_restored are written from these, never from the adapter's own clock).
struct ClosedLoopEvents
{
    std::uint64_t k = 0;
    std::uint32_t cl_flags = 0;
    std::int32_t line_event = -1, line_event_reason = -1;
    double line_event_line[3] = {};
    double reseed[8] = {};
    std::uint8_t input_link = 0, input_loss_event = 0, input_recover_event = 0;
    double input_age_s = 0;
};
inline ClosedLoopEvents unpack_closed_loop_events(const std::uint8_t *in)
{
    ClosedLoopEvents e;
    RowIn r(in);
    e.k = r.get<std::uint64_t>();
    e.cl_flags = r.get<std::uint32_t>();
    // Field order and types as pack_closed_loop_row; unread fields are skipped, not copied (a fixed scratch buffer
    // was one double short for the first run of 9 and overflowed the stack: SIGABRT under _FORTIFY_SOURCE on T3-22).
    r.skip<double>(4 + 2 + 3); // steer_step_rad, steered_rad, offset_step_m, output_offset_m, output_shift[2], output_line[3]
    e.line_event = r.get<std::int32_t>();
    e.line_event_reason = r.get<std::int32_t>();
    r.get_n(e.line_event_line, 3);
    r.skip<double>(1); // line_give_up_dir
    r.get_n(e.reseed, 8);
    r.skip<double>(2 + 2 + 5 + 2); // bone_offset_m, line_offset_m, command_line[2], foot_hold[5], smoothed_root[2]
    r.skip<std::int32_t>(2);       // unit_chain_at, fag_moving
    r.skip<std::int64_t>(11);      // excluded[11]
    e.input_link = r.get<std::uint8_t>();
    e.input_loss_event = r.get<std::uint8_t>();
    e.input_recover_event = r.get<std::uint8_t>();
    e.input_age_s = r.get<double>();
    return e;
}

// windows.bin capture=full row: w, then root_pos [P][3], root_quat_wxyz [P][4], joints [P][J] (P = F + 1).
inline std::size_t pack_window_full(std::uint64_t w, const mmr_reference_window &win, std::uint32_t J, std::uint32_t P,
                                    std::uint8_t *out)
{
    RowOut o(out);
    o.put(w);
    o.put_n(win.root_pos, 3 * static_cast<std::size_t>(P));
    o.put_n(win.root_quat, 4 * static_cast<std::size_t>(P));
    o.put_n(win.joints, static_cast<std::size_t>(J) * P);
    return o.size();
}

} // namespace tars::wbc::t_motion_matching_joy
