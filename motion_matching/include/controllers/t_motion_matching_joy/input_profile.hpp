#pragma once
// Input-device profile (motion-library-workbench core/contract/input-device/xbox-wbc-{1,2,3}.json, contract C-62,
// C-62 rev 2 and rev 3):
// JoyState axis / button indices, axis scales and trigger ranges -> canonical pad state (mmr_pad_state). Axes, buttons and the
// timestamp only: dead zones, filters, speeds, button semantics, reserved buttons and loss handling are mm-input's
// (the package run.input), never this adapter's (C-01).

#include <cstdint>
#include <string>
#include <vector>

#include "common/data_type.hpp"
#include "controllers/t_motion_matching_joy/log_format.hpp"
#include "mmr/mmr.h"

namespace tars::wbc::t_motion_matching_joy
{

constexpr int kCanonicalButtons = 15; // a b x y lb rb back start guide ls rs up down left right (mmr.h bit order)

// C-62 rev 3: the profile features this reader implements. A profile's "requires" outside this list is refused.
// axis.scale@1 is implied by every profile; axis.trigger@1 is the trigger mapping of @3.
extern const char *const kReaderCapabilities[2];

struct InputProfile
{
    std::string profile; // "input-device/xbox-wbc@1", "@2" or "@3"
    int version = 0;     // 1, 2 or 3
    std::string path;
    struct Axis
    {
        int index = -1; // -1: not mapped (value 0)
        double scale = 0.0;
        // @3 trigger axis (exclusive with scale): canonical = clamp((raw - released) / (pressed - released), 0, 1).
        bool trigger = false;
        double released = 0.0;
        double pressed = 0.0;
        // Until the raw value is first non-zero the trigger is released (canonical 0): the T3 joystick node reports 0.0
        // for an axis that has not moved yet (launched without --default_trig_val). State: TriggerLatch.
        bool zero_until_moved = false;
    };
    Axis lx, ly, rx, ry, l2, r2;
    int button_index[kCanonicalButtons]; // canonical bit i -> JoyState button index, -1 not mapped
    // reserved_for_wbc entries as written in the profile (canonical combos such as "lb+rb+x", or the reference to the
    // WBC joy_sources table, kJoySourcesReference); resolved by reserved_combos.hpp.
    std::vector<std::string> reserved_for_wbc;
    // @2: buttons WBC uses only outside kRun (START: re-enable, manual kWarmUp -> kRun). Not reserved: the MM controller runs
    // only in kRun, so they reach mm-input only there (run.input.pad_resume of defaults_table@3 packages). Documentation only.
    std::vector<std::string> shared_with_mm;
    std::vector<std::string> requires_caps; // @3: reader capabilities the profile requires (each in kReaderCapabilities)
};

// C-62 rev 3: the zero_until_moved latch of the two trigger axes. Lives as long as the controller (the joystick node
// keeps its axes across MM sessions); cleared while no JoyState is present (a restarted node reads 0 again). Recorded in
// the session header (input_trigger_moved) so a replay of map_pad from wbc_ticks.bin starts from the same state.
struct TriggerLatch
{
    bool l2_moved = false;
    bool r2_moved = false;
};

// Canonical button name of bit i (mmr.h order) and the bit of a name (-1 unknown).
const char *canonical_button_name(int bit);
int canonical_button_bit(const std::string &name);

// Strict parse: profile id "input-device/xbox-wbc@1", "@2" or "@3" (@2 adds shared_with_mm and web_device_equivalent; @3 adds
// requires and the trigger axis form); axes keys within {lx, ly, rx, ry, l2, r2}, each {index, scale} or (@3)
// {index, trigger: {released, pressed, zero_until_moved}} plus optional documentation strings (note; range up to @2);
// buttons keys within the canonical names; indices below the recorded A / B; reserved_for_wbc a list of strings (checked
// when resolved). Throws std::runtime_error with the reason.
InputProfile load_input_profile(const std::string &path);

// Records the JoyState of this tick (A axes, B buttons; absent JoyState -> present = false).
JoyCapture capture_joy(const JoyState *joy);

// Canonical pad state from a capture. present -> connected; age = state stamp - JoyState stamp (ns, then s).
// The same function maps the live capture and a capture read back from wbc_ticks.bin (replay, C-76); call it once per
// control tick in order: it updates the trigger latch (C-62 rev 3).
mmr_pad_state map_pad(const InputProfile &p, const JoyCapture &joy, std::int64_t state_stamp_ns, std::int64_t *age_ns,
                      TriggerLatch &latch);

// Session header fragment of C-62 rev 3: ,"input_device_reader_capabilities":[...],"input_trigger_moved":{...}
// (empty for profiles before @3, whose sessions keep the @2 header).
std::string profile_header_fields(const InputProfile &p, const TriggerLatch &latch);

} // namespace tars::wbc::t_motion_matching_joy
