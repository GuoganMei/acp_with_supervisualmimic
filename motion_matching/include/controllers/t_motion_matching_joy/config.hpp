#pragma once
// t_motion_matching_joy deployment configuration: <exp>/t_motion_matching_joy.yaml. The experiment holds only this YAML.
// WBC-side keys only; every motion-matching behaviour comes from the RuntimePackage.
//
//   runtime_package: <package name>   selects lib/mm_core/runtime_packages/<package name>/, e.g. mmrp-046dfbbb2b0742d4.
//   input_device_profile: <file>      deployment uses xbox-wbc-3.json (axis / button mapping, C-62)
//   log: {capture: full | hash | none, dir: <dir>, capacity_mb: >= 64, ring_rows: >= 256}
//                                     capture none = no step log (no session directory, no per-tick log work);
//                                     dir / capacity_mb / ring_rows are required otherwise.
//   input_joy_source: pad | pico      optional, default pad. Selects the handheld device, independently of joy/nav mode.
//                                     (input_joy_source.hpp): pad = input.joy (/hmi/joycmd); pico = input.pico_joy (/hmi/pico_cmd:
//                                     4 axes [lx, ly, rx, ry] + named buttons). Both sources use the same input-device
//                                     profile and mm-input; only the device differs.
//   nav_intent: {enabled: bool}      optional, default false. A toggles joy/nav; nav needs a capable runtime package.
//     arrival: stop | pass           optional, default stop. Arrival of a plan's last point when its meta_info.source
//                                     names none (nav_intent.hpp): stop = stop at the target and turn to its yaw (also
//                                     in place); pass = pass through it. Points before the last are always passed.
//     independent: bool             optional, default false. Facing when meta_info.source names neither independent
//                                     nor travel: true = heading independent of travel; false = face the travel direction.
//     v_override: {enabled: bool, v: number}   optional, disabled when omitted; v defaults to 0.8 m/s.
//                                             Overrides every upstream point's v (the speed cap), never the arrival.
//     stop_threshold: {position_m: number, yaw_rad: number}   defaults 0.05 m / 0.05 rad.
//                                             A single point within both thresholds cancels the goal and queue.
//   upper_override: {...}             optional. Switched at run time by the left stick click (LS), off when the chain is
//                                     entered. While on, valid teleop data (input.plan from TeleopWholebodyPlan, mani active,
//                                     fresh) overrides the upper-body joints of the handed-over window by name; legs and
//                                     pelvis stay mm-core's. A post-process of the window, not an MM behaviour.
//     joint_keywords: [substring...], include_waist: bool, blend_in_s / blend_out_s / stale_timeout_s: >= 0
//
// Runtime packages live in lib/mm_core/runtime_packages/ (package.json, compiled/, config/, manifest/, ts/,
// CHECKSUMS.sha256). Each experiment selects its package by name and owns its deployment configuration.
// Relative paths resolve against the process working directory (ts_wbc runs in /apollo).

#include <cstdint>
#include <string>
#include <vector>

namespace tars::wbc::t_motion_matching_joy
{

enum class InputJoySource
{
    kPad,  // input.joy (T pad, /hmi/joycmd)
    kPico, // input.pico_joy (/hmi/pico_cmd)
};

const char *input_joy_source_name(InputJoySource s);

// Teleop upper-body override of the window (post-process, see the yaml comment above).
// Teleop upper-body override: the switch is the left stick click (LS) at run time, always off when the chain is entered.
struct UpperOverrideConfig
{
    std::vector<std::string> joint_keywords{"shoulder", "elbow", "wrist"}; // substring match
    bool include_waist = false;
    double blend_in_s = 0.5;
    double blend_out_s = 0.5;
    double stale_timeout_s = 0.3; // <= 0: freshness left to the cyber message status
};

// Step log of the runtime (log.capture).
enum class LogCapture
{
    kFull, // every control tick with the whole window (F + 1 points from the package)
    kHash, // every control tick with the window hash only
    kNone, // no step log: no session directory, no per-tick log work
};

const char *log_capture_name(LogCapture c);

enum class NavArrival
{
    kStop, // stop at the target and turn to its yaw (MMR_NAV_ARRIVAL_STOP)
    kPass, // pass through the target (MMR_NAV_ARRIVAL_PASS)
};

const char *nav_arrival_name(NavArrival a);

struct NavVOverrideConfig
{
    bool enabled = false;
    double v = 0.8; // m/s, replaces upstream v when enabled
};

struct NavStopThresholdConfig
{
    double position_m = 0.05; // hypot(x, y)
    double yaw_rad = 0.05;    // abs(yaw)
};

struct V2Config
{
    std::string yaml_path;
    std::string runtime_package;
    bool xpgmt_preview = false; // Emit 12 poses for 11 forward differences, as in mm_play.
    std::string input_device_profile;
    std::string log_dir;
    std::int64_t log_capacity_mb = 0;
    std::int64_t log_ring_rows = 0;
    LogCapture log_capture = LogCapture::kFull;
    InputJoySource input_joy_source = InputJoySource::kPad;
    bool pace_by_feedback_time = false;
    bool nav_intent_enabled = false;
    NavArrival nav_arrival = NavArrival::kStop;
    bool nav_independent = false;
    NavVOverrideConfig nav_v_override;
    NavStopThresholdConfig nav_stop_threshold;
    UpperOverrideConfig upper_override;
};

constexpr const char *kYamlFile = "t_motion_matching_joy.yaml";
constexpr const char *kRuntimePackageRoot = "modules/ts_wbc/lib/mm_core/runtime_packages";

// Reads and validates <dir>/t_motion_matching_joy.yaml (dir = the chain's MM experiment); throws std::runtime_error with the reason.
V2Config parse_v2_config(const std::string &experiment_path);

} // namespace tars::wbc::t_motion_matching_joy
