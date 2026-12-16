#pragma once
// t_motion_matching_joy: motion matching reference generator on the shared mm-core (lib/mm_core, C ABI mmr.h), the
// TARS_WBC adapter of motion-library-workbench docs/mm-runtime-contract.md §6 (C-60..C-63). The scheduler forwards
// its reference window to the selected blind MM tracker; initialization reads this controller's YAML and package.
//
// Adapter only (C-01): every motion-matching behaviour (input dead zones, speeds, button semantics, loss handling,
// search, transitions, the 30 -> 50 Hz window) is mm-core's and the RuntimePackage's. This class
//   - init:     reads the deployment yaml (C-60) and the input-device profile, resolves the reserved combos (the WBC
//               joy_sources table and the profile's reserved_for_wbc, reserved_combos.hpp, C-62), loads the active
//               package selected by runtime_package in its experiment's YAML through mmr_open_options v2
//               (default core options, reserved_combos); joint_names / default_pos = package joints / startup pose s_0 (C-26);
//   - warm_up:  starts a log session when enabled, resets the core to s_0 (w = k = 0) and exposes the window of w = 0;
//   - run:      JoyState -> canonical pad state (input-device profile: axes, buttons, timestamp), then per
//               control tick mmr_input_step + mmr_runtime_step (official steps k = K_off(w-1)+1 .. floor(3w/5), C-12
//               rev 2) + mmr_runtime_reference (F + 1 points, F from the package) -> ManiUnifiedTrajectory (joints by name,
//               multi_dof "pelvis" wxyz -> Pose xyzw, tfs = j * double(0.02f) as given by mm-core, C-18, C-63);
//               any error, non-finite value or overrun returns false and hands nothing over (C-27);
//   - reset:    ends any log session (footer.json), the runtime becomes inactive.
// Device selection (yaml input_joy_source pad | pico, input_source.hpp) picks the handheld device. Standalone A toggles
// joy/nav when navigation is enabled and available and is then never forwarded as core pad_stop; without navigation A
// reaches mm-input unchanged (the package binding, pad_stop on current packages). Navigation goals use
// ControllerInput.nav_plan (the existing trajectory type), reference-local coordinates and an always-specified yaw.
// The window
// post-process upper_override replaces the upper-body joints by valid teleop data. Neither changes MM behaviour, and the
// step log records mm-core's window, not the overridden one.
// Step log: mm-runtime-log/2 (C-70..C-75), see log_writer.hpp and log_format.hpp.
//
// Other input bindings come from the RuntimePackage; xbox-wbc@3 leaves START available to MM. Leaving the chain and selecting it
// again calls reset() then warm_up(), which resets the runtime to startup state s_0.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "controllers/controller_base/controller_base.hpp"
#include "controllers/t_motion_matching_joy/config.hpp"
#include "controllers/t_motion_matching_joy/input_profile.hpp"
#include "controllers/t_motion_matching_joy/input_source.hpp"
#include "controllers/t_motion_matching_joy/log_format.hpp"
#include "controllers/t_motion_matching_joy/log_writer.hpp"
#include "controllers/t_motion_matching_joy/nav_intent.hpp"
#include "controllers/t_motion_matching_joy/package_store.hpp"
#include "controllers/t_motion_matching_joy/reserved_combos.hpp"
#include "mmr/mmr.h"

namespace tars::wbc
{

class MotionMatchingJoyController : public ControllerBase
{
  public:
    // joy: the WBC joy_sources table and joystick button map of the running configuration (ts_wbc_component.cpp passes
    // scheduler.joy_bindings / joy_button_map); their combos are reserved for the WBC (C-62).
    explicit MotionMatchingJoyController(t_motion_matching_joy::WbcJoyConfig joy);
    ~MotionMatchingJoyController() override;

    bool init(const ControllerInitArgs &args) override;
    std::vector<std::string> joint_names() const override { return pkg_.joint_names; }
    std::vector<double> default_pos() override { return pkg_.startup_joints; }
    bool warm_up(const ControllerInput &input) override;
    bool run(const ControllerInput &input) override;
    std::vector<JointCommand> get_joint_cmd() override { return {}; }
    bool is_trajectory_source() const override { return true; }
    std::optional<ChassisCommand> get_chassis_cmd() override { return std::nullopt; }
    std::optional<ManiUnifiedTrajectory> trajectory_output() override
    {
        if (!has_trajectory_)
            return std::nullopt;
        return trajectory_;
    }
    void reset() override;
    std::string name() const override { return "t_motion_matching_joy"; }
    bool is_ready() const override { return ready_; }

  private:
    bool step_tick(const ControllerInput &input, bool official_session_tick);
    void fail_tick(const char *op, mmr_status st, const mmr_error &e);
    void build_trajectory();
    mmr_status read_reference(const mmr_pad_state &pad, const mmr_control *override_control, mmr_error &error);
    void begin_session();
    std::string header_json(const std::string &session_id, std::int64_t started_ns) const;
    void map_state(const ControllerInput &input);
    void nav_session_start(const ControllerInput &input);
    bool select_control_source(const ControllerInput &input, mmr_pad_state &pad, std::int64_t now_ns, bool session_tick);
    void nav_before_step(const ControllerInput &input, std::int64_t now_ns);
    void nav_after_step(std::int64_t now_ns);
    void cancel_navigation(const char *reason, std::int64_t now_ns);
    // Upper-body override (yaml upper_override): refresh the teleop joint targets of this tick, then blend them into the
    // handed-over window (every point: zero-order hold of the single teleop point).
    void update_upper_override(const ControllerInput &input);
    void apply_upper_override();
    bool is_override_joint(const std::string &joint) const;

    t_motion_matching_joy::WbcJoyConfig joy_cfg_;
    std::vector<t_motion_matching_joy::ReservedCombo> reserved_;
    t_motion_matching_joy::V2Config cfg_;
    t_motion_matching_joy::InputProfile profile_;
    // C-62 rev 3: trigger zero_until_moved latch, kept across sessions (the joystick node keeps its state); recorded in
    // each session header (input_trigger_moved).
    t_motion_matching_joy::TriggerLatch trigger_latch_;
    t_motion_matching_joy::LoadedPackage pkg_;
    t_motion_matching_joy::StepLog log_;
    std::string experiment_path_;
    std::string yaml_sha256_, profile_sha256_, core_binary_sha256_; // session header provenance (init)
    mmr_runtime *rt_ = nullptr;
    mmr_runtime *preview_ = nullptr;
    std::vector<unsigned char> snapshot_;
    std::vector<double> native_storage_;
    mmr_reference_window native_window_{};
    bool ready_ = false;
    bool nav_available_ = false; // queried once at init, only when deployment enables navigation
    bool nav_mode_ = false; // joy at entry, including when the configured handheld device is Pico
    bool a_prev_ = false;
    std::uint32_t nav_seq_floor_ = 0;
    MsgStatus nav_link_prev_ = MsgStatus::kUnknown;
    std::uint64_t nav_next_id_ = 1, nav_result_seq_ = 0;
    std::vector<mmr_nav_intent> nav_buf_;
    // warm_up() .. reset(): the runtime is live and run() may be called (independent of the step log).
    bool active_ = false;
    // The step log session of this run (never set with log.capture none).
    bool log_session_ = false;
    std::uint32_t J_ = 0, F_ = 0, P_ = 0;

    // Per tick (preallocated in init).
    std::uint64_t w_ = 0;
    std::int64_t last_feedback_ns_ = 0;
    std::int64_t next_step_ns_ = 0;
    std::uint64_t k_prev_ = 0;
    std::vector<double> tfs_, root_pos_, root_quat_, joints_, yaw_;
    mmr_reference_window win_{};
    mmr_trace_row trace_{};
    std::vector<double> trace_joints_; // J joints of trace_ (mmr_runtime_trace_joints)
    std::uint8_t last_link_ = 0; // mm-input link of the latest committed official step of this session
    // MM stop indication (operator): mm-input's stopped state of the latest committed official step, when and at which
    // tick it began. Events mm_stopped / mm_resumed and a Cyber WARN line (repeated while stopped); wbc_ticks flag bit 8.
    bool mm_stopped_ = false;
    std::uint64_t mm_stopped_w_ = 0;
    std::int64_t mm_stopped_ns_ = 0;
    void note_mm_stop(bool stopped, const mmr_pad_state &pad, std::int64_t now_ns, bool session_tick);
    t_motion_matching_joy::WbcTick tick_;
    ManiUnifiedTrajectory trajectory_;
    bool has_trajectory_ = false;
    // Upper-body override state: blend weight (0 = mm-core, 1 = teleop), the teleop targets of this tick and the last
    // applied targets (held while the weight ramps out).
    // Upper-body override switch: the left stick click (LS) toggles it; starts off and is cleared by warm_up / reset.
    bool override_enabled_ = false;
    bool ls_prev_ = false;
    double override_weight_ = 0.0;
    bool override_active_ = false;
    std::unordered_map<std::string, double> teleop_upper_;
    std::unordered_map<std::string, double> override_target_;
    // point 0 as handed to the tracker after float cast (point0_identical flag, C-29) and the previous window's point 1 (C-73).
    std::vector<float> point0_f_, prev_point0_f_;
    std::vector<double> prev_point1_;
    bool have_prev_ = false;
    std::uint32_t identical_run_ = 0;
    // measured state mapping: input.state.joint_names index of each package joint (-1 missing)
    std::vector<std::string> state_names_;
    std::vector<int> state_index_;
};

} // namespace tars::wbc
