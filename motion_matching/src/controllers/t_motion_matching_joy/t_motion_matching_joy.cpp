#include "controllers/t_motion_matching_joy/t_motion_matching_joy.hpp"

#include <algorithm>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>

#include "cyber/common/log.h"

#ifndef TARS_WBC_BUILD_COMMIT
#define TARS_WBC_BUILD_COMMIT "unknown"
#endif

namespace tars::wbc
{
namespace v2 = t_motion_matching_joy;

namespace
{
// The deployed T control period is 20 ms (50 Hz): an overrun tick is not handed over (C-25, C-27).
constexpr std::uint32_t kTickBudgetUs = 20000;
constexpr std::uint64_t kNoTick = std::numeric_limits<std::uint64_t>::max();

std::int64_t mono_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// sha256 (hex) of a file through mm-core; "unknown" when it cannot be read. Init only (session header provenance).
std::string file_sha256(const std::string &path)
{
    std::uint8_t d[MMR_SHA256_DIGEST_SIZE];
    char h[MMR_SHA256_HEX_SIZE];
    if (path.empty() || mmr_sha256_file(path.c_str(), d) != MMR_OK || mmr_sha256_hex(d, h) != MMR_OK)
        return "unknown";
    return h;
}

// The file mapped at mm-core's code in this process (the binary libmmr_core.a is linked into), from /proc/self/maps.
std::string core_binary_path()
{
    const auto addr = reinterpret_cast<std::uintptr_t>(&mmr_abi_version);
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line))
    {
        unsigned long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) != 2 || addr < lo || addr >= hi)
            continue;
        const std::size_t slash = line.find('/');
        return slash == std::string::npos ? std::string() : line.substr(slash);
    }
    return std::string();
}

std::uint32_t us_between(std::int64_t a, std::int64_t b)
{
    const std::int64_t d = (b - a) / 1000;
    return d < 0 ? 0u : static_cast<std::uint32_t>(std::min<std::int64_t>(d, 0xFFFFFFFFll));
}

std::string utc(const char *fmt)
{
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    gmtime_r(&t, &tm);
    char b[40];
    std::strftime(b, sizeof b, fmt, &tm);
    return b;
}

bool all_finite(const double *v, std::size_t n)
{
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(v[i]))
            return false;
    return true;
}

// Column lists of the row files (core/contract/mm-runtime-log-2.json) with the dimensions of this session.
std::string columns_json(std::uint32_t J, std::uint32_t P)
{
    const std::string j = std::to_string(J), p = std::to_string(P), a = std::to_string(v2::kLogAxes),
                      b = std::to_string(v2::kLogButtons), t = std::to_string(v2::kLogTopK);
    return std::string("{\"wbc_ticks.bin\":[[\"w\",\"u64\"],[\"monotonic_ns\",\"i64\"],[\"state_stamp_ns\",\"i64\"],"
                       "[\"joy_stamp_ns\",\"i64\"],[\"joy_age_ns\",\"i64\"],[\"joy_axes\",\"f32[") +
           a + "]\"],[\"joy_buttons\",\"i32[" + b +
           "]\"],[\"k_before\",\"u64\"],[\"k_after\",\"u64\"],[\"lag_q\",\"u8\"],[\"preview_last\",\"u64\"],[\"u_num\","
           "\"u8\"],[\"point0_root_pos\",\"f64[3]\"],[\"point0_root_quat_wxyz\",\"f64[4]\"],[\"point0_joints\",\"f64[" +
           j +
           "]\"],[\"window_sha256_prefix\",\"u8[16]\"],[\"flags\",\"u32\"],[\"point0_identical_run\",\"u32\"],"
           "[\"preview_revision_norm\",\"f64\"],[\"step_us\",\"u32\"],[\"reference_us\",\"u32\"],[\"handover_us\","
           "\"u32\"],[\"total_us\",\"u32\"],[\"state_q\",\"f64[" +
           j + "]\"],[\"state_dq\",\"f64[" + j +
           "]\"],[\"imu_quat_wxyz\",\"f64[4]\"],[\"imu_gyro\",\"f64[3]\"]],"
           "\"core_ticks.bin\":[[\"k\",\"u64\"],[\"w_exec\",\"u64\"],[\"pad_state\",\"f64[8]\"],[\"control\",\"f64[8]\"],"
           "[\"rule_index\",\"i32\"],[\"candidate_db_mask\",\"u64\"],[\"searched\",\"u8\"],[\"decision\",\"u8\"],"
           "[\"topk_global_index\",\"i64[" +
           t + "]\"],[\"topk_cost\",\"f64[" + t +
           "]\"],[\"continuing_cost\",\"f64\"],[\"committed_global_index\",\"i64\"],[\"play_db\",\"i32\"],[\"play_clip\","
           "\"i32\"],[\"play_frame\",\"i32\"],[\"root_pos\",\"f64[3]\"],[\"root_quat_wxyz\",\"f64[4]\"],[\"joints\",\"f64[" +
           j +
           "]\"],[\"reference_yaw\",\"f64\"],[\"notify_bits\",\"u32\"],[\"motion_unit_state\",\"i32[2]\"],[\"state_hash\","
           "\"u64\"]],\"closed_loop.bin\":[[\"k\",\"u64\"],[\"cl_flags\",\"u32\"],[\"steer_step_rad\",\"f64\"],"
           "[\"steered_rad\",\"f64\"],[\"offset_step_m\",\"f64\"],[\"output_offset_m\",\"f64\"],[\"output_shift\","
           "\"f64[2]\"],[\"output_line\",\"f64[3]\"],[\"line_event\",\"i32\"],[\"line_event_reason\",\"i32\"],"
           "[\"line_event_line\",\"f64[3]\"],[\"line_give_up_dir\",\"f64\"],[\"reseed\",\"f64[8]\"],[\"bone_offset_m\","
           "\"f64\"],[\"line_offset_m\",\"f64\"],[\"command_line\",\"f64[2]\"],[\"foot_hold\",\"f64[5]\"],"
           "[\"smoothed_root\",\"f64[2]\"],[\"unit_chain_at\",\"i32\"],[\"fag_moving\",\"i32\"],[\"excluded\","
           "\"i64[11]\"],[\"input_link\",\"u8\"],[\"input_loss_event\",\"u8\"],[\"input_recover_event\",\"u8\"],"
           "[\"input_age_s\",\"f64\"]],\"windows.bin\":{\"full\":[[\"w\",\"u64\"],[\"root_pos\",\"f64[" +
           p + "][3]\"],[\"root_quat_wxyz\",\"f64[" + p + "][4]\"],[\"joints\",\"f64[" + p + "][" + j +
           "]\"]],\"hash\":[[\"w\",\"u64\"],[\"window_sha256\",\"u8[32]\"]]}}";
}

} // namespace

MotionMatchingJoyController::MotionMatchingJoyController(v2::WbcJoyConfig joy) : joy_cfg_(std::move(joy)) {}

MotionMatchingJoyController::~MotionMatchingJoyController()
{
    if (active_)
        reset();
    log_.stop();
    if (preview_)
        mmr_runtime_destroy(preview_);
    if (rt_)
        mmr_runtime_destroy(rt_);
    if (pkg_.pkg)
        mmr_package_close(pkg_.pkg);
}

bool MotionMatchingJoyController::init(const ControllerInitArgs &args)
{
    experiment_path_ = args.experiment_path;
    try
    {
        cfg_ = v2::parse_v2_config(experiment_path_);
        profile_ = v2::load_input_profile(cfg_.input_device_profile);
    }
    catch (const std::exception &e)
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_init module=wbc reason=config exp=" << args.experiment_path
               << " what=" << e.what() << " return=false";
        return false;
    }
    try
    {
        reserved_ = v2::resolve_reserved_combos(joy_cfg_, profile_);
    }
    catch (const std::exception &e)
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_init module=wbc reason=reserved_combos exp="
               << args.experiment_path << " what=" << e.what() << " return=false";
        return false;
    }
    std::vector<std::string> combos;
    for (const auto &c : reserved_)
    {
        combos.push_back(c.canonical);
        std::string origin;
        for (const auto &o : c.origin)
            origin += (origin.empty() ? "" : ",") + o;
        AINFO << "event=reserved_combo module=wbc controller=t_motion_matching_joy combo=" << c.canonical
              << " origin=" << origin;
    }
    std::string why;
    if (!v2::load_package(cfg_.runtime_package, combos, pkg_, why))
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_init module=wbc reason=package_refused exp=" << experiment_path_
               << " what=" << why << " return=false";
        return false;
    }
    // session header provenance (mm-runtime-log/2): this controller's own files only
    yaml_sha256_ = file_sha256(cfg_.yaml_path);
    profile_sha256_ = file_sha256(profile_.path);
    core_binary_sha256_ = file_sha256(core_binary_path());
    J_ = pkg_.info.joint_count;
    constexpr std::uint32_t xpgmt_future_points = 11; // Final pose is used only for the +200 ms velocity.
    F_ = cfg_.xpgmt_preview ? xpgmt_future_points : pkg_.info.future_points;
    P_ = F_ + 1;
    mmr_error e{};
    e.struct_size = sizeof e;
    if (mmr_runtime_create(pkg_.pkg, &rt_, &e) != MMR_OK)
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_init module=wbc reason=runtime_create what=" << e.message;
        return false;
    }
    tfs_.assign(P_, 0.0);
    root_pos_.assign(3 * P_, 0.0);
    root_quat_.assign(4 * P_, 0.0);
    joints_.assign(static_cast<std::size_t>(J_) * P_, 0.0);
    yaw_.assign(P_, 0.0);
    win_ = mmr_reference_window{};
    win_.struct_size = sizeof win_;
    win_.joint_count = J_;
    win_.point_capacity = P_;
    win_.tfs = tfs_.data();
    win_.root_pos = root_pos_.data();
    win_.root_quat = root_quat_.data();
    win_.joints = joints_.data();
    win_.reference_yaw = yaw_.data();
    if (cfg_.xpgmt_preview)
    {
        const auto capacity = pkg_.info.future_points + 1;
        native_storage_.resize(static_cast<std::size_t>(capacity) * (9 + J_));
        native_window_ = win_;
        native_window_.point_capacity = capacity;
        native_window_.tfs = native_storage_.data();
        native_window_.root_pos = native_window_.tfs + capacity;
        native_window_.root_quat = native_window_.root_pos + 3 * capacity;
        native_window_.joints = native_window_.root_quat + 4 * capacity;
        native_window_.reference_yaw = native_window_.joints + J_ * capacity;
        if (capacity < P_ && mmr_runtime_create(pkg_.pkg, &preview_, &e) != MMR_OK)
        {
            AERROR << "event=op_failed op=t_motion_matching_joy_init reason=preview_create what=" << e.message;
            return false;
        }
    }
    trace_ = mmr_trace_row{};
    trace_.struct_size = sizeof trace_;
    trace_joints_.assign(J_, 0.0);
    tick_.size_joints(J_);
    point0_f_.assign(J_ + 7, 0.0f);
    prev_point0_f_.assign(J_ + 7, 0.0f);
    prev_point1_.assign(J_ + 7, 0.0);

    // Trajectory skeleton (C-63): P = F + 1 points from the package; joint names from the package;
    // multi_dof joint "pelvis". The adapter outputs positions and root poses, without velocities or frame_trajectory.
    ManiJointTrajectory jt;
    MultiDOFJointTrajectory md;
    md.joint_names = {"pelvis"};
    for (std::uint32_t j = 0; j < P_; ++j)
    {
        ManiJointTrajectoryPoint jp;
        jp.joint_names = pkg_.joint_names;
        jp.positions.assign(J_, 0.0);
        jt.points.push_back(std::move(jp));
        MultiDOFJointTrajectoryPoint mp;
        mp.transforms.resize(1);
        md.points.push_back(std::move(mp));
    }
    trajectory_ = ManiUnifiedTrajectory{};
    trajectory_.joint_trajectory = std::move(jt);
    trajectory_.multi_dof_joint_trajectory = std::move(md);
    has_trajectory_ = false;

    if (cfg_.log_capture != v2::LogCapture::kNone)
    {
        v2::StepLog::Options lo;
        lo.root = cfg_.log_dir;
        lo.capacity_bytes = static_cast<std::uint64_t>(cfg_.log_capacity_mb) << 20;
        lo.ring_rows = static_cast<std::uint32_t>(cfg_.log_ring_rows);
        lo.capture_full = cfg_.log_capture == v2::LogCapture::kFull;
        lo.joints = J_;
        lo.future_points = F_;
        if (!log_.start(lo, why))
        {
            AERROR << "event=op_failed op=t_motion_matching_joy_init module=wbc reason=step_log what=" << why;
            return false;
        }
    }
    nav_available_ = false;
    if (cfg_.nav_intent_enabled)
    {
        mmr_nav_status ns{};
        ns.struct_size = sizeof ns;
        nav_available_ = mmr_nav_status_get(rt_, &ns) == MMR_OK && ns.available;
        if (!nav_available_)
            AWARN << "event=nav_intent_unavailable module=wbc controller=t_motion_matching_joy package="
                  << pkg_.info.package_id << " effect=joy_only";
    }
    ready_ = true;
    AINFO << "event=controller_ready module=wbc name=t_motion_matching_joy exp=" << experiment_path_
          << " package_dir=" << pkg_.dir << " package=" << pkg_.info.package_id
          << " content_hash=" << pkg_.info.content_hash << " core=" << mmr_core_version()
          << " joints=" << J_ << " future_points=" << F_ << " compiled=" << static_cast<int>(pkg_.info.compiled)
          << " open_ms=" << pkg_.open_ms << " reserved_combos=" << reserved_.size()
          << " input_joy_source=" << v2::input_joy_source_name(cfg_.input_joy_source)
          << " nav_intent=" << (cfg_.nav_intent_enabled ? "on" : "off")
          << " nav_arrival=" << v2::nav_arrival_name(cfg_.nav_arrival)
          << " nav_independent=" << (cfg_.nav_independent ? "true" : "false")
          << " nav_available=" << (nav_available_ ? "true" : "false")
          << " upper_override=LS_toggle(off_at_entry) capture=" << v2::log_capture_name(cfg_.log_capture)
          << " log_dir=" << (cfg_.log_capture == v2::LogCapture::kNone ? std::string("-") : cfg_.log_dir);
    return true;
}

std::string MotionMatchingJoyController::header_json(const std::string &session_id, std::int64_t started_ns) const
{
    using v2::json_string;
    std::string names = "[";
    for (std::size_t i = 0; i < pkg_.joint_names.size(); ++i)
        names += (i ? "," : "") + json_string(pkg_.joint_names[i]);
    names += "]";
    // reserved_combos (C-62): the WBC button combos handed to mm-core at package open. A replay (web Debugger) needs them
    // to apply the same reservation to the recorded JoyState; without them a WBC combo prefix reads as an MM button.
    std::string combos = "[", origins = "{";
    for (std::size_t i = 0; i < reserved_.size(); ++i)
    {
        combos += (i ? "," : "") + json_string(reserved_[i].canonical);
        std::string o = "[";
        for (std::size_t j = 0; j < reserved_[i].origin.size(); ++j)
            o += (j ? "," : "") + json_string(reserved_[i].origin[j]);
        origins += (i ? "," : "") + json_string(reserved_[i].canonical) + ":" + o + "]";
    }
    combos += "]";
    origins += "}";
    const std::uint32_t window_row =
        cfg_.log_capture == v2::LogCapture::kFull ? v2::window_full_row_size(J_, F_) : v2::kWindowHashRowSize;
    return std::string("{\"format\":\"") + v2::kLogFormat + "\",\"session_id\":" + json_string(session_id) +
           ",\"experiment\":" + json_string(experiment_path_) + ",\"package_dir\":" + json_string(pkg_.dir) +
           ",\"package_id\":" + json_string(pkg_.info.package_id) + ",\"content_hash\":" + json_string(pkg_.info.content_hash) +
           ",\"core_version\":" + json_string(mmr_core_version()) + ",\"core_abi\":" + std::to_string(mmr_abi_version()) +
           ",\"wbc_commit\":" + json_string(TARS_WBC_BUILD_COMMIT) +
           ",\"core_binary_sha256\":" + json_string(core_binary_sha256_) +
           ",\"controller\":\"t_motion_matching_joy\",\"controller_yaml\":" + json_string(cfg_.yaml_path) +
           ",\"controller_yaml_sha256\":" + json_string(yaml_sha256_) +
           ",\"package_compiled\":" + (pkg_.info.compiled ? "true" : "false") +
           ",\"build_digest\":" + json_string(pkg_.info.build_digest) +
           ",\"source_package_id\":" + json_string(pkg_.info.source_package_id) +
           ",\"clip_transforms\":" + pkg_.clip_transforms_json +
           ",\"input_device_profile\":" + json_string(profile_.path) +
           ",\"input_device_profile_sha256\":" + json_string(profile_sha256_) + ",\"input_joy_source\":" +
           json_string(v2::input_joy_source_name(cfg_.input_joy_source)) +
           ",\"control_source_at_entry\":\"joy\",\"takeover_button\":" + (nav_available_ ? "\"a\"" : "null") +
           ",\"nav_intent_enabled\":" +
           (cfg_.nav_intent_enabled ? "true" : "false") + ",\"nav_intent_available\":" +
           (nav_available_ ? "true" : "false") + v2::profile_header_fields(profile_, trigger_latch_) +
           ",\"reserved_combos\":" + combos +
           ",\"reserved_combo_origin\":" + origins + ",\"robot\":" + json_string(pkg_.info.robot) +
           ",\"joint_names\":" + names + ",\"J\":" + std::to_string(J_) + ",\"F\":" + std::to_string(F_) +
           ",\"T\":" + std::to_string(v2::kLogTopK) + ",\"A\":" + std::to_string(v2::kLogAxes) +
           ",\"B\":" + std::to_string(v2::kLogButtons) + ",\"row_version\":" + std::to_string(MMR_TRACE_ROW_VERSION) +
           ",\"closed_loop_version\":" + std::to_string(v2::kClosedLoopVersion) +
           ",\"w_to_k\":\"K_off(w) = floor(3w/5) (mmr-semantics/1 C-12 rev 2; mmr_official_tick_for)\","
           "\"monotonic_clock\":\"CLOCK_MONOTONIC (std::chrono::steady_clock), ns\",\"capture\":\"" +
           v2::log_capture_name(cfg_.log_capture) + "\",\"ring_rows\":" + std::to_string(cfg_.log_ring_rows) +
           ",\"row_sizes\":{\"wbc_ticks.bin\":" + std::to_string(v2::wbc_row_size(J_)) + ",\"core_ticks.bin\":" +
           std::to_string(v2::core_row_size(J_)) + ",\"closed_loop.bin\":" + std::to_string(v2::kClosedLoopRowSize) +
           ",\"windows.bin\":" + std::to_string(window_row) + "},\"columns\":" + columns_json(J_, P_) +
           ",\"window_sha256\":\"sha256 of the windows.bin capture=full row without w (root_pos, root_quat_wxyz, joints)\","
           "\"flags_bits\":{\"0\":\"handed_over\",\"1\":\"preview_end_hold\",\"2\":\"preview_revision\",\"3\":\"error\","
           "\"4\":\"overrun\",\"5\":\"input_lost (mmr_trace_row.input_link of the latest committed official step in 2..5: "
           "lost_disconnected, lost_stale, recovering, awaiting_neutral)\",\"6\":\"point0_identical_to_previous\",\"7\":"
           "\"joy_present\",\"8\":\"mm_stopped (mm-input stop state of the latest committed official step; "
           "events mm_stopped / mm_resumed)\"},"
           "\"events_from_core\":\"input_lost / input_restored / line / reseed / reseed_done are written from closed_loop.bin "
           "(mm-core's record of each official step)\","
           "\"tick_budget_us\":" +
           std::to_string(kTickBudgetUs) + ",\"started_monotonic_ns\":" + std::to_string(started_ns) +
           ",\"started_wall_utc\":\"" + utc("%Y-%m-%dT%H:%M:%SZ") + "\"}\n";
}

void MotionMatchingJoyController::begin_session()
{
    const std::int64_t started = mono_ns();
    const std::string session_id = std::to_string(started) + "-" + std::filesystem::path(experiment_path_).filename().string();
    auto info = std::make_unique<v2::SessionInfo>();
    info->dir = cfg_.log_dir + "/" + utc("%Y%m%d") + "/" + session_id;
    info->header_json = header_json(session_id, started);
    log_session_ = log_.begin_session(std::move(info));
    if (!log_session_)
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_session module=wbc reason=log_begin_failed"
               << " return=continue_without_log";
        return;
    }
    log_.event(started, kNoTick, "session_start",
               "{\"session_id\":" + v2::json_string(session_id) + ",\"experiment\":" + v2::json_string(experiment_path_) +
                   ",\"package_dir\":" + v2::json_string(pkg_.dir) + "}");
}

bool MotionMatchingJoyController::warm_up(const ControllerInput &input)
{
    if (!ready_)
        return false;
    if (active_)
        reset(); // a run without reset(): close it before the new one (C-27 session reset)
    mmr_error e{};
    e.struct_size = sizeof e;
    // C-26: the window handed over at warm-up is the window of w = 0 (point 0 = s_0) with this tick's pad sample;
    // computed on a reset runtime, then the runtime is reset again so the first run() is w = 0.
    if (mmr_runtime_reset(rt_, &e) != MMR_OK)
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_warm_up module=wbc what=" << e.message;
        return false;
    }
    w_ = 0;
    k_prev_ = 0;
    nav_session_start(input);
    const bool ok = step_tick(input, false);
    if (mmr_runtime_reset(rt_, &e) != MMR_OK)
    {
        AERROR << "event=op_failed op=t_motion_matching_joy_warm_up module=wbc what=" << e.message;
        has_trajectory_ = false;
        return false;
    }
    w_ = 0;
    k_prev_ = 0;
    have_prev_ = false;
    identical_run_ = 0;
    last_link_ = 0;
    mm_stopped_ = false;
    override_enabled_ = false;
    ls_prev_ = false;
    override_weight_ = 0.0;
    override_active_ = false;
    override_target_.clear();
    if (!ok)
        return false;
    active_ = true;
    if (cfg_.log_capture != v2::LogCapture::kNone)
        begin_session();
    return true;
}

bool MotionMatchingJoyController::run(const ControllerInput &input)
{
    if (!ready_ || !active_)
    {
        AWARN << "event=op_failed op=t_motion_matching_joy_run module=wbc reason="
              << (ready_ ? "not_warmed_up" : "not_ready") << " return=false";
        has_trajectory_ = false;
        return false;
    }
    if (!cfg_.pace_by_feedback_time)
        return step_tick(input, true);

    constexpr std::int64_t period_ns = 20'000'000;
    const auto now = input.state.timestamp_ns;
    if (now <= 0 || now > std::numeric_limits<std::int64_t>::max() - period_ns)
    {
        has_trajectory_ = false;
        return false;
    }
    if (now < last_feedback_ns_)
        next_step_ns_ = 0;
    last_feedback_ns_ = now;
    if (now < next_step_ns_)
        return has_trajectory_;
    next_step_ns_ = next_step_ns_ > 0 && now - next_step_ns_ < period_ns
                        ? next_step_ns_ + period_ns : now + period_ns;
    return step_tick(input, true);
}

void MotionMatchingJoyController::reset()
{
    if (log_session_)
    {
        const std::int64_t now = mono_ns();
        log_.event(now, w_ ? w_ - 1 : kNoTick, "session_end", "{\"reason\":\"reset\",\"ticks\":" + std::to_string(w_) + "}");
        log_.end_session(now);
        log_session_ = false;
    }
    active_ = false;
    last_feedback_ns_ = 0;
    next_step_ns_ = 0;
    nav_mode_ = false;
    a_prev_ = false;
    if (rt_)
    {
        mmr_error e{};
        e.struct_size = sizeof e;
        mmr_runtime_reset(rt_, &e);
    }
    has_trajectory_ = false;
    w_ = 0;
    k_prev_ = 0;
    have_prev_ = false;
    identical_run_ = 0;
    last_link_ = 0;
    mm_stopped_ = false;
    override_enabled_ = false;
    ls_prev_ = false;
    override_weight_ = 0.0;
    override_active_ = false;
    override_target_.clear();
}

void MotionMatchingJoyController::nav_session_start(const ControllerInput &input)
{
    nav_mode_ = false;
    nav_seq_floor_ = input.nav_plan ? input.nav_plan->seq : 0;
    nav_link_prev_ = input.nav_plan_status;
    // Goal IDs stay monotonic for this runtime, including across reset/warm-up sessions.
    // Start this log session after results already produced by reset; this is a result cursor, not a capability check.
    if (nav_available_)
    {
        mmr_nav_status ns{};
        ns.struct_size = sizeof ns;
        if (mmr_nav_status_get(rt_, &ns) == MMR_OK)
            nav_result_seq_ = ns.result_seq;
    }
}

void MotionMatchingJoyController::cancel_navigation(const char *reason, std::int64_t now_ns)
{
    mmr_error e{};
    e.struct_size = sizeof e;
    const mmr_status st = mmr_nav_cancel(rt_, 0, &e);
    if (st != MMR_OK)
        AWARN << "event=op_failed op=mmr_nav_cancel module=wbc status=" << st << " what=" << e.message;
    if (log_session_)
        log_.event(now_ns, w_, "nav_cancel", "{\"seq\":" + std::to_string(nav_seq_floor_) +
                   ",\"reason\":" + v2::json_string(reason) + ",\"status\":" + std::to_string(st) + "}");
}

bool MotionMatchingJoyController::select_control_source(const ControllerInput &input, mmr_pad_state &pad,
                                                       std::int64_t now_ns, bool session_tick)
{
    const std::uint64_t a = std::uint64_t{1} << v2::canonical_button_bit("a");
    const bool down = (pad.buttons & a) != 0;
    bool changed = false;
    // Standalone A only; a custom WBC single-A binding remains reserved as well.
    const bool reserved = std::any_of(reserved_.begin(), reserved_.end(), [&](const v2::ReservedCombo &c) {
        return (pad.buttons & c.bits) == c.bits;
    });
    if (session_tick && nav_available_ && down && !a_prev_ && pad.buttons == a && !reserved)
    {
        nav_mode_ = !nav_mode_;
        changed = true;
        nav_seq_floor_ = input.nav_plan ? std::max(nav_seq_floor_, input.nav_plan->seq) : nav_seq_floor_;
        nav_link_prev_ = input.nav_plan_status;
        if (!nav_mode_)
            cancel_navigation("takeover", now_ns);
        AINFO << "event=control_source_switch module=wbc controller=t_motion_matching_joy source="
              << (nav_mode_ ? "nav" : "joy") << " seq_floor=" << nav_seq_floor_;
        if (log_session_)
            log_.event(now_ns, w_, "control_source_switch", std::string("{\"source\":\"") +
                       (nav_mode_ ? "nav" : "joy") + "\",\"seq_floor\":" + std::to_string(nav_seq_floor_) + "}");
    }
    a_prev_ = down;
    // With navigation available A is the WBC takeover and never core pad_stop, including combo prefixes. Without it A
    // reaches mm-input unchanged: the package's run.input binding (pad_stop on A) stays in effect.
    if (nav_available_)
        pad.buttons &= ~a;
    if (nav_mode_ || changed)
    {
        pad = mmr_pad_state{};
        pad.struct_size = sizeof pad;
        pad.connected = 1; // Navigation does not depend on the handheld device staying connected.
    }
    return changed;
}

void MotionMatchingJoyController::nav_before_step(const ControllerInput &input, std::int64_t now_ns)
{
    if (input.nav_plan_status == MsgStatus::kLost && nav_link_prev_ != MsgStatus::kLost)
    {
        AWARN << "event=nav_topic_lost module=wbc controller=t_motion_matching_joy action=cancel_and_stand";
        cancel_navigation("topic_lost", now_ns);
    }
    nav_link_prev_ = input.nav_plan_status;
    if (input.nav_plan_status != MsgStatus::kReady || !input.nav_plan || input.nav_plan->seq <= nav_seq_floor_)
        return;
    const TrajectoryInput &plan = *input.nav_plan;
    nav_seq_floor_ = plan.seq;
    if (const char *reason = v2::nav_cancel_reason(plan, cfg_.nav_stop_threshold))
    {
        cancel_navigation(reason, now_ns);
        return;
    }
    const v2::NavArrival arrival = v2::nav_plan_arrival(plan, cfg_.nav_arrival);
    const bool independent = v2::nav_plan_independent(plan, cfg_.nav_independent);
    v2::nav_intents_from_plan(plan, nav_next_id_, cfg_.nav_v_override, arrival, independent, nav_buf_);
    if (log_session_)
        log_.event(now_ns, w_, "nav_submit",
                   v2::nav_plan_json(plan, nav_next_id_, cfg_.nav_v_override, arrival, independent));
    for (const auto &n : nav_buf_)
    {
        mmr_error e{};
        e.struct_size = sizeof e;
        const mmr_status st = mmr_nav_submit(rt_, &n, &e);
        if (st != MMR_OK)
            AWARN << "event=op_failed op=mmr_nav_submit module=wbc id=" << n.id << " status=" << st << " what=" << e.message;
    }
    nav_next_id_ += nav_buf_.size();
}

void MotionMatchingJoyController::nav_after_step(std::int64_t now_ns)
{
    mmr_nav_result results[16];
    std::uint32_t count = 0;
    if (mmr_nav_results(rt_, nav_result_seq_, results, 16, &count) != MMR_OK)
        return;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        const auto &r = results[i];
        nav_result_seq_ = r.seq;
        AINFO << "event=nav_result module=wbc id=" << r.id << " state=" << v2::nav_state_name(r.state)
              << " reason=" << v2::nav_reason_name(r.reason);
        if (log_session_)
            log_.event(now_ns, w_, "nav_result", v2::nav_result_json(r));
    }
}

void MotionMatchingJoyController::note_mm_stop(bool stopped, const mmr_pad_state &pad, std::int64_t now_ns,
                                                 bool session_tick)
{
    constexpr std::uint64_t kReminderTicks = 250; // 5 s at 50 Hz
    if (stopped == mm_stopped_)
    {
        if (stopped && w_ > mm_stopped_w_ && (w_ - mm_stopped_w_) % kReminderTicks == 0)
            AWARN << "event=mm_stopped module=wbc controller=t_motion_matching_joy state=still_stopped stopped_s="
                  << (now_ns - mm_stopped_ns_) / 1000000000 << " hint=centre_both_sticks_then_press_START";
        return;
    }
    mm_stopped_ = stopped;
    if (!session_tick)
        return; // warm-up tick: the runtime is reset after it
    if (stopped)
    {
        mm_stopped_w_ = w_;
        mm_stopped_ns_ = now_ns;
        std::string held;
        for (int i = 0; i < v2::kCanonicalButtons; ++i)
            if (pad.buttons & (std::uint64_t{1} << i))
                held += std::string(held.empty() ? "" : ",") + "\"" + v2::canonical_button_name(i) + "\"";
        AWARN << "event=mm_stopped module=wbc controller=t_motion_matching_joy state=stopped w=" << w_
              << " k=" << trace_.k << " buttons=[" << held << "] hint=centre_both_sticks_then_press_START";
        log_.event(now_ns, w_, "mm_stopped",
                   "{\"k\":" + std::to_string(trace_.k) + ",\"buttons\":[" + held + "],\"connected\":" +
                       (pad.connected ? "true" : "false") + "}");
    }
    else
    {
        const double s = static_cast<double>(now_ns - mm_stopped_ns_) * 1e-9;
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.3f", s);
        AINFO << "event=mm_resumed module=wbc controller=t_motion_matching_joy w=" << w_ << " k=" << trace_.k
              << " stopped_s=" << buf;
        log_.event(now_ns, w_, "mm_resumed",
                   "{\"k\":" + std::to_string(trace_.k) + ",\"stopped_s\":" + buf + ",\"stopped_ticks\":" +
                       std::to_string(w_ - mm_stopped_w_) + "}");
    }
}

void MotionMatchingJoyController::fail_tick(const char *op, mmr_status st, const mmr_error &e)
{
    has_trajectory_ = false;
    tick_.flags |= v2::kFlagError;
    AWARN << "event=op_failed op=" << op << " module=wbc controller=t_motion_matching_joy w=" << w_
          << " status=" << st << " path=" << e.path << " what=" << e.message << " return=false";
    if (log_session_)
        log_.event(mono_ns(), w_, "run_error",
                   std::string("{\"op\":\"") + op + "\",\"status\":" + std::to_string(st) + ",\"path\":" +
                       v2::json_string(e.path) + ",\"message\":" + v2::json_string(e.message) + "}");
}

mmr_status MotionMatchingJoyController::read_reference(const mmr_pad_state &pad, const mmr_control *override_control,
                                                       mmr_error &error)
{
    if (!cfg_.xpgmt_preview)
        return mmr_runtime_reference(rt_, w_, &win_, &error);

    auto &native = native_window_;
    auto status = mmr_runtime_reference(rt_, w_, &native, &error);
    if (status != MMR_OK)
        return status;
    if (!native.point_count || native.point_count != native.point_capacity)
        return MMR_E_STATE;
    win_.flags = native.flags;
    win_.point_count = P_;
    const auto copy_point = [&](std::uint32_t src, std::uint32_t dst) {
        std::copy_n(native.joints + src * J_, J_, joints_.data() + dst * J_);
        std::copy_n(native.root_pos + src * 3, 3, root_pos_.data() + dst * 3);
        std::copy_n(native.root_quat + src * 4, 4, root_quat_.data() + dst * 4);
        yaw_[dst] = native.reference_yaw[src];
        tfs_[dst] = dst * 0.02;
    };
    const auto live_points = std::min(native.point_count, P_);
    for (std::uint32_t i = 0; i < live_points; ++i)
        copy_point(i, i);
    if (live_points == P_)
        return MMR_OK;

    // Hold this tick's input and roll a copy forward, leaving the live matcher untouched.
    std::size_t length = 0;
    status = mmr_runtime_snapshot(rt_, snapshot_.data(), snapshot_.size(), &length, &error);
    if (status == MMR_E_BUFFER_TOO_SMALL)
    {
        snapshot_.resize(length);
        status = mmr_runtime_snapshot(rt_, snapshot_.data(), snapshot_.size(), &length, &error);
    }
    if (status != MMR_OK)
        return status;
    status = mmr_runtime_restore(preview_, snapshot_.data(), length, &error);
    if (status != MMR_OK)
        return status;
    for (std::uint32_t dst = live_points; dst < P_; ++dst)
    {
        mmr_control control{};
        control.struct_size = sizeof control;
        status = mmr_input_step(preview_, &pad, &control);
        if (status != MMR_OK)
            return status;
        mmr_step_out step{};
        step.struct_size = sizeof step;
        status = mmr_runtime_step(preview_, override_control, nullptr, &step, &error);
        if (status != MMR_OK)
            return status;
        status = mmr_runtime_reference(preview_, w_ + dst - live_points + 1, &native, &error);
        if (status != MMR_OK)
            return status;
        if (native.point_count != native.point_capacity)
            return MMR_E_STATE;
        copy_point(native.point_count - 1, dst);
    }
    return MMR_OK;
}

void MotionMatchingJoyController::build_trajectory()
{
    auto &jt = *trajectory_.joint_trajectory;
    auto &md = *trajectory_.multi_dof_joint_trajectory;
    for (std::uint32_t j = 0; j < P_; ++j)
    {
        ManiJointTrajectoryPoint &jp = jt.points[j];
        std::memcpy(jp.positions.data(), joints_.data() + static_cast<std::size_t>(j) * J_, sizeof(double) * J_);
        jp.time_from_start_sec = tfs_[j];
        // pelvis: core world-frame root pose, quaternion wxyz -> Pose (xyzw fields).
        Pose &pose = md.points[j].transforms[0];
        pose.position_valid = true;
        pose.x = root_pos_[3 * j + 0];
        pose.y = root_pos_[3 * j + 1];
        pose.z = root_pos_[3 * j + 2];
        pose.qw = root_quat_[4 * j + 0];
        pose.qx = root_quat_[4 * j + 1];
        pose.qy = root_quat_[4 * j + 2];
        pose.qz = root_quat_[4 * j + 3];
        md.points[j].time_from_start_sec = tfs_[j];
    }
}

// Longest keyword wins (same rule as t_heft match_keyword), so "waist" and "waist_yaw" never depend on iteration order.
bool MotionMatchingJoyController::is_override_joint(const std::string &joint) const
{
    for (const auto &kw : cfg_.upper_override.joint_keywords)
        if (!kw.empty() && joint.find(kw) != std::string::npos)
            return true;
    return cfg_.upper_override.include_waist && joint.find("waist") != std::string::npos;
}

void MotionMatchingJoyController::update_upper_override(const ControllerInput &input)
{
    const v2::UpperOverrideConfig &o = cfg_.upper_override;
    teleop_upper_.clear();
    // Valid teleop: a TeleopWholebodyPlan (not an e2e plan routed under the same chain), mani active, a joint point, fresh.
    const auto &jt = input.plan.mani_traj.joint_trajectory;
    bool valid = input.plan.mani_from_teleop && input.plan.is_mani_active && jt && !jt->points.empty();
    if (valid && o.stale_timeout_s > 0.0 && input.plan.traj_start_ns > 0)
    {
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::system_clock::now().time_since_epoch())
                                     .count();
        const double age_s = static_cast<double>(now - input.plan.traj_start_ns) * 1e-9;
        if (age_s > o.stale_timeout_s)
        {
            valid = false;
            AWARN_EVERY(100) << "event=op_warn op=t_motion_matching_joy_upper_override module=wbc reason=teleop_stale age_ms="
                             << age_s * 1e3 << " threshold_ms=" << o.stale_timeout_s * 1e3 << " action=release_override";
        }
    }
    if (valid)
    {
        const ManiJointTrajectoryPoint &p = jt->points.front();
        for (std::size_t i = 0; i < p.joint_names.size() && i < p.positions.size(); ++i)
            if (is_override_joint(p.joint_names[i]) && std::isfinite(p.positions[i]))
                teleop_upper_[p.joint_names[i]] = p.positions[i];
    }
    const bool active = override_enabled_ && !teleop_upper_.empty();
    if (active != override_active_)
    {
        AINFO << "event=upper_override module=wbc controller=t_motion_matching_joy state=" << (active ? "enter" : "exit")
              << " joints=" << teleop_upper_.size();
        override_active_ = active;
    }
    // Linear blend weight towards 1 (teleop) or 0 (mm-core); 0 s = immediate.
    const double dt = 0.02; // control period (window tfs step)
    const double target = active ? 1.0 : 0.0;
    const double span = active ? o.blend_in_s : o.blend_out_s;
    const double rate = span > 0.0 ? dt / span : 1.0;
    override_weight_ = target > override_weight_ ? std::min(target, override_weight_ + rate)
                                                 : std::max(target, override_weight_ - rate);
    if (active)
        override_target_ = teleop_upper_; // ramping out keeps the last teleop targets (continuous blend)
    else if (override_weight_ <= 0.0)
        override_target_.clear();
}

void MotionMatchingJoyController::apply_upper_override()
{
    if (override_weight_ <= 0.0 || override_target_.empty())
        return;
    const double w = override_weight_;
    auto &jt = *trajectory_.joint_trajectory;
    for (ManiJointTrajectoryPoint &p : jt.points)
        for (std::size_t i = 0; i < p.joint_names.size() && i < p.positions.size(); ++i)
        {
            const auto it = override_target_.find(p.joint_names[i]);
            if (it != override_target_.end())
                p.positions[i] = (1.0 - w) * p.positions[i] + w * it->second;
        }
}

void MotionMatchingJoyController::map_state(const ControllerInput &input)
{
    const RobotState &s = input.state;
    if (s.joint_names != state_names_)
    {
        state_names_ = s.joint_names;
        state_index_.assign(J_, -1);
        for (std::uint32_t i = 0; i < J_; ++i)
            for (std::size_t k = 0; k < s.joint_names.size(); ++k)
                if (s.joint_names[k] == pkg_.joint_names[i])
                    state_index_[i] = static_cast<int>(k);
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::uint32_t i = 0; i < J_; ++i)
    {
        const int k = state_index_.empty() ? -1 : state_index_[i];
        tick_.state_q[i] = k >= 0 && static_cast<std::size_t>(k) < s.q.size() ? s.q[k] : nan;
        tick_.state_dq[i] = k >= 0 && static_cast<std::size_t>(k) < s.dq.size() ? s.dq[k] : nan;
    }
    if (s.imu)
    {
        tick_.imu_quat_wxyz[0] = s.imu->quat[3];
        tick_.imu_quat_wxyz[1] = s.imu->quat[0];
        tick_.imu_quat_wxyz[2] = s.imu->quat[1];
        tick_.imu_quat_wxyz[3] = s.imu->quat[2];
        for (int i = 0; i < 3; ++i)
            tick_.imu_gyro[i] = s.imu->gyro[i];
    }
    else
    {
        for (double &x : tick_.imu_quat_wxyz)
            x = nan;
        for (double &x : tick_.imu_gyro)
            x = nan;
    }
}

bool MotionMatchingJoyController::step_tick(const ControllerInput &input, bool session_tick)
{
    const std::int64_t t0 = mono_ns();
    v2::WbcTick &t = tick_;
    t.clear();
    t.w = w_;
    t.monotonic_ns = t0;
    t.state_stamp_ns = input.state.timestamp_ns;
    // The selected handheld device, kept in the log even when core receives neutral input in nav mode.
    const std::optional<JoyState> src = v2::source_joy_state(cfg_.input_joy_source, profile_, input);
    t.joy = v2::capture_joy(src ? &*src : nullptr);
    if (t.joy.present)
        t.flags |= v2::kFlagJoyPresent;
    mmr_pad_state pad = v2::map_pad(profile_, t.joy, t.state_stamp_ns, &t.joy_age_ns, trigger_latch_);
    // Upper-body override switch: left stick click (LS), rising edge. LS has no mm-input binding and no joy_sources combo,
    // so it reaches this controller only as a plain pad button.
    {
        const int ls_bit = v2::canonical_button_bit("ls");
        const bool ls_down = ls_bit >= 0 && (pad.buttons & (std::uint64_t{1} << ls_bit)) != 0;
        if (ls_down && !ls_prev_)
        {
            override_enabled_ = !override_enabled_;
            AINFO << "event=upper_override_switch module=wbc controller=t_motion_matching_joy state="
                  << (override_enabled_ ? "on" : "off");
        }
        ls_prev_ = ls_down;
    }
    const bool source_changed = select_control_source(input, pad, t0, session_tick);
    if (session_tick && nav_mode_)
        nav_before_step(input, t0);
    mmr_schedule sch{};
    sch.struct_size = sizeof sch;
    mmr_point_source ps{};
    ps.struct_size = sizeof ps;
    mmr_schedule_for(w_, pkg_.info.future_points, &sch);
    mmr_reference_point_for(w_, &ps);
    t.k_before = k_prev_;
    t.lag_q = static_cast<std::uint8_t>(ps.lag_q);
    t.u_num = static_cast<std::uint8_t>(ps.u_num);
    t.preview_last = sch.preview_last;

    mmr_error e{};
    e.struct_size = sizeof e;
    bool ok = true;
    bool stepped = false;    // mmr_runtime_step was called: the core advanced its control tick w
    bool step_ok = false;    // ... and succeeded: its trace row belongs to this tick
    std::int64_t t1 = t0, t2 = t0, t3 = t0;
    // control: mm-input's view for the next core step with this tick's sample (a copy, nothing committed); on a tick
    // that commits an official step it is that step's (same held sample), so its stopped flag is the committed one.
    mmr_control ctl{};
    ctl.struct_size = sizeof ctl;
    mmr_status st = mmr_input_step(rt_, &pad, &ctl);
    if (st != MMR_OK)
    {
        fail_tick("mmr_input_step", st, e);
        ok = false;
    }
    mmr_step_out so{};
    so.struct_size = sizeof so;
    if (ok)
    {
        // Neutral raw input can leave filtered velocity or a latched R3 turn in mm-input. Explicit neutral control
        // keeps those from driving/cancelling navigation, without resetting the runtime or handheld input state.
        const bool neutral_control = nav_mode_ || source_changed;
        if (neutral_control)
        {
            std::fill(std::begin(ctl.cmd), std::end(ctl.cmd), 0.0);
            ctl.turn_active = ctl.turn_hold = ctl.turn_has_next = 0;
            ctl.turn_remaining = ctl.turn_next = ctl.turn_aim = 0.0;
            ctl.nav_manual = 1;
        }
        st = mmr_runtime_step(rt_, neutral_control ? &ctl : nullptr, nullptr, &so, &e);
        stepped = true;
        if (st != MMR_OK)
        {
            fail_tick("mmr_runtime_step", st, e);
            ok = false;
        }
        else
        {
            step_ok = true;
            t.k_after = so.k;
            if (session_tick && nav_available_)
                nav_after_step(t0);
        }
    }
    t1 = mono_ns();
    if (ok)
    {
        st = read_reference(pad, (nav_mode_ || source_changed) ? &ctl : nullptr, e);
        if (st != MMR_OK)
        {
            fail_tick("mmr_runtime_reference", st, e);
            ok = false;
        }
        else if (!all_finite(root_pos_.data(), root_pos_.size()) || !all_finite(root_quat_.data(), root_quat_.size()) ||
                 !all_finite(joints_.data(), joints_.size()))
        {
            // never hand NaN / Inf to the tracker (runtime safety; point count and tfs are mm-core's contract, C-18)
            mmr_error x{};
            std::snprintf(x.message, sizeof x.message, "non-finite window value");
            fail_tick("window_check", MMR_E_NON_FINITE, x);
            ok = false;
        }
    }
    t2 = mono_ns();
    if (ok)
    {
        if (win_.flags & (1u << 1))
            t.flags |= v2::kFlagPreviewEndHold;
        std::memcpy(t.point0_root_pos, root_pos_.data(), 3 * sizeof(double));
        std::memcpy(t.point0_root_quat, root_quat_.data(), 4 * sizeof(double));
        std::memcpy(t.point0_joints.data(), joints_.data(), J_ * sizeof(double));
        build_trajectory();
        update_upper_override(input);
        apply_upper_override();
        has_trajectory_ = true;
    }
    t3 = mono_ns();

    trace_.struct_size = sizeof trace_;
    trace_.valid = 0;
    // Only after a successful step: a failed mmr_runtime_step leaves the previous step's row in the trace.
    if (step_ok && mmr_runtime_trace(rt_, &trace_, 1, &e) != MMR_OK)
        trace_.valid = 0;
    std::uint32_t trace_joint_count = 0;
    if (trace_.valid && mmr_runtime_trace_joints(rt_, trace_joints_.data(), J_, &trace_joint_count, &e) != MMR_OK)
        trace_.valid = 0;
    // input_lost (bit5): mm-core's link state of the latest committed official step (no inference here).
    if (trace_.valid)
        last_link_ = trace_.input_link;
    if (v2::link_lost(last_link_))
        t.flags |= v2::kFlagInputLost;
    if (trace_.valid)
        note_mm_stop(ctl.stopped != 0, pad, t0, session_tick);
    if (mm_stopped_)
        t.flags |= v2::kFlagMmStopped;

    // Per-tick diagnostics are log content only: with log.capture none they are not computed.
    const bool logging = cfg_.log_capture != v2::LogCapture::kNone;
    if (ok && logging)
    {
        // Point 0 identical to the previous tick (C-29 flag bit 6 and run length; float cast of joints, root position, root
        // quaternion). Recorded only: t_heft holds on the Pico hold buttons, not on identical reference frames.
        for (std::uint32_t i = 0; i < J_; ++i)
            point0_f_[i] = static_cast<float>(joints_[i]);
        for (int i = 0; i < 3; ++i)
            point0_f_[J_ + i] = static_cast<float>(root_pos_[i]);
        for (int i = 0; i < 4; ++i)
            point0_f_[J_ + 3 + i] = static_cast<float>(root_quat_[i]);
        if (have_prev_ && std::memcmp(point0_f_.data(), prev_point0_f_.data(), point0_f_.size() * sizeof(float)) == 0)
        {
            ++identical_run_;
            t.flags |= v2::kFlagPoint0Identical;
        }
        else
        {
            identical_run_ = 0;
        }
        t.point0_identical_run = identical_run_;
        // Preview revision (C-73): point 0 now vs the previous window's prediction for this time (its point 1).
        if (have_prev_ && P_ > 1)
        {
            double s2 = 0;
            bool differ = false;
            for (int i = 0; i < 3; ++i)
            {
                const double d = root_pos_[i] - prev_point1_[i];
                s2 += d * d;
                differ = differ || root_pos_[i] != prev_point1_[i];
            }
            for (int i = 0; i < 4; ++i)
            {
                const double d = root_quat_[i] - prev_point1_[3 + i];
                s2 += d * d;
                differ = differ || root_quat_[i] != prev_point1_[3 + i];
            }
            for (std::uint32_t i = 0; i < J_; ++i)
            {
                const double d = joints_[i] - prev_point1_[7 + i];
                s2 += d * d;
                differ = differ || joints_[i] != prev_point1_[7 + i];
            }
            if (differ)
            {
                t.flags |= v2::kFlagPreviewRevision;
                t.preview_revision_norm = std::sqrt(s2);
            }
        }
        if (P_ > 1)
        {
            std::memcpy(prev_point1_.data(), root_pos_.data() + 3, 3 * sizeof(double));
            std::memcpy(prev_point1_.data() + 3, root_quat_.data() + 4, 4 * sizeof(double));
            std::memcpy(prev_point1_.data() + 7, joints_.data() + J_, J_ * sizeof(double));
        }
        prev_point0_f_.swap(point0_f_);
        have_prev_ = true;
    }
    else if (!ok)
    {
        have_prev_ = false;
        identical_run_ = 0;
    }

    map_state(input);
    const std::int64_t t4 = mono_ns();
    t.step_us = us_between(t0, t1);
    t.reference_us = us_between(t1, t2);
    t.handover_us = us_between(t2, t3);
    t.total_us = us_between(t0, t4);
    if (ok && t.total_us > kTickBudgetUs)
    {
        t.flags |= v2::kFlagOverrun;
        has_trajectory_ = false;
        ok = false;
        AWARN << "event=op_failed op=t_motion_matching_joy_run module=wbc reason=overrun w=" << w_
              << " total_us=" << t.total_us << " budget_us=" << kTickBudgetUs << " return=false";
        if (session_tick)
            log_.event(t0, w_, "overrun", "{\"total_us\":" + std::to_string(t.total_us) + ",\"budget_us\":" +
                                              std::to_string(kTickBudgetUs) + "}");
    }
    if (ok)
        t.flags |= v2::kFlagHandedOver;

    if (session_tick && logging)
    {
        v2::StepLog::Slot slot;
        if (log_.acquire_tick(w_, t0, slot))
        {
            v2::pack_wbc_row(t, J_, slot.wbc);
            *slot.has_core = trace_.valid != 0;
            if (trace_.valid)
            {
                v2::pack_core_row(trace_, trace_joints_.data(), J_, slot.core);
                v2::pack_closed_loop_row(trace_, slot.closed_loop);
            }
            v2::pack_window_full(w_, win_, J_, P_, slot.window);
            log_.publish();
        }
    }
    if (stepped)
    {
        if (step_ok)
            k_prev_ = so.k;
        ++w_;
    }
    return ok;
}

} // namespace tars::wbc
