#include "controllers/t_motion_matching_joy/nav_intent.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "controllers/t_motion_matching_joy/package_store.hpp"

namespace tars::wbc::t_motion_matching_joy
{
namespace
{
double effective_v(const ChassisTrajectoryPoint &p, const NavVOverrideConfig &v_override)
{
    return v_override.enabled ? v_override.v : p.v;
}

// meta_info.source options: "mm_nav" then "_"-separated words, e.g. "mm_nav_independent_stop".
bool source_option(const TrajectoryInput &plan, const std::string &word)
{
    const std::string s = plan.mani_traj.meta_info ? plan.mani_traj.meta_info->source : "";
    if (s != "mm_nav" && s.rfind("mm_nav_", 0) != 0)
        return false;
    return (s.substr(6) + "_").find("_" + word + "_") != std::string::npos;
}

std::string num(double v)
{
    if (!std::isfinite(v))
        return "null"; // log serialization only; goal acceptance belongs to core
    char b[32];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}
}

const char *nav_cancel_reason(const TrajectoryInput &plan, const NavStopThresholdConfig &threshold)
{
    if (std::any_of(plan.estop_info.begin(), plan.estop_info.end(), [](const MotionEStopInfo &e) { return e.active; }))
        return "estop";
    if (!plan.mani_traj.chassis_trajectory || plan.mani_traj.chassis_trajectory->empty())
        return "no_points";
    const auto &points = *plan.mani_traj.chassis_trajectory;
    if (points.size() == 1 && std::hypot(points[0].x, points[0].y) <= threshold.position_m &&
        std::abs(points[0].yaw) <= threshold.yaw_rad)
        return "near_zero";
    return nullptr;
}

NavArrival nav_plan_arrival(const TrajectoryInput &plan, NavArrival fallback)
{
    if (source_option(plan, "stop"))
        return NavArrival::kStop;
    if (source_option(plan, "pass"))
        return NavArrival::kPass;
    return fallback;
}

bool nav_plan_independent(const TrajectoryInput &plan, bool fallback)
{
    if (source_option(plan, "independent"))
        return true;
    if (source_option(plan, "travel"))
        return false;
    return fallback;
}

void nav_intents_from_plan(const TrajectoryInput &plan, std::uint64_t first_id, const NavVOverrideConfig &v_override,
                           NavArrival arrival, bool independent, std::vector<mmr_nav_intent> &out)
{
    out.clear();
    const auto &points = *plan.mani_traj.chassis_trajectory;
    const std::uint32_t facing = independent ? MMR_NAV_FACING_INDEPENDENT : MMR_NAV_FACING_TRAVEL;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const auto &p = points[i];
        const double v = effective_v(p, v_override);
        mmr_nav_intent n{};
        n.struct_size = sizeof n;
        n.op = i == 0 ? MMR_NAV_OP_REPLACE : MMR_NAV_OP_APPEND;
        n.id = first_id + i;
        n.stamp_ns = plan.traj_start_ns;
        n.frame = MMR_NAV_FRAME_REFERENCE_LOCAL;
        n.facing = facing;
        // Waypoints before the last are passed; the last one stops (and turns to its yaw) or is passed.
        n.arrival = i + 1 < points.size() || arrival == NavArrival::kPass ? MMR_NAV_ARRIVAL_PASS : MMR_NAV_ARRIVAL_STOP;
        n.has_yaw = 1;
        n.x = p.x;
        n.y = p.y;
        n.yaw = p.yaw;
        n.speed_mps = v > 0.0 ? v : 0.0;
        out.push_back(n);
    }
}

std::string nav_plan_json(const TrajectoryInput &msg, std::uint64_t first_id, const NavVOverrideConfig &v_override,
                          NavArrival arrival, bool independent)
{
    const ChassisTrajectory empty;
    const auto &points = msg.mani_traj.chassis_trajectory ? *msg.mani_traj.chassis_trajectory : empty;
    std::string pts = "[";
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const ChassisTrajectoryPoint &p = points[i];
        pts += std::string(i ? "," : "") + "{\"id\":" + std::to_string(first_id + i) + ",\"x\":" + num(p.x) +
               ",\"y\":" + num(p.y) + ",\"yaw\":" + num(p.yaw) + ",\"v\":" + num(p.v) +
               ",\"effective_v\":" + num(effective_v(p, v_override)) + ",\"arrival\":\"" +
               (i + 1 < points.size() ? "pass" : nav_arrival_name(arrival)) + "\"}";
    }
    pts += "]";
    const bool estop = std::any_of(msg.estop_info.begin(), msg.estop_info.end(),
                                   [](const MotionEStopInfo &e) { return e.active; });
    return "{\"seq\":" + std::to_string(msg.seq) + ",\"stamp_ns\":" + std::to_string(msg.traj_start_ns) +
           ",\"frame_id\":\"mm_reference\",\"source\":" +
           json_string(msg.mani_traj.meta_info ? msg.mani_traj.meta_info->source : "") + ",\"facing\":\"" +
           (independent ? "independent" : "travel") +
           "\",\"estop\":" + (estop ? "true" : "false") + ",\"points\":" + pts + "}";
}

const char *nav_state_name(std::uint32_t s)
{
    static const char *const names[] = {"idle",    "approaching", "aligning", "settling", "arrived",
                                        "passed",  "cancelled",   "failed",   "rejected"};
    return s < sizeof names / sizeof *names ? names[s] : "unknown";
}

const char *nav_reason_name(std::uint32_t r)
{
    switch (r)
    {
    case MMR_NAV_REASON_NONE: return "none";
    case MMR_NAV_REASON_REPLACED: return "replaced";
    case MMR_NAV_REASON_CANCEL_REQUEST: return "cancel_request";
    case MMR_NAV_REASON_MANUAL_OVERRIDE: return "manual_override";
    case MMR_NAV_REASON_STOP_EVENT: return "stop_event";
    case MMR_NAV_REASON_MODE_SWITCH: return "mode_switch";
    case MMR_NAV_REASON_RESET: return "reset";
    case MMR_NAV_REASON_TIMEOUT: return "timeout";
    case MMR_NAV_REASON_STALLED: return "stalled";
    case MMR_NAV_REASON_HEADING_NOT_REACHED: return "heading_not_reached";
    case MMR_NAV_REASON_POSITION_NOT_REACHED: return "position_not_reached";
    case MMR_NAV_REASON_NO_SUCCESSOR: return "no_successor";
    case MMR_NAV_REJECTED_INVALID: return "rejected_invalid";
    case MMR_NAV_REJECTED_STALE_ID: return "rejected_stale_id";
    case MMR_NAV_REJECTED_NO_ALIGNMENT: return "rejected_no_alignment";
    case MMR_NAV_REJECTED_OUT_OF_RANGE: return "rejected_out_of_range";
    case MMR_NAV_REJECTED_QUEUE_FULL: return "rejected_queue_full";
    case MMR_NAV_REJECTED_STOPPED: return "rejected_stopped";
    }
    return "unknown";
}

std::string nav_result_json(const mmr_nav_result &r)
{
    return "{\"id\":" + std::to_string(r.id) + ",\"seq\":" + std::to_string(r.seq) + ",\"state\":\"" +
           nav_state_name(r.state) + "\",\"reason\":\"" + nav_reason_name(r.reason) + "\",\"k\":" + std::to_string(r.k) +
           ",\"position_error_m\":" + num(r.position_error_m) + ",\"yaw_error_rad\":" + num(r.yaw_error_rad) + "}";
}

} // namespace tars::wbc::t_motion_matching_joy
