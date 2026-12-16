#pragma once
// Navigation uses WholeBodyMotionPlan -> TrajectoryInput, including its existing chassis points.
// New seq replaces the goal list; empty/estop/single near-zero point cancels.
// Frame is always MM reference-local, yaw always specified. v is only the speed cap (0 = package default); deployment
// can override it. Arrival: points before the last are passed; the last stops at the target (and turns to its yaw in
// place) or is passed. meta_info.source "mm_nav" + "_"-separated options selects facing (independent | travel) and the
// last point's arrival (stop | pass), e.g. "mm_nav_independent_stop". Each option overrides only its own dimension;
// missing facing / arrival options use nav_intent.independent / nav_intent.arrival of the deployment yaml.
// Core owns acceptance, queue capacity, arrival, heading alignment, settling and goal timeouts.

#include <cstdint>
#include <string>
#include <vector>

#include "common/data_type.hpp"
#include "controllers/t_motion_matching_joy/config.hpp"
#include "mmr/mmr.h"

namespace tars::wbc::t_motion_matching_joy
{
const char *nav_cancel_reason(const TrajectoryInput &plan, const NavStopThresholdConfig &threshold); // null means submit
NavArrival nav_plan_arrival(const TrajectoryInput &plan, NavArrival fallback); // the last point's arrival
bool nav_plan_independent(const TrajectoryInput &plan, bool fallback);
// Called only for a nonempty plan without estop.
void nav_intents_from_plan(const TrajectoryInput &plan, std::uint64_t first_id, const NavVOverrideConfig &v_override,
                           NavArrival arrival, bool independent, std::vector<mmr_nav_intent> &out);
std::string nav_plan_json(const TrajectoryInput &plan, std::uint64_t first_id, const NavVOverrideConfig &v_override,
                          NavArrival arrival, bool independent);
const char *nav_state_name(std::uint32_t state);
const char *nav_reason_name(std::uint32_t reason);
std::string nav_result_json(const mmr_nav_result &result);
} // namespace tars::wbc::t_motion_matching_joy
