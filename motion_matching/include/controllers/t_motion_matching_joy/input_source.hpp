#pragma once
// Input source of t_motion_matching_joy (deployment yaml input_joy_source): which device's state is mapped to the canonical
// pad state. Device selection only — dead zones, speeds, button semantics and loss handling stay mm-input's (C-01):
// every source becomes a JoyState in the xbox layout of the input-device profile and goes through map_pad unchanged.
//
//   pad  : input.joy as received (/hmi/joycmd, the profile's native layout).
//   pico : input.pico_joy (/hmi/pico_cmd). PicoCmd.joystick_axes [lx, ly, rx, ry] are placed at the profile's stick
//          indices (0, 1, 3, 4); named controller_state buttons (A/B/X/Y, Menu, stick clicks) at the profile's button
//          indices. The triggers are not forwarded: LeftTrigger + RightTrigger are t_heft's hold keys, so pico leaves LT at
//          released (linear_speed_min of the package).
// Navigation goals are separate from device selection: A toggles joy/nav in the controller.
//
// Axis signs: the pico source is copied into the joy node's layout, whose signs the profile corrects (xbox-wbc@3:
// stick left = +1, so lx / rx scale -1). A device with a different sign convention needs its own profile, not a sign here.

#include <optional>

#include "common/data_type.hpp"
#include "controllers/t_motion_matching_joy/config.hpp"
#include "controllers/t_motion_matching_joy/input_profile.hpp"

namespace tars::wbc::t_motion_matching_joy
{

// The JoyState the profile maps for this tick; nullopt when the selected device has no state (map_pad: not connected,
// mm-input applies its loss policy).
std::optional<JoyState> source_joy_state(InputJoySource source, const InputProfile &profile, const ControllerInput &input);

} // namespace tars::wbc::t_motion_matching_joy
