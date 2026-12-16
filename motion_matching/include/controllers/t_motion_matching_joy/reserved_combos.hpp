#pragma once
// Reserved button combos of the WBC configuration, handed to mm-core through mmr_open_options v2 reserved_combos
// (motion-library-workbench contract C-62, C-28f): while a reserved combo is held, mm-input produces no MM intent from
// its buttons. The adapter only translates names; what "reserved" means is mm-input's (C-01).
//
// Sources, both read at init from the running configuration (never hard-coded here):
//   - the WBC joy_sources table (config/default_t.yaml joy_sources, as parsed by default_config.cpp into
//     scheduler.joy_bindings) with the joystick button map of the configured joy_type (JoyHandler::button_map_for,
//     scheduler.joy_button_map): every combo, single-button entries included (e.g. xxxx: "B");
//   - the input-device profile's reserved_for_wbc (deployed xbox-wbc@3: "back", "guide", "lb+rb+x" and the reference
//     to the joy_sources table, kJoySourcesReference; START remains available to MM).
// Translation of a joy_sources combo ("RB + Y"): split on '+', trim blanks, skip empty parts (joy_handler.cpp
// parse_combo); each part must be a key of the button map (JoyState button index), and that index must be mapped by
// the input-device profile (canonical button). Unknown names, unmapped indices, empty combos and unknown
// reserved_for_wbc entries throw std::runtime_error: init fails instead of silently leaving a combo unreserved.
// Output: canonical combo names in mmr.h bit order ("y+rb", "b", "lb+rb+x"), one per distinct button set.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "controllers/t_motion_matching_joy/input_profile.hpp"

namespace tars::wbc::t_motion_matching_joy
{

// The input-device profile's reserved_for_wbc entry that stands for the WBC joy_sources table.
constexpr const char *kJoySourcesReference = "every combo listed in config/default_t.yaml joy_sources";

// The WBC joystick configuration the controller is constructed with (ts_wbc_component.cpp registration).
struct WbcJoyConfig
{
    std::map<std::string, std::string> joy_sources; // joy_source name -> combo text ("RB + Y")
    std::map<std::string, int> button_map;          // button name -> JoyState button index ("A" -> 0)
    bool provided = false;                          // false: constructed without the WBC configuration
    std::vector<std::string> action_combos;          // WBC actions reserved by button name across pad layouts
};

struct ReservedCombo
{
    std::string canonical;           // "y+rb"
    std::uint64_t bits = 0;          // canonical button bits (mmr_pad_state.buttons order)
    std::vector<std::string> origin; // "joy_sources.getupzhengmian", "input_device_profile"
};

// Canonical name of a set of canonical button bits ("x+y").
std::string canonical_combo_name(std::uint64_t bits);

std::vector<ReservedCombo> resolve_reserved_combos(const WbcJoyConfig &wbc, const InputProfile &profile);

} // namespace tars::wbc::t_motion_matching_joy
