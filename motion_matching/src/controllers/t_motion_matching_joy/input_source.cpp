#include "controllers/t_motion_matching_joy/input_source.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace tars::wbc::t_motion_matching_joy
{
namespace
{
// Pico controller_state name -> canonical button (teleop normalize_button_name: lower case, alphanumerics only).
// Triggers and grips are deliberately absent: LeftTrigger / RightTrigger are t_heft's hold keys and LeftGrip / RightGrip
// teleop's joint reset; forwarding them would also make mm-input read pad buttons the operator presses for teleop.
const char *pico_canonical(const std::string &normalized)
{
    if (normalized == "a")
        return "a";
    if (normalized == "b")
        return "b";
    if (normalized == "x")
        return "x";
    if (normalized == "y")
        return "y";
    if (normalized == "menu" || normalized == "start")
        return "start";
    if (normalized == "leftthumbstick" || normalized == "leftstick" || normalized == "ls")
        return "ls";
    if (normalized == "rightthumbstick" || normalized == "rightstick" || normalized == "rs")
        return "rs";
    return nullptr;
}

std::string normalize(const std::string &name)
{
    std::string out;
    for (unsigned char c : name)
        if (std::isalnum(c))
            out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

// The profile's JoyState index of a stick axis (-1 not mapped).
int axis_index(const InputProfile::Axis &a) { return a.trigger ? -1 : a.index; }

void put(std::vector<float> &axes, int index, float value)
{
    if (index < 0)
        return;
    if (static_cast<std::size_t>(index) >= axes.size())
        axes.resize(static_cast<std::size_t>(index) + 1, 0.0f);
    axes[index] = value;
}
} // namespace

std::optional<JoyState> source_joy_state(InputJoySource source, const InputProfile &profile, const ControllerInput &input)
{
    switch (source)
    {
    case InputJoySource::kPad:
        if (!input.joy)
            return std::nullopt;
        return *input.joy;
    case InputJoySource::kPico:
    {
        if (!input.pico_joy)
            return std::nullopt;
        const PicoJoyState &p = *input.pico_joy;
        JoyState j;
        j.timestamp_ns = p.timestamp_ns;
        // Released triggers in the joy node's convention (released = +1); kept "moved" so the zero_until_moved latch does
        // not treat the pico source as an untouched node.
        j.axes.assign(6, 0.0f);
        put(j.axes, profile.l2.index, profile.l2.trigger ? static_cast<float>(profile.l2.released) : 0.0f);
        put(j.axes, profile.r2.index, profile.r2.trigger ? static_cast<float>(profile.r2.released) : 0.0f);
        // PicoCmd.joystick_axes = [left_x, left_y, right_x, right_y], same sign convention as the joy node.
        const float *src[4] = {nullptr, nullptr, nullptr, nullptr};
        for (std::size_t i = 0; i < 4 && i < p.axes.size(); ++i)
            src[i] = &p.axes[i];
        put(j.axes, axis_index(profile.lx), src[0] ? *src[0] : 0.0f);
        put(j.axes, axis_index(profile.ly), src[1] ? *src[1] : 0.0f);
        put(j.axes, axis_index(profile.rx), src[2] ? *src[2] : 0.0f);
        put(j.axes, axis_index(profile.ry), src[3] ? *src[3] : 0.0f);
        int max_index = -1;
        for (int i = 0; i < kCanonicalButtons; ++i)
            max_index = std::max(max_index, profile.button_index[i]);
        j.buttons.assign(static_cast<std::size_t>(max_index + 1), 0);
        for (const std::string &name : p.buttons)
        {
            const char *canonical = pico_canonical(normalize(name));
            if (!canonical)
                continue;
            const int bit = canonical_button_bit(canonical);
            const int index = bit >= 0 ? profile.button_index[bit] : -1;
            if (index >= 0)
                j.buttons[index] = 1;
        }
        return j;
    }
    }
    return std::nullopt;
}

} // namespace tars::wbc::t_motion_matching_joy
