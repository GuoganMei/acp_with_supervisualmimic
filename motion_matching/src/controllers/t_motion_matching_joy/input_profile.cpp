#include "controllers/t_motion_matching_joy/input_profile.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <stdexcept>

#include <yaml-cpp/yaml.h>


namespace tars::wbc::t_motion_matching_joy
{
namespace fs = std::filesystem;

const char *const kReaderCapabilities[2] = {"input_device.axis.scale@1", "input_device.axis.trigger@1"};

namespace
{
constexpr const char *kTriggerCapability = "input_device.axis.trigger@1";

double as_finite(const YAML::Node &n, const std::string &where)
{
    if (!n || !n.IsScalar())
        throw std::runtime_error("input device profile: " + where + " required (number)");
    double v = 0.0;
    try
    {
        v = n.as<double>();
    }
    catch (const std::exception &)
    {
        throw std::runtime_error("input device profile: " + where + " must be a number");
    }
    if (!std::isfinite(v))
        throw std::runtime_error("input device profile: " + where + " not finite");
    return v;
}

bool as_bool(const YAML::Node &n, const std::string &where)
{
    if (!n || !n.IsScalar() || (n.Scalar() != "true" && n.Scalar() != "false"))
        throw std::runtime_error("input device profile: " + where + " must be true or false");
    return n.Scalar() == "true";
}

const char *const kButtonNames[kCanonicalButtons] = {"a",    "b",     "x",     "y",  "lb", "rb", "back", "start",
                                                     "guide", "ls",   "rs",    "up", "down", "left", "right"};


int as_index(const YAML::Node &n, const std::string &where, std::uint32_t limit)
{
    if (!n || !n.IsScalar())
        throw std::runtime_error(where + ": index must be an integer");
    long long v = 0;
    try
    {
        v = n.as<long long>();
    }
    catch (const std::exception &)
    {
        throw std::runtime_error(where + ": index must be an integer");
    }
    if (v < 0 || v >= static_cast<long long>(limit))
        throw std::runtime_error(where + ": index " + std::to_string(v) + " outside [0, " + std::to_string(limit) +
                                 ") (the step log records " + std::to_string(limit) + " entries)");
    return static_cast<int>(v);
}
} // namespace

const char *canonical_button_name(int bit) { return bit >= 0 && bit < kCanonicalButtons ? kButtonNames[bit] : ""; }

int canonical_button_bit(const std::string &name)
{
    for (int i = 0; i < kCanonicalButtons; ++i)
        if (name == kButtonNames[i])
            return i;
    return -1;
}

InputProfile load_input_profile(const std::string &path)
{
    InputProfile p;
    for (int &b : p.button_index)
        b = -1;
    p.path = path;
    if (!fs::exists(path))
        throw std::runtime_error("input device profile not found: " + path);
    YAML::Node root;
    try
    {
        root = YAML::LoadFile(path); // JSON is read through yaml-cpp (flow syntax)
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error("input device profile " + path + ": " + e.what());
    }
    if (!root.IsMap() || !root["profile"] || !root["profile"].IsScalar())
        throw std::runtime_error("input device profile " + path + ": missing profile id");
    p.profile = root["profile"].as<std::string>();
    // @2 (contract C-62 rev 2): START moves from reserved_for_wbc to shared_with_mm (WBC uses it outside kRun only; the MM
    // chain runs only in kRun, where START is the mm-input resume key of defaults_table@3 packages). Same mapping keys.
    // @3 (C-62 rev 3): requires (reader capabilities) and the trigger axis form; the T3 joystick node's signs.
    p.version = p.profile == "input-device/xbox-wbc@1"   ? 1
                : p.profile == "input-device/xbox-wbc@2" ? 2
                : p.profile == "input-device/xbox-wbc@3" ? 3
                                                         : 0;
    if (p.version == 0)
        throw std::runtime_error("input device profile " + path + ": unsupported profile " + p.profile +
                                 " (this controller reads input-device/xbox-wbc@1, @2 and @3)");
    const bool v2 = p.version >= 2;
    const bool v3 = p.version >= 3;
    for (const auto &kv : root)
    {
        const std::string k = kv.first.as<std::string>();
        if (k != "profile" && k != "rule" && k != "source" && k != "axes" && k != "buttons" && k != "reserved_for_wbc" &&
            k != "status" && !(v2 && (k == "shared_with_mm" || k == "web_device_equivalent")) && !(v3 && k == "requires"))
            throw std::runtime_error("input device profile: unknown key " + k);
    }
    if (v3)
    {
        // C-62 rev 3: every capability the profile requires must be one this reader implements; otherwise refuse (never
        // map a profile whose features are only partly understood).
        const YAML::Node req = root["requires"];
        if (req && !req.IsSequence())
            throw std::runtime_error("input device profile: requires must be a list of capability names");
        if (req)
            for (const auto &r : req)
            {
                if (!r.IsScalar())
                    throw std::runtime_error("input device profile: requires entries must be strings");
                const std::string cap = r.as<std::string>();
                if (std::find(std::begin(kReaderCapabilities), std::end(kReaderCapabilities), cap) ==
                    std::end(kReaderCapabilities))
                    throw std::runtime_error("input device profile " + path + ": requires " + cap +
                                             ", which this reader does not implement");
                p.requires_caps.push_back(cap);
            }
    }
    if (v2)
    {
        // shared_with_mm: canonical button -> documentation of the WBC states that use it. Never reserved here: the button
        // reaches mm-input only while this controller runs (kRun). web_device_equivalent is for the browser (not read).
        const YAML::Node shared = root["shared_with_mm"];
        if (shared && !shared.IsMap())
            throw std::runtime_error("input device profile: shared_with_mm must be a map of button name -> text");
        if (shared)
            for (const auto &kv : shared)
            {
                const std::string name = kv.first.as<std::string>();
                if (canonical_button_bit(name) < 0)
                    throw std::runtime_error("input device profile: shared_with_mm." + name + " is not a canonical button");
                p.shared_with_mm.push_back(name);
            }
    }
    const YAML::Node axes = root["axes"];
    if (!axes || !axes.IsMap())
        throw std::runtime_error("input device profile: axes missing");
    for (const auto &kv : axes)
    {
        const std::string name = kv.first.as<std::string>();
        InputProfile::Axis *a = name == "lx"   ? &p.lx
                                : name == "ly" ? &p.ly
                                : name == "rx" ? &p.rx
                                : name == "ry" ? &p.ry
                                : name == "l2" ? &p.l2
                                : name == "r2" ? &p.r2
                                               : nullptr;
        if (!a)
            throw std::runtime_error("input device profile: unknown axis " + name);
        const YAML::Node v = kv.second;
        if (!v.IsMap())
            throw std::runtime_error("input device profile: axes." + name + " must be an object");
        for (const auto &f : v)
        {
            const std::string fk = f.first.as<std::string>();
            if (fk != "index" && fk != "scale" && fk != "note" && !(fk == "range" && !v3) && !(fk == "trigger" && v3))
                throw std::runtime_error("input device profile: axes." + name + "." + fk + " not allowed (index, " +
                                         (v3 ? "scale or trigger" : "scale") + " only)");
            if ((fk == "note" || fk == "range") && !f.second.IsScalar())
                throw std::runtime_error("input device profile: axes." + name + "." + fk + " must be a string");
        }
        a->index = as_index(v["index"], "axes." + name, kLogAxes);
        const YAML::Node trig = v["trigger"];
        if (trig && v["scale"])
            throw std::runtime_error("input device profile: axes." + name + ": scale and trigger are exclusive");
        if (trig)
        {
            if (name != "l2" && name != "r2")
                throw std::runtime_error("input device profile: axes." + name + ".trigger: only l2 and r2 are triggers");
            if (std::find(p.requires_caps.begin(), p.requires_caps.end(), kTriggerCapability) == p.requires_caps.end())
                throw std::runtime_error("input device profile: axes." + name + ".trigger needs requires " +
                                         kTriggerCapability);
            if (!trig.IsMap())
                throw std::runtime_error("input device profile: axes." + name + ".trigger must be an object");
            for (const auto &f : trig)
            {
                const std::string fk = f.first.as<std::string>();
                if (fk != "released" && fk != "pressed" && fk != "zero_until_moved")
                    throw std::runtime_error("input device profile: axes." + name + ".trigger." + fk +
                                             " not allowed (released, pressed, zero_until_moved)");
            }
            a->trigger = true;
            a->released = as_finite(trig["released"], "axes." + name + ".trigger.released");
            a->pressed = as_finite(trig["pressed"], "axes." + name + ".trigger.pressed");
            if (a->released == a->pressed)
                throw std::runtime_error("input device profile: axes." + name + ".trigger: released equals pressed");
            a->zero_until_moved = as_bool(trig["zero_until_moved"], "axes." + name + ".trigger.zero_until_moved");
        }
        else
            a->scale = as_finite(v["scale"], "axes." + name + ".scale");
    }
    const YAML::Node buttons = root["buttons"];
    if (!buttons || !buttons.IsMap())
        throw std::runtime_error("input device profile: buttons missing");
    for (const auto &kv : buttons)
    {
        const std::string name = kv.first.as<std::string>();
        const int bit = canonical_button_bit(name);
        if (bit < 0)
            throw std::runtime_error("input device profile: unknown button " + name);
        p.button_index[bit] = as_index(kv.second, "buttons." + name, kLogButtons);
    }
    const YAML::Node reserved = root["reserved_for_wbc"];
    if (reserved)
    {
        if (!reserved.IsSequence())
            throw std::runtime_error("input device profile: reserved_for_wbc must be a list of strings");
        for (const auto &r : reserved)
        {
            if (!r.IsScalar())
                throw std::runtime_error("input device profile: reserved_for_wbc entries must be strings");
            p.reserved_for_wbc.push_back(r.as<std::string>());
        }
    }
    for (const auto &b : p.shared_with_mm)
        if (std::find(p.reserved_for_wbc.begin(), p.reserved_for_wbc.end(), b) != p.reserved_for_wbc.end())
            throw std::runtime_error("input device profile: " + b + " is both reserved_for_wbc and shared_with_mm");
    return p;
}

JoyCapture capture_joy(const JoyState *joy)
{
    JoyCapture c;
    if (!joy)
        return c;
    c.present = true;
    c.stamp_ns = joy->timestamp_ns;
    const std::size_t na = std::min<std::size_t>(joy->axes.size(), kLogAxes);
    for (std::size_t i = 0; i < na; ++i)
        c.axes[i] = joy->axes[i];
    const std::size_t nb = std::min<std::size_t>(joy->buttons.size(), kLogButtons);
    for (std::size_t i = 0; i < nb; ++i)
        c.buttons[i] = joy->buttons[i];
    return c;
}

mmr_pad_state map_pad(const InputProfile &p, const JoyCapture &joy, std::int64_t state_stamp_ns, std::int64_t *age_ns,
                      TriggerLatch &latch)
{
    mmr_pad_state s{};
    s.struct_size = sizeof s;
    const std::int64_t age = joy.present ? state_stamp_ns - joy.stamp_ns : 0;
    if (age_ns)
        *age_ns = age;
    if (!joy.present)
    {
        s.connected = 0; // no JoyState: the device is not available (mm-input applies its loss policy, C-28a)
        latch = TriggerLatch{}; // a node that comes back reads 0 again until its triggers move (C-62 rev 3)
        return s;
    }
    s.connected = 1;
    const auto axis = [&](const InputProfile::Axis &a, bool *moved) {
        if (a.index < 0)
            return 0.0;
        const double raw = static_cast<double>(joy.axes[a.index]);
        // "+ 0.0": a canonical value is never -0 (a centred stick with scale -1, a released trigger), so the pad state
        // of a negated axis is bit-identical to the same input reported in the canonical convention (C-62 rev 3).
        if (!a.trigger)
            return raw * a.scale + 0.0;
        if (raw != 0.0)
            *moved = true;
        if (a.zero_until_moved && !*moved)
            return 0.0;
        return std::clamp((raw - a.released) / (a.pressed - a.released), 0.0, 1.0) + 0.0;
    };
    bool stick = true; // sticks are never trigger axes (load_input_profile); no latch
    s.lx = axis(p.lx, &stick);
    s.ly = axis(p.ly, &stick);
    s.rx = axis(p.rx, &stick);
    s.ry = axis(p.ry, &stick);
    s.l2 = axis(p.l2, &latch.l2_moved);
    s.r2 = axis(p.r2, &latch.r2_moved);
    std::uint64_t bits = 0;
    for (int i = 0; i < kCanonicalButtons; ++i)
        if (p.button_index[i] >= 0 && joy.buttons[p.button_index[i]] != 0)
            bits |= std::uint64_t{1} << i;
    s.buttons = bits;
    s.age_s = static_cast<double>(age) * 1e-9;
    return s;
}

std::string profile_header_fields(const InputProfile &p, const TriggerLatch &latch)
{
    if (p.version < 3)
        return std::string();
    std::string caps;
    for (std::size_t i = 0; i < std::size(kReaderCapabilities); ++i)
        caps += std::string(i ? "," : "") + "\"" + kReaderCapabilities[i] + "\"";
    return ",\"input_device_reader_capabilities\":[" + caps + "],\"input_trigger_moved\":{\"l2\":" +
           (latch.l2_moved ? "true" : "false") + ",\"r2\":" + (latch.r2_moved ? "true" : "false") + "}";
}

} // namespace tars::wbc::t_motion_matching_joy
