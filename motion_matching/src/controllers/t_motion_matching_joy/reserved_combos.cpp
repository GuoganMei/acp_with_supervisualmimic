#include "controllers/t_motion_matching_joy/reserved_combos.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace tars::wbc::t_motion_matching_joy
{
namespace
{
std::string trim(const std::string &s) // as joy_handler.cpp trim
{
    const auto b = s.find_first_not_of(" \t");
    if (b == std::string::npos)
        return "";
    const auto e = s.find_last_not_of(" \t");
    return s.substr(b, e - b + 1);
}

void add(std::vector<ReservedCombo> &out, std::uint64_t bits, const std::string &origin)
{
    for (auto &c : out)
        if (c.bits == bits)
        {
            c.origin.push_back(origin);
            return;
        }
    ReservedCombo c;
    c.bits = bits;
    c.canonical = canonical_combo_name(bits);
    c.origin.push_back(origin);
    out.push_back(std::move(c));
}

std::string known_names(const std::map<std::string, int> &m)
{
    std::string s;
    for (const auto &kv : m)
        s += (s.empty() ? "" : "/") + kv.first;
    return s;
}
} // namespace

std::string canonical_combo_name(std::uint64_t bits)
{
    std::string s;
    for (int i = 0; i < kCanonicalButtons; ++i)
        if (bits & (std::uint64_t{1} << i))
            s += (s.empty() ? "" : "+") + std::string(canonical_button_name(i));
    return s;
}

std::vector<ReservedCombo> resolve_reserved_combos(const WbcJoyConfig &wbc, const InputProfile &profile)
{
    if (!wbc.provided)
        throw std::runtime_error("the WBC joystick configuration (joy_sources, button map) was not passed to the "
                                 "controller; its combos cannot be reserved (contract C-62)");
    if (wbc.button_map.empty())
        throw std::runtime_error("the WBC joystick button map is empty (unsupported joystick.joy_type?); joy_sources "
                                 "combos cannot be resolved");
    std::vector<ReservedCombo> out;
    // ---- input-device profile reserved_for_wbc -----------------------------------------------------------------
    const auto add_canonical_combo = [&](const std::string &entry, const char *origin)
    {
        std::uint64_t bits = 0;
        std::stringstream ss(entry);
        std::string tok;
        bool any = false;
        while (std::getline(ss, tok, '+'))
        {
            std::string name = trim(tok);
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
            const int bit = canonical_button_bit(name);
            if (bit < 0)
                throw std::runtime_error(std::string(origin) + " entry \"" + entry + "\": \"" + name +
                                         "\" is not a canonical button name (a b x y lb rb back start guide ls rs up down "
                                         "left right)");
            bits |= std::uint64_t{1} << bit;
            any = true;
        }
        if (!any)
            throw std::runtime_error(std::string(origin) + " has an empty entry");
        add(out, bits, origin);
    };
    for (const std::string &entry : profile.reserved_for_wbc)
        if (entry != kJoySourcesReference)
            add_canonical_combo(entry, "input_device_profile");
    for (const auto &combo : wbc.action_combos)
        add_canonical_combo(combo, "wbc_action");
    // ---- WBC joy_sources (every entry, single buttons included) ----------------------------------------------------
    for (const auto &kv : wbc.joy_sources)
    {
        std::uint64_t bits = 0;
        std::stringstream ss(kv.second);
        std::string tok;
        while (std::getline(ss, tok, '+'))
        {
            const std::string key = trim(tok);
            if (key.empty())
                continue; // joy_handler.cpp parse_combo skips empty parts
            const auto it = wbc.button_map.find(key);
            if (it == wbc.button_map.end())
                throw std::runtime_error("joy_sources." + kv.first + " = \"" + kv.second + "\": button \"" + key +
                                         "\" is not in the joystick button map (" + known_names(wbc.button_map) + ")");
            int bit = -1;
            for (int i = 0; i < kCanonicalButtons; ++i)
                if (profile.button_index[i] == it->second)
                    bit = i;
            if (bit < 0)
                throw std::runtime_error("joy_sources." + kv.first + " = \"" + kv.second + "\": button \"" + key +
                                         "\" (JoyState index " + std::to_string(it->second) + ") is not mapped by the "
                                         "input device profile " + profile.profile);
            bits |= std::uint64_t{1} << bit;
        }
        if (!bits)
            throw std::runtime_error("joy_sources." + kv.first + " = \"" + kv.second + "\" names no button");
        add(out, bits, "joy_sources." + kv.first);
    }
    return out;
}

} // namespace tars::wbc::t_motion_matching_joy
