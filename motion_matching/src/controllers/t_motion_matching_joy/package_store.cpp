#include "controllers/t_motion_matching_joy/package_store.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include <yaml-cpp/yaml.h>

namespace tars::wbc::t_motion_matching_joy
{
namespace
{

// manifest/dependencies.json clips[].transform (the web recording header clip_transforms, frontend/src/play/recording.ts).
std::string clip_transforms_of(const std::string &dir)
{
    YAML::Node deps;
    try
    {
        deps = YAML::LoadFile(dir + "/manifest/dependencies.json");
    }
    catch (const std::exception &)
    {
        return "null";
    }
    const auto str = [](const YAML::Node &n) { return n && n.IsScalar() ? json_string(n.as<std::string>()) : std::string("null"); };
    std::string out = "{";
    bool first = true;
    if (deps["clips"] && deps["clips"].IsSequence())
        for (const auto &c : deps["clips"])
        {
            const YAML::Node t = c["transform"];
            if (!t || !t.IsMap() || !c["clip"])
                continue;
            const YAML::Node src = t["source"];
            out += (first ? "" : ",") + json_string(c["clip"].as<std::string>()) + ":{\"kind\":" + str(t["kind"]) +
                   ",\"version\":" + str(t["version"]) + ",\"source_clip\":" + str(src ? src["clip_id"] : YAML::Node()) +
                   ",\"source_motion\":" + str(src ? src["motion_revision_id"] : YAML::Node()) +
                   ",\"derived_motion\":" + str(c["motion_revision_id"]) + "}";
            first = false;
        }
    return out + "}";
}

const char *status_name(mmr_status s)
{
    switch (s)
    {
    case MMR_OK: return "MMR_OK";
    case MMR_E_INVALID_ARGUMENT: return "MMR_E_INVALID_ARGUMENT";
    case MMR_E_BUFFER_TOO_SMALL: return "MMR_E_BUFFER_TOO_SMALL";
    case MMR_E_STRUCT_SIZE: return "MMR_E_STRUCT_SIZE";
    case MMR_E_NOT_IMPLEMENTED: return "MMR_E_NOT_IMPLEMENTED";
    case MMR_E_IO: return "MMR_E_IO";
    case MMR_E_CHECKSUM: return "MMR_E_CHECKSUM";
    case MMR_E_FORMAT: return "MMR_E_FORMAT";
    case MMR_E_VERSION: return "MMR_E_VERSION";
    case MMR_E_CAPABILITY: return "MMR_E_CAPABILITY";
    case MMR_E_MISSING_FIELD: return "MMR_E_MISSING_FIELD";
    case MMR_E_UNKNOWN_FIELD: return "MMR_E_UNKNOWN_FIELD";
    case MMR_E_PLAN_MISMATCH: return "MMR_E_PLAN_MISMATCH";
    case MMR_E_INDEX_MISMATCH: return "MMR_E_INDEX_MISMATCH";
    case MMR_E_ROBOT_MISMATCH: return "MMR_E_ROBOT_MISMATCH";
    case MMR_E_TRACKER_MISMATCH: return "MMR_E_TRACKER_MISMATCH";
    case MMR_E_NON_FINITE: return "MMR_E_NON_FINITE";
    case MMR_E_STATE: return "MMR_E_STATE";
    case MMR_E_PREVIEW_IMPURE: return "MMR_E_PREVIEW_IMPURE";
    }
    return "MMR_E_?";
}
} // namespace

std::string json_string(const std::string &s)
{
    std::string o = "\"";
    for (char c : s)
    {
        if (c == '"' || c == '\\')
            o += std::string("\\") + c;
        else if (c == '\n')
            o += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20)
        {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            o += b;
        }
        else
            o += c;
    }
    return o + "\"";
}

bool load_package(const std::string &package_name, const std::vector<std::string> &reserved_combos, LoadedPackage &out,
                  std::string &why)
{
    out.dir = (std::filesystem::path(kRuntimePackageRoot) / package_name).string();
    std::vector<const char *> combos;
    for (const auto &c : reserved_combos)
        combos.push_back(c.c_str());
    mmr_open_options o{};
    o.struct_size = sizeof o;
    o.tracker_experiment_dir = nullptr;
    o.reserved_combos = combos.empty() ? nullptr : combos.data();
    o.reserved_combo_count = static_cast<std::uint32_t>(combos.size());
    mmr_error e{};
    e.struct_size = sizeof e;
    const auto t0 = std::chrono::steady_clock::now();
    const mmr_status st = mmr_package_open(out.dir.c_str(), &o, &out.pkg, &e);
    out.open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (st != MMR_OK)
    {
        out.pkg = nullptr;
        why = std::string("mmr_package_open status ") + std::to_string(st) + " (" + status_name(st) + ") at " + e.path + ": " + e.message;
        return false;
    }
    out.info = mmr_package_info{};
    out.info.struct_size = sizeof out.info;
    if (mmr_package_info_get(out.pkg, &out.info) != MMR_OK)
    {
        why = "mmr_package_info_get failed";
        return false;
    }
    out.joint_names.assign(out.info.joint_names, out.info.joint_names + out.info.joint_count);
    out.startup_joints.assign(out.info.startup_joints, out.info.startup_joints + out.info.joint_count);
    out.clip_transforms_json = clip_transforms_of(out.dir);
    return true;
}

} // namespace tars::wbc::t_motion_matching_joy
