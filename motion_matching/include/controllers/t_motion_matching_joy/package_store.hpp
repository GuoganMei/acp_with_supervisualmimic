#pragma once
// RuntimePackage of t_motion_matching_joy: the named package selected by its experiment's deployment YAML.
//
// Runtime packages: lib/mm_core/runtime_packages/<package name>/ contains package.json, compiled/, config/, manifest/,
// ts/ and CHECKSUMS.sha256. Experiment layout:
//   <MM exp>/       only t_motion_matching_joy.yaml, whose runtime_package selects the run package by name.
//   <tracker exp>/  HEFT tracker: policy.onnx, policy.onnx.data, metadata.json, policy.json, t_heft.yaml
// The chain names both in its exp list, in controllers order (default_t.yaml):
//   controllers: ["t_motion_matching_joy", "t_heft"]
//   exp: ["<MM exp>", "<tracker exp>"]
// Each controller instance opens its own package handle and runtime; experiments select packages independently.
//
// load_package opens the named runtime package with mm-core's default options
// plus the WBC reserved button combos. It reads the package identity and dimensions without WBC-side directory-name,
// package-count, joint-count, future-window or tracker validation.

#include <cstdint>
#include <string>
#include <vector>

#include "controllers/t_motion_matching_joy/config.hpp"
#include "mmr/mmr.h"

namespace tars::wbc::t_motion_matching_joy
{

struct LoadedPackage
{
    mmr_package *pkg = nullptr;
    mmr_package_info info{};
    std::string dir;
    double open_ms = 0; // mmr_package_open wall time
    std::vector<std::string> joint_names;
    std::vector<double> startup_joints;
    // {clip id: {kind, version, source_clip, source_motion, derived_motion}} of the transformed (mirrored / reversed) clips,
    // from the package's manifest/dependencies.json, for the log header (mm-runtime-log/2 clip_transforms); "null" when
    // the manifest cannot be read. Provenance only.
    std::string clip_transforms_json = "{}";
};

// Opens modules/ts_wbc/lib/mm_core/runtime_packages/<package_name>/ (relative to the process working directory).
// Returns false (why set) when the core cannot load the package or read its info.
// reserved_combos: canonical names passed as mmr_open_options.reserved_combos.
bool load_package(const std::string &package_name, const std::vector<std::string> &reserved_combos, LoadedPackage &out,
                  std::string &why);

// JSON string literal (quotes included) for log payloads.
std::string json_string(const std::string &s);

} // namespace tars::wbc::t_motion_matching_joy
