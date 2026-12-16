# mm-core SDK 0.1.0+46cd0ab1e383 (motion-library-workbench scripts/mm-core-sdk.sh): public C ABI header, prebuilt static libraries
# and prebuilt tools for x86-64 and aarch64 Linux. No mm-core source is part of this package.
# Do not edit: MANIFEST.sha256 covers this file and :manifest_check fails on any change (contract C-02).
load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")

package(default_visibility = ["//visibility:public"])

# CPU selection: the same rule as the onnxruntime prebuilts of the ts_wbc root BUILD (constraint @platforms//cpu, aarch64
# otherwise): x86-64 for the workstation / simulation build, aarch64 for the robot (Orin) build.
config_setting(
    name = "cpu_x86_64",
    constraint_values = ["@platforms//cpu:x86_64"],
)

# libmmr_core.a: position-independent code (links into lib_ts_wbc_component.so), built with gcc 9 on Ubuntu 20.04
# (libstdc++ C++17, _GLIBCXX_USE_CXX11_ABI=1) and the mm-core determinism flags (contract C-37); only the mmr_* C ABI is
# global. Links with gcc >= 9 against glibc >= 2.31 and libstdc++ >= 6.0.28 (BUILD-MANIFEST.json "integration_baseline").
cc_import(
    name = "mmr_core_prebuilt",
    static_library = select({
        ":cpu_x86_64": "lib/x86_64-linux-gnu/libmmr_core.a",
        "//conditions:default": "lib/aarch64-linux-gnu/libmmr_core.a",
    }),
    visibility = ["//visibility:private"],
)

# The C ABI (include/mmr/mmr.h, ABI 1, mmr-semantics/1). #include "mmr/mmr.h".
cc_library(
    name = "mm_core",
    hdrs = ["include/mmr/mmr.h"],
    linkopts = [
        "-lpthread",
        "-lm",
    ],
    strip_include_prefix = "include",
    deps = [":mmr_core_prebuilt"],
)

# On-device package manager (install / activate / rollback / list / verify / selftest / tracker-check / verification / core),
# static executable: bazel build //<this package>:mm_pkg -> bazel-bin/<this package>/mm_pkg
sh_binary(
    name = "mm_pkg",
    srcs = select({
        ":cpu_x86_64": ["bin/x86_64-linux-gnu/mm_pkg"],
        "//conditions:default": ["bin/aarch64-linux-gnu/mm_pkg"],
    }),
)

# Stage-2 package compiler (mmrs- -> mmrp-), static executable.
sh_binary(
    name = "mmr_compile_pkg",
    srcs = select({
        ":cpu_x86_64": ["bin/x86_64-linux-gnu/mmr_compile_pkg"],
        "//conditions:default": ["bin/aarch64-linux-gnu/mmr_compile_pkg"],
    }),
)

# Every SDK file matches MANIFEST.sha256. WBC runtime packages have their own CHECKSUMS.sha256.
sh_test(
    name = "manifest_check",
    size = "small",
    srcs = ["release/check_manifest.sh"],
    args = [
        "$(rootpath MANIFEST.sha256)",
        "--ignore",
        "manifest_check",
    ],
    data = glob(["**"], exclude = ["runtime_packages/**"]),
)
