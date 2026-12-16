# t_motion_matching_joy：共享 mm-core（lib/mm_core，C ABI mmr.h）上的 motion matching 参考轨迹生成器。
# 实验目录只保存部署 YAML；runtime_package 从 lib/mm_core/runtime_packages/ 选择运行包。
# 不读取或检查其他控制器的实验文件。
# 手柄（pad/pico）与导航目标互斥选择，每 tick 输出 F + 1 点轨迹窗口，F 由运行包决定。
# scheduler 向下游转交轨迹；支持 teleop 上肢覆盖和逐步日志，本控制器不直接下发命令。
load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "t_motion_matching_joy",
    srcs = [
        "config.cpp",
        "input_profile.cpp",
        "input_source.cpp",
        "log_writer.cpp",
        "nav_intent.cpp",
        "package_store.cpp",
        "reserved_combos.cpp",
        "t_motion_matching_joy.cpp",
    ],
    copts = ["-std=c++17"],
    # The log writer thread.
    linkopts = ["-lpthread"],
    deps = [
        "//modules/ts_wbc:ts_wbc_headers",
        "//modules/ts_wbc/lib/mm_core",
        "@com_github_jbeder_yaml_cpp//:yaml-cpp",
    ],
)
