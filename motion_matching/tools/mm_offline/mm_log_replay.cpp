// mm_log_replay：把一段真机 mm-runtime-log/2 会话的手柄输入逐 tick 重新喂给真实的 t_motion_matching_joy（pad 模式），
// 控制器按自己的部署 YAML 写出新的逐步日志；run_x86.sh 再把 windows.bin / core_ticks.bin / closed_loop.bin 与真机记录逐字节比较。
// 用途：换 lib/mm_core 之后确认旧运行包在 pad 模式下的输出逐位不变。只在 x86 上离线运行，不连 cyber、不驱动电机。
//
//   mm_log_replay <exp 目录> <真机会话目录>
//     exp 目录：运行包 mmrp-<id>[_<tag>]/ + t_motion_matching_joy.yaml（log.dir 指向输出目录，capture full）。
//     会话目录：header.json + wbc_ticks.bin（真机记录）。
//
// 与 scheduler 相同的调用顺序：init → warm_up（第 0 行的输入）→ 每行 run() → reset()（结束会话、写 footer）。
// 每行输入：state.timestamp_ns = state_stamp_ns，joy = 记录的 JoyState（flags bit 7 = 有手柄；axes / buttons / joy_stamp_ns），
// 关节与 IMU 取记录的实测值（只进日志，不影响核心：feedback.none）。保留组合按 header 的 reserved_combo_origin 还原
// joy_sources 表，button_map 用 JoyHandler::button_map_for("XBox")，与 ts_wbc_component.cpp 的注册相同。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "common/joy_handler.hpp"
#include "controllers/t_motion_matching_joy/t_motion_matching_joy.hpp"

using namespace tars::wbc;

namespace
{
struct Column
{
    std::size_t offset = 0, count = 1, size = 0;
};

std::map<std::string, Column> layout(const YAML::Node &columns)
{
    std::map<std::string, Column> out;
    std::size_t off = 0;
    for (const auto &c : columns)
    {
        const std::string name = c[0].as<std::string>(), type = c[1].as<std::string>();
        Column col;
        col.offset = off;
        const std::size_t lb = type.find('[');
        const std::string base = type.substr(0, lb);
        col.size = base == "u8" ? 1 : (base == "u32" || base == "i32" || base == "f32") ? 4 : 8;
        if (lb != std::string::npos)
            col.count = std::stoul(type.substr(lb + 1));
        out[name] = col;
        off += col.size * col.count;
    }
    return out;
}

template <class T> T at(const std::vector<char> &row, const Column &c, std::size_t i = 0)
{
    T v;
    std::memcpy(&v, row.data() + c.offset + i * c.size, sizeof v);
    return v;
}

std::string upper_combo(const std::string &canonical)
{
    std::string out, part;
    for (std::size_t i = 0; i <= canonical.size(); ++i)
    {
        if (i == canonical.size() || canonical[i] == '+')
        {
            for (char &ch : part)
                ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            out += (out.empty() ? "" : " + ") + part;
            part.clear();
        }
        else
            part.push_back(canonical[i]);
    }
    return out;
}
} // namespace

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cerr << "usage: mm_log_replay <exp dir> <device session dir>\n";
        return 2;
    }
    const std::string exp = argv[1], session = argv[2];
    const YAML::Node header = YAML::LoadFile(session + "/header.json");
    const std::size_t row_size = header["row_sizes"]["wbc_ticks.bin"].as<std::size_t>();
    const auto col = layout(header["columns"]["wbc_ticks.bin"]);
    const auto joint_names = header["joint_names"].as<std::vector<std::string>>();

    t_motion_matching_joy::WbcJoyConfig joy;
    joy.provided = true;
    joy.button_map = JoyHandler::button_map_for("XBox");
    for (const auto &kv : header["reserved_combo_origin"])
        for (const auto &o : kv.second)
        {
            const std::string origin = o.as<std::string>();
            if (origin.rfind("joy_sources.", 0) == 0)
                joy.joy_sources[origin.substr(12)] = upper_combo(kv.first.as<std::string>());
        }

    MotionMatchingJoyController ctrl(joy);
    ControllerInitArgs args;
    args.experiment_path = exp;
    if (!ctrl.init(args))
    {
        std::cerr << "init failed\n";
        return 1;
    }

    std::ifstream f(session + "/wbc_ticks.bin", std::ios::binary);
    std::vector<char> row(row_size);
    std::uint64_t n = 0;
    bool warmed = false;
    while (f.read(row.data(), static_cast<std::streamsize>(row_size)))
    {
        ControllerInput in;
        in.plan.source = "none";
        in.state.timestamp_ns = at<std::int64_t>(row, col.at("state_stamp_ns"));
        in.state.joint_names = joint_names;
        for (std::size_t j = 0; j < joint_names.size(); ++j)
        {
            in.state.q.push_back(at<double>(row, col.at("state_q"), j));
            in.state.dq.push_back(at<double>(row, col.at("state_dq"), j));
        }
        const double qw = at<double>(row, col.at("imu_quat_wxyz"), 0);
        if (!std::isnan(qw))
        {
            ImuState imu;
            imu.quat = {at<double>(row, col.at("imu_quat_wxyz"), 1), at<double>(row, col.at("imu_quat_wxyz"), 2),
                        at<double>(row, col.at("imu_quat_wxyz"), 3), qw};
            for (int i = 0; i < 3; ++i)
                imu.gyro[i] = at<double>(row, col.at("imu_gyro"), i);
            in.state.imu = imu;
        }
        if (at<std::uint32_t>(row, col.at("flags")) & t_motion_matching_joy::kFlagJoyPresent)
        {
            JoyState j;
            j.timestamp_ns = at<std::int64_t>(row, col.at("joy_stamp_ns"));
            for (std::size_t i = 0; i < col.at("joy_axes").count; ++i)
                j.axes.push_back(at<float>(row, col.at("joy_axes"), i));
            for (std::size_t i = 0; i < col.at("joy_buttons").count; ++i)
                j.buttons.push_back(at<std::int32_t>(row, col.at("joy_buttons"), i));
            in.joy = j;
        }
        if (!warmed)
        {
            if (!ctrl.warm_up(in))
            {
                std::cerr << "warm_up failed\n";
                return 1;
            }
            warmed = true;
        }
        ctrl.run(in);
        ++n;
    }
    ctrl.reset();
    std::cout << "ticks " << n << "\n";
    return 0;
}
