// One request per clip: segment count followed by (frames, lx, ly, rx) tuples.
// Response after the joint-name header: 34 doubles per pose, current first. --windows emits 12 poses per frame.
#include "mmr/mmr.h"
#ifdef MM_PERCEPTION
#include "play_feedback.hpp"
#endif
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    bool live = false, windows = false, velocity = false;
    for (int a = 2; a < argc; ++a) {
        if (std::string(argv[a]) == "--live") live = true;
        else if (std::string(argv[a]) == "--windows") windows = true;
        else if (std::string(argv[a]) == "--velocity") velocity = true;
        else return 2;
    }
    mmr_error error{};
    error.struct_size = sizeof error;
    auto check = [&](mmr_status status) {
        if (status != MMR_OK) {
            std::cerr << "mm_core error " << status << " " << error.path << " " << error.message << '\n';
            std::exit(1);
        }
    };
    mmr_package *package = nullptr;
    mmr_open_options options{};
    options.struct_size = sizeof options;
    options.verify = MMR_VERIFY_HASH;
    check(mmr_package_open(argv[1], &options, &package, &error));
    mmr_package_info info{};
    info.struct_size = sizeof info;
    check(mmr_package_info_get(package, &info));
    if (info.joint_count != 27) return 2;
    mmr_runtime *runtime = nullptr;
    check(mmr_runtime_create(package, &runtime, &error));
    const auto n = info.future_points + 1;
    const unsigned points = windows ? 12 : 1; // t, 10 goals, +1 for central differences
    mmr_runtime *preview = nullptr;
    std::vector<unsigned char> snapshot(4096);
    if (n < points) check(mmr_runtime_create(package, &preview, &error));
    std::vector<double> time(n), pos(3*n), quat(4*n), joints(27*n), yaw(n);
    mmr_reference_window window{};
    window.struct_size = sizeof window;
    window.joint_count = 27;
    window.point_capacity = n;
    window.tfs = time.data();
    window.root_pos = pos.data();
    window.root_quat = quat.data();
    window.joints = joints.data();
    window.reference_yaw = yaw.data();
    auto emit = [&](unsigned j) {
        std::cout.write(reinterpret_cast<const char*>(pos.data() + 3*j), 3*sizeof(double));
        std::cout.write(reinterpret_cast<const char*>(quat.data() + 4*j), 4*sizeof(double));
        std::cout.write(reinterpret_cast<const char*>(joints.data() + 27*j), 27*sizeof(double));
    };
    for (unsigned j = 0; j < 27; ++j) std::cout << info.joint_names[j] << ' ';
    std::cout << std::endl;

    int segments;
#ifdef MM_PERCEPTION
    mmr_trace_row last{};
    PlayFeedback feedback{};
#endif
    uint64_t tick = 0;
    if (live) check(mmr_runtime_reset(runtime, &error));
    while (std::cin >> segments) {
        // In live mode successive dense requests continue one timeline. A 0 resets it.
        if (!live || segments == 0) {
            check(mmr_runtime_reset(runtime, &error));
            tick = 0;
#ifdef MM_PERCEPTION
            last = {};
            feedback = {};
#endif
        }
#ifdef MM_PERCEPTION
        // Live terrain packet, before the pad tick. Solid stairs have no overhang.
        if (live && segments == -2) {
            std::cin.get();
            double frame[5];
            std::vector<float> heights(200*200);
            std::vector<uint8_t> known(heights.size(), 1);
            if (!std::cin.read(reinterpret_cast<char*>(frame), sizeof frame) ||
                !std::cin.read(reinterpret_cast<char*>(heights.data()), heights.size()*sizeof(float))) return 2;
            mmr_env_frame env{};
            env.struct_size = sizeof env;
            env.source = MMR_ENV_GEOMETRY_TRUTH;
            env.k = tick;
            env.width = env.height = 200;
            env.center_x = frame[0]; env.center_y = frame[1];
            env.origin_x = frame[2]; env.origin_y = frame[3];
            env.resolution_m = frame[4];
            env.height_m = env.mid_m = env.bot_m = heights.data();
            env.known = known.data();
            check(mmr_runtime_set_environment(runtime, &env, &error));
            continue;
        }
#endif
        mmr_pad_state pad{};
        pad.struct_size = sizeof pad;
        pad.connected = 1;
        // Negative count: one binary pad sample (or vx, vy, wz in --velocity mode) per tick.
        const bool dense = segments < 0;
        if (velocity && !dense) return 2;
        std::vector<double> inputs;
        if (dense) {
            inputs.resize(-segments * (velocity ? 3 : 7));
            std::cin.get(); // newline
            if (!std::cin.read(reinterpret_cast<char*>(inputs.data()), inputs.size()*sizeof(double))) return 2;
        }
        for (int i = 0; i < (dense ? -segments : segments); ++i) {
            int frames;
            if (velocity) {
                frames = 1;
            } else if (dense) {
                const double *v = inputs.data() + 7*i;
                pad.lx=v[0]; pad.ly=v[1]; pad.rx=v[2]; pad.ry=v[3];
                pad.l2=v[4]; pad.r2=v[5]; pad.buttons=static_cast<uint64_t>(v[6]);
                frames = 1;
            } else if (!(std::cin >> frames >> pad.lx >> pad.ly >> pad.rx) || frames <= 0) return 2;
            for (int f = 0; f < frames; ++f) {
                mmr_control control{};
                control.struct_size = sizeof control;
                mmr_step_out step{};
                step.struct_size = sizeof step;
                if (velocity) {
                    // Explicit root-yaw-rate control. Bypass stick dead zones and heading modes.
                    for (int k = 0; k < 3; ++k) control.cmd[k] = inputs[3*i+k];
                    control.idle_style = 1;
                } else {
                    check(mmr_input_step(runtime, &pad, &control));
                }
                const mmr_feedback* measurement = nullptr;
#ifdef MM_PERCEPTION
                if (live && dense) {
                    RobotSample sample{};
                    if (!std::cin.read(reinterpret_cast<char*>(&sample), sizeof sample)) return 2;
                    mmr_schedule schedule{};
                    schedule.struct_size = sizeof schedule;
                    check(mmr_schedule_for(tick, info.future_points, &schedule));
                    feedback.update(sample, last, schedule.official_target);
                    if (feedback.cached.flags) measurement = &feedback.cached;
                }
#endif
                check(mmr_runtime_step(runtime, velocity ? &control : nullptr, measurement, &step, &error));
#ifdef MM_PERCEPTION
                feedback.previous_k = step.k;
#endif
                check(mmr_runtime_reference(runtime, tick, &window, &error));
                if (window.point_count != n || window.joint_count != 27) return 3;
                for (unsigned j = 0; j < n && j < points; ++j) emit(j);
                // Match WBC read_reference: extend the native prefix on a copy with
                // the current input held. Never consume the next recorded pad here.
                if (preview) {
                    std::size_t length = 0;
                    auto status = mmr_runtime_snapshot(runtime, snapshot.data(), snapshot.size(), &length, &error);
                    if (status == MMR_E_BUFFER_TOO_SMALL) {
                        snapshot.resize(length);
                        status = mmr_runtime_snapshot(runtime, snapshot.data(), snapshot.size(), &length, &error);
                    }
                    check(status);
                    check(mmr_runtime_restore(preview, snapshot.data(), length, &error));
                    for (unsigned j = n; j < points; ++j) {
                        mmr_control held{};
                        held.struct_size = sizeof held;
                        mmr_step_out next{};
                        next.struct_size = sizeof next;
                        if (!velocity) check(mmr_input_step(preview, &pad, &held));
                        check(mmr_runtime_step(preview, velocity ? &control : nullptr, nullptr, &next, &error));
                        check(mmr_runtime_reference(preview, tick + j - n + 1, &window, &error));
                        if (window.point_count != n || window.joint_count != 27) return 3;
                        emit(n - 1);
                    }
                }
                ++tick;
                if (dense) {
                    double data[] = {control.cmd[0], control.cmd[1], control.cmd[2], double(control.mode),
                                     control.heading, double(control.turn_active), control.turn_remaining};
                    std::cout.write(reinterpret_cast<const char*>(data), sizeof data);
                    if (live) {
                        const double stopped = control.stopped;
                        std::cout.write(reinterpret_cast<const char*>(&stopped), sizeof stopped);
#ifdef MM_PERCEPTION
                        mmr_trace_row trace{};
                        trace.struct_size = sizeof trace;
                        check(mmr_runtime_trace(runtime, &trace, 1, &error));
                        if (trace.valid) last = trace; // Preview-only ticks retain the committed anchor.
                        std::cout.write(reinterpret_cast<const char*>(last.root_pos), 2*sizeof(double));
                        std::cout.write(reinterpret_cast<const char*>(last.smoothed_root), 2*sizeof(double));
#endif
                    }
                }
            }
        }
        std::cout.flush();
    }
    if (preview) mmr_runtime_destroy(preview);
    mmr_runtime_destroy(runtime);
    mmr_package_close(package);
}
