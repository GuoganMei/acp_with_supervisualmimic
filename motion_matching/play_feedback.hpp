#pragma once
#include "mmr/mmr.h"
#include <algorithm>
#include <cmath>
#include <cstring>

// Wire layout of World.feedback(). T3 leg order is pitch/roll/yaw/knee/pitch/roll.
struct RobotSample {
    double enabled, pelvis[3], yaw, q[12], dq[12], imu[4];
};
static_assert(sizeof(RobotSample) == 33 * sizeof(double));

// WBC t_motion_matching_joy::update_mm_feedback, in the reset-local MM frame.
struct PlayFeedback {
    mmr_feedback cached{};
    bool fb_have_z_zero_ = false;
    double fb_z_zero_ = 0;
    uint64_t previous_k = 0;

    void update(const RobotSample& sample, const mmr_trace_row& last, uint64_t target) {
        if (!sample.enabled) {
            cached = {};
            return;
        }
        // Retain the previous measurement on preview ticks.
        if (!last.valid || target <= previous_k) return;
        auto& fb = cached;
        fb = {};
        fb.struct_size = sizeof fb;
        fb.flags = MMR_FEEDBACK_HAS_PELVIS;
        const double* rpos = sample.pelvis;
        const double* xy = std::isfinite(last.smoothed_root[0]) ? last.smoothed_root : last.root_pos;
        const double dist = std::hypot(rpos[0]-xy[0], rpos[1]-xy[1]);
        const double scale = std::min(1., 2.5 / std::max(dist, 1e-6));
        for (int k = 0; k < 2; ++k)
            fb.pelvis_pos[k] = xy[k] + (rpos[k]-xy[k])*scale;
        fb.pelvis_pos[2] = rpos[2];
        fb.pelvis_yaw = sample.yaw;

        const auto& [qw0, qx0, qy0, qz0] = sample.imu;
        auto q_at = [&](int i) { return sample.q[i]; };
        auto dq_at = [&](int i) { return sample.dq[i]; };
        const double qn = std::sqrt(qw0 * qw0 + qx0 * qx0 + qy0 * qy0 + qz0 * qz0);
        if (std::isfinite(qn) && qn > 1e-6)
        {
            const double qw = qw0 / qn, qx = qx0 / qn, qy = qy0 / qn, qz = qz0 / qn;
            const double R_imu[3][3] = {
                {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)},
                {2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)},
                {2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)}
            };
            const double yaw_imu = std::atan2(R_imu[1][0], R_imu[0][0]);
            const double cy = std::cos(-yaw_imu), sy = std::sin(-yaw_imu);
            struct Frame3 {
                double p[3] = {0, 0, 0};
                double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                void tr(double x, double y, double z) {
                    for (int i = 0; i < 3; ++i) p[i] += R[i][0] * x + R[i][1] * y + R[i][2] * z;
                }
                void rx(double a) {
                    const double c = std::cos(a), sn = std::sin(a);
                    for (int i = 0; i < 3; ++i) {
                        const double r1 = R[i][1], r2 = R[i][2];
                        R[i][1] = r1 * c + r2 * sn;
                        R[i][2] = -r1 * sn + r2 * c;
                    }
                }
                void ry(double a) {
                    const double c = std::cos(a), sn = std::sin(a);
                    for (int i = 0; i < 3; ++i) {
                        const double r0 = R[i][0], r2 = R[i][2];
                        R[i][0] = r0 * c - r2 * sn;
                        R[i][2] = r0 * sn + r2 * c;
                    }
                }
                void rz(double a) {
                    const double c = std::cos(a), sn = std::sin(a);
                    for (int i = 0; i < 3; ++i) {
                        const double r0 = R[i][0], r1 = R[i][1];
                        R[i][0] = r0 * c + r1 * sn;
                        R[i][1] = -r0 * sn + r1 * c;
                    }
                }
            };
            double R_tilt[3][3];
            for (int j = 0; j < 3; ++j)
            {
                R_tilt[0][j] = cy * R_imu[0][j] - sy * R_imu[1][j];
                R_tilt[1][j] = sy * R_imu[0][j] + cy * R_imu[1][j];
                R_tilt[2][j] = R_imu[2][j];
            }
            double p_sole_z[2] = {-0.817, -0.817};
            double v_leg[2] = {0.0, 0.0};
            for (int side_i = 0; side_i < 2; ++side_i)
            {
                const double side = side_i == 0 ? 1.0 : -1.0;
                const int base = 6 * side_i;
                const int roll_idx = base + 5;
                Frame3 f;
                std::memcpy(f.R, R_tilt, sizeof R_tilt);
                f.tr(0, side * 0.080533, -0.021579);
                f.rx(-side * (3.14159265358979323846 / 12.0));
                f.ry(q_at(base + 0));
                f.tr(0, side * 0.059694, -0.05484);
                f.rx(side * (3.14159265358979323846 / 12.0));
                f.rx(q_at(base + 1));
                f.tr(0, 0, -0.14);
                f.rz(q_at(base + 2));
                f.tr(-0.015, 0, -0.16);
                f.ry(q_at(base + 3));
                f.tr(0.015, 0, -0.40);
                f.ry(q_at(base + 4));
                f.tr(0, 0, -0.0085505);
                f.rx(q_at(roll_idx));
                const double z_heel = f.p[2] + f.R[2][0] * (-0.075) + f.R[2][2] * (-0.040);
                const double z_toe = f.p[2] + f.R[2][0] * (0.130) + f.R[2][2] * (-0.040);
                p_sole_z[side_i] = std::min(z_heel, z_toe);
                v_leg[side_i] = std::fabs(dq_at(base + 0)) + std::fabs(dq_at(base + 3)) + 0.5 * std::fabs(dq_at(base + 4));
            }
            const double min_p_z = std::min(p_sole_z[0], p_sole_z[1]);
            if (!fb_have_z_zero_ && last.k <= 45 && std::min(v_leg[0], v_leg[1]) < 1.2)
            {
                fb_z_zero_ = std::clamp(rpos[2] + min_p_z, -0.08, 0.08);
                fb_have_z_zero_ = true;
            }
            const double z_sole_mm[2] = {rpos[2] + p_sole_z[0] - fb_z_zero_, rpos[2] + p_sole_z[1] - fb_z_zero_};
            const bool c0 = (p_sole_z[0] <= min_p_z + 0.028) && (v_leg[0] < 2.8);
            const bool c1 = (p_sole_z[1] <= min_p_z + 0.028) && (v_leg[1] < 2.8);
            const bool split_step = c0 && c1 && std::fabs(z_sole_mm[0] - z_sole_mm[1]) > 0.045;
            if ((c0 || c1) && !split_step && std::isfinite(z_sole_mm[0]) && std::isfinite(z_sole_mm[1]))
            {
                fb.foot_support_z[0] = z_sole_mm[0];
                fb.foot_support_z[1] = z_sole_mm[1];
                fb.flags |= MMR_FEEDBACK_HAS_FOOT_SUPPORT;
                if (c0)
                    fb.flags |= MMR_FEEDBACK_LEFT_CONTACT;
                if (c1)
                    fb.flags |= MMR_FEEDBACK_RIGHT_CONTACT;
            }
        }
    }
};
