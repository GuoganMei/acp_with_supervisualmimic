// t_motion_matching_joy NavIntent 离线测试：模拟导航节点按 10 Hz 发 /nav/mm_intent（WholeBodyMotionPlan 转出的
// TrajectoryInput，ControllerInput.nav_plan），真实控制器 + lib/mm_core 静态库 + NavIntent 运行包，50 Hz 控制 tick。
// 不连 cyber：话题新鲜度按 cyber 的规则在本文件里模拟（1 s 内收到过 = kReady，之后 kLost）。
// 由 tools/mm_offline/run_x86.sh nav-test 编译运行（MM_NAV_TEST_EXP = MM 实验目录，部署 YAML 与现场相同：
// nav_intent.enabled、v_override 0.8 m/s，arrival 不写 = stop）。
//
// 结果读控制器自己的 Cyber 日志 event=nav_result（shim 在进程内保留），参考位姿读 trajectory_output() 的 pelvis（点 0）。
// 判定的是参考到达，不是机器人到达。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/joy_handler.hpp"
#include "cyber/common/log.h" // tools/mm_offline/shim: captured()
#include "controllers/t_motion_matching_joy/t_motion_matching_joy.hpp"

using namespace tars::wbc;
namespace v2 = tars::wbc::t_motion_matching_joy;

namespace
{
constexpr std::int64_t kTickNs = 20'000'000; // 50 Hz
constexpr int kNavPeriod = 5;                // navigation 10 Hz
constexpr int kLostTicks = 50;               // cyber lost_timeout_sec 1.0
constexpr double kPi = 3.14159265358979323846;
constexpr int kButtonA = 0; // XBox button_map index of A

std::string exp_dir()
{
    const char *e = std::getenv("MM_NAV_TEST_EXP");
    return e ? e : "";
}

struct Pt
{
    double x, y, yaw, v;
};

TrajectoryInput plan(std::uint32_t seq, std::vector<Pt> pts, const std::string &source = "")
{
    TrajectoryInput m;
    m.seq = seq;
    m.traj_start_ns = static_cast<std::int64_t>(seq) * 100'000'000;
    m.mani_traj.meta_info = MetaInfo{"", source};
    ChassisTrajectory c;
    for (const Pt &p : pts)
    {
        ChassisTrajectoryPoint q;
        q.x = p.x;
        q.y = p.y;
        q.yaw = p.yaw;
        q.v = p.v;
        c.push_back(q);
    }
    m.mani_traj.chassis_trajectory = c;
    return m;
}

struct Result
{
    std::uint64_t id = 0;
    std::string state, reason;
};

struct Pose2
{
    double x = 0, y = 0, yaw = 0;
};

double wrap(double a)
{
    return std::atan2(std::sin(a), std::cos(a));
}

// One controller in the mm chain, driven tick by tick as the scheduler does; the navigation node republishes the
// latest plan every kNavPeriod ticks while `publishing` (the same seq repeated = keep-alive).
class Sim
{
  public:
    Sim() : ctrl_(joy_config())
    {
        ControllerInitArgs args;
        args.experiment_path = exp_dir();
        ok_ = ctrl_.init(args);
        if (ok_)
            ok_ = ctrl_.warm_up(input());
    }

    static v2::WbcJoyConfig joy_config()
    {
        v2::WbcJoyConfig j;
        j.provided = true;
        j.button_map = JoyHandler::button_map_for("XBox");
        j.joy_sources = {{"mm", "X + Y"}, {"getupzhengmian", "RB + Y"}, {"getupfanmian", "RB + A"}};
        return j;
    }

    bool ok() const { return ok_; }

    // Standalone A: toggles joy/nav.
    void press_a()
    {
        buttons_ = {kButtonA};
        ticks(3);
        buttons_.clear();
        ticks(3);
    }

    void send(const TrajectoryInput &m)
    {
        latest_ = m;
        publishing_ = true;
        last_msg_w_ = w_;
    }

    void stop_publishing() { publishing_ = false; }

    void ticks(int n)
    {
        for (int i = 0; i < n; ++i)
        {
            if (publishing_ && w_ % kNavPeriod == 0)
                last_msg_w_ = w_;
            ctrl_.run(input());
            ++w_;
        }
    }

    // Runs until the result of goal id `id` arrives (or max_s).
    std::optional<Result> until_result(std::uint64_t id, double max_s)
    {
        for (int i = 0; i < static_cast<int>(max_s * 50); ++i)
        {
            if (auto r = result(id))
                return r;
            ticks(1);
        }
        return result(id);
    }

    // event=nav_result lines logged by this controller.
    std::vector<Result> results() const
    {
        std::vector<Result> out;
        const auto &lines = mm_offline_log::captured();
        for (std::size_t i = log_from_; i < lines.size(); ++i)
        {
            if (lines[i].find("event=nav_result") == std::string::npos)
                continue;
            Result r;
            std::istringstream ss(lines[i]);
            for (std::string tok; ss >> tok;)
            {
                if (tok.rfind("id=", 0) == 0)
                    r.id = std::stoull(tok.substr(3));
                else if (tok.rfind("state=", 0) == 0)
                    r.state = tok.substr(6);
                else if (tok.rfind("reason=", 0) == 0)
                    r.reason = tok.substr(7);
            }
            out.push_back(r);
        }
        return out;
    }

    std::optional<Result> result(std::uint64_t id) const
    {
        for (const auto &r : results())
            if (r.id == id)
                return r;
        return std::nullopt;
    }

    // Reference pelvis (world) at the current window point.
    Pose2 pose()
    {
        const auto t = ctrl_.trajectory_output();
        Pose2 p;
        if (!t || !t->multi_dof_joint_trajectory || t->multi_dof_joint_trajectory->points.empty())
            return p;
        const Pose &q = t->multi_dof_joint_trajectory->points[0].transforms[0];
        p.x = q.x;
        p.y = q.y;
        p.yaw = std::atan2(2.0 * (q.qw * q.qz + q.qx * q.qy), 1.0 - 2.0 * (q.qy * q.qy + q.qz * q.qz));
        return p;
    }

  private:
    ControllerInput input()
    {
        ControllerInput in;
        in.plan.source = "none";
        in.state.timestamp_ns = 1'000'000'000 + w_ * kTickNs;
        JoyState j;
        j.timestamp_ns = in.state.timestamp_ns;
        j.axes.assign(8, 0.0f);
        j.buttons.assign(11, 0);
        for (int b : buttons_)
            j.buttons[b] = 1;
        in.joy = j;
        if (latest_)
        {
            in.nav_plan = latest_;
            in.nav_plan_status = w_ - last_msg_w_ <= kLostTicks ? MsgStatus::kReady : MsgStatus::kLost;
        }
        return in;
    }

    MotionMatchingJoyController ctrl_;
    bool ok_ = false;
    std::int64_t w_ = 0;
    std::int64_t last_msg_w_ = -1000;
    bool publishing_ = false;
    std::optional<TrajectoryInput> latest_;
    std::vector<int> buttons_;
    std::size_t log_from_ = mm_offline_log::captured().size();
};

double moved_m(const Pose2 &a, const Pose2 &b)
{
    return std::hypot(b.x - a.x, b.y - a.y);
}

// --- translation of a plan (no package needed) ---

TEST(NavArrival, SourceOptions)
{
    using v2::NavArrival;
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}), NavArrival::kStop), NavArrival::kStop);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}), NavArrival::kPass), NavArrival::kPass);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}, "mm_nav_pass"), NavArrival::kStop), NavArrival::kPass);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}, "mm_nav_stop"), NavArrival::kPass), NavArrival::kStop);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}, "mm_nav_independent_pass"), NavArrival::kStop),
              NavArrival::kPass);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}, "mm_nav_independent"), NavArrival::kPass), NavArrival::kPass);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}, "sru_pass"), NavArrival::kStop), NavArrival::kStop);
    EXPECT_EQ(v2::nav_plan_arrival(plan(1, {{1, 0, 0, 0}}, "mm_navpass"), NavArrival::kStop), NavArrival::kStop);
}

// Facing (ab084ca): independent / travel override only the facing; without either the yaml nav_intent.independent applies.
TEST(NavArrival, FacingOptions)
{
    EXPECT_FALSE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}), false));
    EXPECT_TRUE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}), true));
    EXPECT_TRUE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}, "mm_nav_independent_stop"), false));
    EXPECT_FALSE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}, "mm_nav_travel_pass"), true));
    EXPECT_TRUE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}, "mm_nav_pass"), true)); // arrival only: yaml facing kept
    EXPECT_TRUE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}, "mm_nav_independent_travel"), false)); // independent wins
    EXPECT_FALSE(v2::nav_plan_independent(plan(1, {{1, 0, 0, 0}}, "sru_independent"), false)); // not an mm_nav source
}

TEST(NavArrival, LastPointCarriesArrivalAndVIsOnlySpeed)
{
    v2::NavVOverrideConfig over;
    over.enabled = true;
    over.v = 0.8;
    std::vector<mmr_nav_intent> out;
    const TrajectoryInput p = plan(1, {{1.5, 0, 0, 0}, {3, 1, 0.5, 0}}, "mm_nav_independent_stop");
    v2::nav_intents_from_plan(p, 7, over, v2::NavArrival::kStop, v2::nav_plan_independent(p, false), out);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].arrival, MMR_NAV_ARRIVAL_PASS);
    EXPECT_EQ(out[1].arrival, MMR_NAV_ARRIVAL_STOP); // v_override 0.8 > 0 no longer turns the target into a pass
    EXPECT_EQ(out[0].facing, MMR_NAV_FACING_INDEPENDENT);
    EXPECT_DOUBLE_EQ(out[1].speed_mps, 0.8);
    EXPECT_EQ(out[0].id, 7u);
    EXPECT_EQ(out[1].op, MMR_NAV_OP_APPEND);

    v2::nav_intents_from_plan(plan(2, {{0, 0, kPi / 2, 0}}), 9, v2::NavVOverrideConfig{}, v2::NavArrival::kPass, false, out);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].arrival, MMR_NAV_ARRIVAL_PASS);
    EXPECT_EQ(out[0].facing, MMR_NAV_FACING_TRAVEL);
    EXPECT_DOUBLE_EQ(out[0].speed_mps, 0.0); // upstream v 0 = package default
}

// --- the real controller with the package ---

class NavIntent : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        if (exp_dir().empty())
            GTEST_SKIP() << "MM_NAV_TEST_EXP not set";
        ASSERT_TRUE(sim.ok());
        sim.ticks(25);
        sim.press_a(); // joy -> nav
    }
    Sim sim;
};

// The package's run.nav_intent position tolerance (mmrp-046dfbbb2b0742d4 / mmrp-a10e08dbaa875e5a: 0.2 m; in-place turns accepted within 2x).
constexpr double kTolM = 0.2;
constexpr double kYawTol = 0.26; // 15 deg

TEST_F(NavIntent, StopTurnsInPlace)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{0.0, 0.0, kPi / 2, 0.0}})); // deployed yaml: arrival default stop, v_override 0.8
    const auto r = sim.until_result(1, 15);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
    sim.ticks(50);
    const Pose2 b = sim.pose();
    EXPECT_NEAR(wrap(b.yaw - a.yaw), kPi / 2, kYawTol);
    EXPECT_LT(moved_m(a, b), 2 * kTolM);
}

TEST_F(NavIntent, StopTurnsInPlace180)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{0.0, 0.0, kPi * 0.999, 0.0}}, "mm_nav_stop"));
    const auto r = sim.until_result(1, 15);
    ASSERT_TRUE(r);
    sim.ticks(50);
    const Pose2 b = sim.pose();
    EXPECT_NEAR(std::abs(wrap(b.yaw - a.yaw)), kPi, kYawTol) << r->state << " " << r->reason;
    EXPECT_LT(moved_m(a, b), 2 * kTolM);
}

TEST_F(NavIntent, PassDoesNotTurn)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{0.0, 0.0, kPi / 2, 0.0}}, "mm_nav_pass"));
    const auto r = sim.until_result(1, 5);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "passed") << r->reason;
    sim.ticks(100);
    EXPECT_LT(std::abs(wrap(sim.pose().yaw - a.yaw)), 0.35);
}

TEST_F(NavIntent, StopAtTargetAndStand)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{1.5, 0.0, 0.0, 0.0}}));
    const auto r = sim.until_result(1, 15);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
    const Pose2 b = sim.pose();
    EXPECT_NEAR(moved_m(a, b), 1.5, kTolM);
    sim.ticks(100); // stands: the keep-alive does not restart anything
    EXPECT_LT(moved_m(b, sim.pose()), 0.05);
    EXPECT_EQ(sim.results().size(), 1u);
}

TEST_F(NavIntent, PassThroughTarget)
{
    sim.send(plan(1, {{1.5, 0.0, 0.0, 0.0}}, "mm_nav_pass"));
    const auto r = sim.until_result(1, 15);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "passed") << r->reason;
}

TEST_F(NavIntent, WaypointsThenStopWithHeading)
{
    sim.send(plan(1, {{1.5, 0.0, 0.0, 0.0}, {3.0, 1.0, kPi / 2, 0.0}}));
    const auto r1 = sim.until_result(1, 15);
    ASSERT_TRUE(r1);
    EXPECT_EQ(r1->state, "passed") << r1->reason;
    const auto r2 = sim.until_result(2, 20);
    ASSERT_TRUE(r2);
    EXPECT_EQ(r2->state, "arrived") << r2->reason;
}

TEST_F(NavIntent, NearZeroCancels)
{
    sim.send(plan(1, {{3.0, 0.0, 0.0, 0.0}}));
    sim.ticks(50);
    sim.send(plan(2, {{0.0, 0.0, 0.0, 0.0}}));
    sim.ticks(3);
    const auto r = sim.result(1);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "cancelled");
    EXPECT_EQ(r->reason, "cancel_request");
    EXPECT_FALSE(sim.result(2));
}

TEST_F(NavIntent, ReplaceThenArrive)
{
    sim.send(plan(1, {{3.0, 0.0, 0.0, 0.0}}));
    sim.ticks(50);
    sim.send(plan(2, {{0.0, 1.5, kPi / 2, 0.0}}));
    const auto r1 = sim.until_result(1, 0.1); // applied at the next official core step (30 Hz)
    ASSERT_TRUE(r1);
    EXPECT_EQ(r1->reason, "replaced");
    const auto r2 = sim.until_result(2, 20);
    ASSERT_TRUE(r2);
    EXPECT_EQ(r2->state, "arrived") << r2->reason;
}

TEST_F(NavIntent, TakeoverCancels)
{
    sim.send(plan(1, {{3.0, 0.0, 0.0, 0.0}}));
    sim.ticks(50);
    sim.press_a(); // nav -> joy
    const auto r = sim.result(1);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "cancelled");
}

TEST_F(NavIntent, TopicLossStands)
{
    sim.send(plan(1, {{4.0, 0.0, 0.0, 0.0}}));
    sim.ticks(50);
    sim.stop_publishing();
    sim.ticks(kLostTicks + kNavPeriod + 2);
    const auto r = sim.result(1);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "cancelled");
    sim.ticks(100);
    const Pose2 a = sim.pose();
    sim.ticks(50);
    EXPECT_LT(moved_m(a, sim.pose()), 0.05);
}
// --- capabilities exercised by tools/send_nav_intent/nav_intent_console.py scenarios ---

// Known core limit (mmrp-046dfbbb2b0742d4 / mmrp-a10e08dbaa875e5a): no clip takes a step this small, the goal ends failed/stalled about 0.29 m away.
// Recorded so a package or core that fixes it shows up here.
TEST_F(NavIntent, NearStopKnownLimit)
{
    sim.send(plan(1, {{0.3, 0.0, 0.0, 0.0}}, "mm_nav_stop"));
    const auto r = sim.until_result(1, 10);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "failed");
    EXPECT_EQ(r->reason, "stalled");
}

// Face and Go backward: turns about 180 deg, walks, turns back at the target. With turn_half_life_s 0.15 (mmrp-046dfbbb2b0742d4)
// about 9 s for 1 m, 0.14 m left (0.08: about 18 s, 0.29 m, accepted by the core's 2x tolerance for turns).
TEST_F(NavIntent, BackwardFaceTravel)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{-1.0, 0.0, 0.0, 0.0}}, "mm_nav_stop"));
    double max_turn = 0;
    int ticks = 0;
    for (; ticks < 30 * 50 && !sim.result(1); ++ticks)
    {
        sim.ticks(1);
        max_turn = std::max(max_turn, std::abs(wrap(sim.pose().yaw - a.yaw)));
    }
    const auto r = sim.result(1);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
    EXPECT_NEAR(moved_m(a, sim.pose()), 1.0, 2 * kTolM);
    EXPECT_GT(max_turn, kPi / 2); // faced the travel direction on the way
    EXPECT_LT(std::abs(wrap(sim.pose().yaw - a.yaw)), kYawTol);
    std::printf("BackwardFaceTravel %.1f s moved=%.2f m max_turn=%.2f rad\n", ticks / 50.0, moved_m(a, sim.pose()),
                max_turn);
}

TEST_F(NavIntent, BackwardIndependent)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{-1.0, 0.0, 0.0, 0.0}}, "mm_nav_independent_stop"));
    double max_turn = 0;
    for (int i = 0; i < 15 * 50 && !sim.result(1); ++i)
    {
        sim.ticks(1);
        max_turn = std::max(max_turn, std::abs(wrap(sim.pose().yaw - a.yaw)));
    }
    const auto r = sim.result(1);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
    EXPECT_NEAR(moved_m(a, sim.pose()), 1.0, kTolM);
    EXPECT_LT(max_turn, 0.5); // walked backward, facing forward
    std::printf("BackwardIndependent max_turn=%.2f rad\n", max_turn);
}

TEST_F(NavIntent, SidestepIndependent)
{
    const Pose2 a = sim.pose();
    sim.send(plan(1, {{0.0, 1.0, 0.0, 0.0}}, "mm_nav_independent_stop"));
    double max_turn = 0;
    for (int i = 0; i < 15 * 50 && !sim.result(1); ++i)
    {
        sim.ticks(1);
        max_turn = std::max(max_turn, std::abs(wrap(sim.pose().yaw - a.yaw)));
    }
    const auto r = sim.result(1);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
    EXPECT_NEAR(moved_m(a, sim.pose()), 1.0, kTolM);
    EXPECT_LT(max_turn, 0.5);
    std::printf("SidestepIndependent max_turn=%.2f rad\n", max_turn);
}

TEST_F(NavIntent, EstopCancels)
{
    sim.send(plan(1, {{3.0, 0.0, 0.0, 0.0}}));
    sim.ticks(50);
    TrajectoryInput m = plan(2, {{1.0, 0.0, 0.0, 0.0}});
    MotionEStopInfo e;
    e.active = true;
    m.estop_info.push_back(e);
    sim.send(m);
    const auto r = sim.until_result(1, 0.2);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "cancelled");
    sim.ticks(50);
    EXPECT_FALSE(sim.result(2)); // the points of an estop message are not submitted
}

TEST_F(NavIntent, KeepAliveAndStaleSeqIgnored)
{
    sim.send(plan(5, {{1.0, 0.0, 0.0, 0.0}}));
    const auto r = sim.until_result(1, 10);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
    sim.ticks(100); // same seq keeps being published; the stop clip finishes
    const Pose2 a = sim.pose();
    sim.send(plan(3, {{2.0, 0.0, 0.0, 0.0}})); // older seq
    sim.ticks(100);
    EXPECT_EQ(sim.results().size(), 1u);
    EXPECT_LT(moved_m(a, sim.pose()), 0.05);
}

TEST_F(NavIntent, ResumeAfterLossNeedsNewSeq)
{
    sim.send(plan(1, {{4.0, 0.0, 0.0, 0.0}}));
    sim.ticks(50);
    sim.stop_publishing();
    sim.ticks(kLostTicks + kNavPeriod + 2);
    ASSERT_TRUE(sim.result(1));
    sim.send(plan(1, {{4.0, 0.0, 0.0, 0.0}})); // same seq again
    sim.ticks(150);
    EXPECT_EQ(sim.results().size(), 1u);
    sim.send(plan(2, {{1.0, 0.0, 0.0, 0.0}}));
    const auto r = sim.until_result(2, 10);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
}

TEST_F(NavIntent, SubgoalPushPassIsContinuous)
{
    // Navigation pushes a 1 m subgoal every 0.5 s (pass), then a final stop: the reference keeps walking.
    const Pose2 a = sim.pose();
    std::uint32_t seq = 1;
    double min_speed = 1e9;
    Pose2 prev = a;
    for (int k = 0; k < 6; ++k)
    {
        sim.send(plan(seq++, {{1.0, 0.0, 0.0, 0.0}}, "mm_nav_pass"));
        for (int i = 0; i < 25; ++i)
        {
            sim.ticks(1);
            const Pose2 p = sim.pose();
            if (k >= 2) // after the start-up
                min_speed = std::min(min_speed, moved_m(prev, p) * 50);
            prev = p;
        }
    }
    EXPECT_GT(min_speed, 0.15); // no stop between pushes
    // A stop goal 1 m ahead received while walking: the reference stops but, like the near-stop limit, can end
    // failed/stalled about 0.28 m short (recorded, not asserted).
    sim.send(plan(seq, {{1.0, 0.0, 0.0, 0.0}}, "mm_nav_stop"));
    const auto r = sim.until_result(seq, 10);
    ASSERT_TRUE(r);
    std::printf("SubgoalPushPass walked=%.2f m min_speed_after_start=%.2f m/s final_stop=%s/%s\n",
                moved_m(a, sim.pose()), min_speed, r->state.c_str(), r->reason.c_str());
}

TEST_F(NavIntent, SpeedCapFollowsVOverride)
{
    // Deployed yaml: v_override 0.8 replaces the upstream 0.35; the goal still arrives.
    sim.send(plan(1, {{1.5, 0.0, 0.0, 0.35}}, "mm_nav_stop"));
    const auto r = sim.until_result(1, 15);
    ASSERT_TRUE(r);
    EXPECT_EQ(r->state, "arrived") << r->reason;
}
} // namespace
