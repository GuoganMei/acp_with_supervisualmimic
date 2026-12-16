#pragma once
// 统一数据类型：节点内部表示。proto 仅在 cyber_interface 边界转换一次，
// 各 controller 只面对这里的内部结构。
//  · 输入轨迹用 A 内部 convert 后形态（非 proto），便于 A controller 原样迁入。
//    入口 proto：TeleopWholebodyPlan(/teleop/trajectory) 与 WholeBodyMotionPlan(规划/
//    agent)，都裹同一 ManiUnifiedTrajectory，靠 ControllerInput.source 区分。
//    IK 完全内置（同 A），WBC 不再吃 BodyCommands 输入。
//  · 输出 BodyCommands ≡ proto tars.ts_wbd_msgs.BodyCommands。
//  · DOF 一律按 model.nu 动态读取，不写死。

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <unordered_map>
#include <utility>

namespace tars::wbc
{

    // 机器人型号：区分 A / T 的行为差异（cyber 边界选话题/seq 策略、调度器使能与
    // warmup→run 进入语义等）。放公共类型层，cyber 与调度器共用同一定义。
    enum class RobotType
    {
        kA,
        kT,
    };

    enum class MsgStatus
    {
        kUnknown, // topic not subscribed
        kNone,    // subscribed, no message yet
        kReady,   // fresh; event topics stay ready after first receipt
        kLost,    // previously received, now timed out
    };

    // ============================ 公共原语 ============================
    struct Header
    {
        std::uint32_t seq = 0;
        std::int64_t stamp_ns = 0;
        std::string frame_id;
    };

    struct Pose
    { // ≡ A 的 PoseXYZW
        double x = 0, y = 0, z = 0;
        double qx = 0, qy = 0, qz = 0, qw = 1;
        bool position_valid = true;
    };

    struct Twist
    {                                  // ≡ A 的 ManiTwist
        double lx = 0, ly = 0, lz = 0; // 线速度 m/s
        double ax = 0, ay = 0, az = 0; // 角速度 rad/s
    };

    struct ChassisVelocity
    {
        double vx = 0, vy = 0, wr = 0;
    };

    struct FramePose
    {
        std::string name;
        Pose pose;
    };

    struct FrameVelocity
    { // 单 frame 笛卡尔速度
        std::string name;
        Twist twist;
    };
    // 控制器已生效的参考；关节按名对齐，base 位姿在模型参考的世界系中，速度在 base 本体系中。
    // 包含部署覆盖与透传结果，仅供节点内部切链接续，不改变外部消息接口。
    struct ControllerReference
    {
        std::unordered_map<std::string, double> joint_positions, joint_velocities;
        std::optional<FramePose> base;
        std::optional<Twist> base_velocity;
    };
    struct FrameAcceleration
    { // 单 frame 笛卡尔加速度
        std::string name;
        Twist twist;
    };

    // ===================== 输入轨迹（A 内部形，多点）=====================
    // time_from_start_sec = 相对 header 的 delta_t。frame/joint 二选一或并存；
    // 仅含 EE 位姿时由内部 IK 解算关节角。

    // EE 末端轨迹（A 型主用）
    struct ManiFrameTrajectoryPoint
    {
        std::vector<FramePose> frame_poses;          // name+pose 配对
        std::vector<FrameVelocity> frame_velocities; // name+twist 配对，与 frame_poses 同名对齐；上游未发则空
        double time_from_start_sec = 0;
    };
    struct ManiFrameTrajectory
    {
        std::vector<ManiFrameTrajectoryPoint> points;
        // 轨迹内嵌时间戳（ns，proto frame_trajectory.header.stamp = 图像采集时刻 img time）。
        // 非 0 时 sampler 用它作时间匹配基准 traj_start（而非外层消息 plan.header）——E2E/agent 链路
        // plan.header 是规划器发消息时刻、比图像采集晚一整段感知+规划耗时(几十 ms)，用它会让
        // effective_time=now−traj_start 偏小→采更早的点→输出整体后移。优先内部 header（≡ awe
        // ConvertAgentTrajToState "Prefer inner frame_trajectory header over outer plan header"）。
        // 0 = 用消息 header 时刻。
        std::int64_t timestamp_ns = 0;
    };

    // 关节轨迹（T 型主用）
    struct ManiJointTrajectoryPoint
    {
        std::vector<std::string> joint_names;
        std::vector<double> positions;     // rad
        std::vector<double> velocities;    // rad/s
        std::vector<double> accelerations; // rad/s^2
        std::vector<double> efforts;       // Nm
        double time_from_start_sec = 0;
    };
    struct ManiJointTrajectory
    {
        std::vector<ManiJointTrajectoryPoint> points;
        // 轨迹内嵌时间戳（ns，proto joint_trajectory.header.stamp）。非 0 且纯关节轨迹时，
        // sampler 用它作时间基准（而非消息 header），让遥操重复下发同一多点关节轨迹不漂移
        // （≡ A pure_joint_traj 用自身 timestamp）。0 = 用消息 header 时刻。
        std::int64_t timestamp_ns = 0;
    };

    // 浮动基/多自由度轨迹（A 用：base/anchor 等）
    struct MultiDOFJointTrajectoryPoint
    {
        std::vector<Pose> transforms;
        std::vector<Twist> velocities;
        std::vector<Twist> accelerations;
        double time_from_start_sec = 0;
    };
    struct MultiDOFJointTrajectory
    {
        std::vector<std::string> joint_names;
        std::vector<MultiDOFJointTrajectoryPoint> points;
    };

    // 底盘 ego 路径（≡ A 的 TrajectoryPoint / Trajectory）
    struct ChassisTrajectoryPoint
    {
        double x = 0, y = 0, yaw = 0;
        double curvature = 0, s = 0;
        double v = 0, wr = 0;
        double t = 0; // relative_time
    };
    using ChassisTrajectory = std::vector<ChassisTrajectoryPoint>;

    struct MetaInfo
    {
        std::string uid;
        std::string source; // 上游模块名，如 "teleop" / "valve"
    };

    // 收敛内核：TeleopWholebodyPlan 与 WholeBodyMotionPlan 都裹它。
    struct ManiUnifiedTrajectory
    {
        std::optional<MetaInfo> meta_info;
        std::optional<ManiFrameTrajectory> frame_trajectory;
        std::optional<ManiJointTrajectory> joint_trajectory;
        std::optional<MultiDOFJointTrajectory> multi_dof_joint_trajectory;
        std::optional<ChassisTrajectory> chassis_trajectory;
        bool hold_left_arm = false; // 由 meta_info.source 解析得出
        bool hold_right_arm = false;
        bool hold_neck = false;
        // Wire bit positions are protocol constants, never model joint indices.
        std::int32_t joint_mask = 0;
        std::vector<std::string> locked_body_joints() const
        {
            std::vector<std::string> names;
            if (joint_mask & 1024) names.emplace_back("waist_lift_joint");
            if (joint_mask & 2048) names.emplace_back("waist_pitch_joint");
            if (joint_mask & 4096) names.emplace_back("waist_yaw_joint");
            return names;
        }
        // Other unused proto fields (move_type/motion_type/...) remain omitted.
    };

    // IMU 状态：T 型 RL 必需（base 姿态/角速度），A 型若无独立 IMU 话题则缺省。
    // 轴系按话题原始值填充，机体坐标变换/符号约定交给 robot_model/config，不在此处硬编码。
    struct ImuState
    {
        std::array<double, 3> accel{{0, 0, 0}};   // 线加速度 m/s^2
        std::array<double, 3> gyro{{0, 0, 0}};    // 角速度 rad/s
        std::array<double, 3> rpy{{0, 0, 0}};     // roll/pitch/yaw rad（话题提供则填）
        std::array<double, 4> quat{{0, 0, 0, 1}}; // 姿态四元数 x,y,z,w
    };

    // ===================== 低层状态 RobotState =====================
    // 由 cyber_interface 读取，喂入 ControllerInput。
    // Gravity-aligned FAST-LIO2 odom, transformed to pelvis at scan end by navigation.
    struct FastLioPelvis
    {
        static constexpr std::int64_t max_age_ns = 300000000;
        std::int64_t stamp_ns;
        std::string frame_id;
        double x, y, yaw;
    };

    struct RobotState
    {
        std::int64_t timestamp_ns = 0;
        std::vector<std::string> joint_names;
        std::vector<double> q;            // 实际关节角 rad
        std::vector<double> dq;           // 实际关节角速度 rad/s
        std::vector<double> effort;       // 实际力矩 Nm
        // 命令回声（BodyFeedback.joint_command_echoes，剔除 base_x/y/z 虚拟关节）：
        // 上周期下发命令的回读，A 用于 ControlInfo 的实际/命令对比调试。
        std::vector<std::string> q_cmd_joint_names;
        std::vector<double> q_cmd;
        std::vector<FramePose> poses;     // 关键 frame 位姿反馈
        std::optional<ImuState> imu;      // base IMU（T 主用）
        std::optional<ChassisVelocity> chassis_velocity;
        std::optional<std::array<float, 187>> terrain_scan;
        std::optional<FastLioPelvis> fast_lio_pelvis;
        bool terrain_scan_held = false; // 上一张有效图，只供已运行且允许短时复用的策略。
    };

    // ===================== 任务状态（/agent/task_command）=====================
    // ≡ A 的 AgentTaskState：cyber_interface 据它路由轨迹源，调度器据它选 controller。
    enum class CtrlModeName
    {
        kCtrlDisabled = 0,
        kCtrlViaE2E = 1,
        kCtrlViaWBP = 2,
        kCtrlViaWBC = 3,
    };
    enum class ManiTeleopModeName
    {
        kNone = 0,
        kPico = 1,
        kJoy = 2,
        kFlexiv = 3,
        kPicoWithChassis = 4,
    };
    struct AgentTaskState
    {
        std::int64_t timestamp_ns = 0;
        bool ctrl_enabled = false;
        bool teleop_chassis_enabled = false;
        bool teleop_mani_enabled = false;
        CtrlModeName ctrl_mode = CtrlModeName::kCtrlDisabled;
        ManiTeleopModeName teleop_mani_mode = ManiTeleopModeName::kNone;
        // 非夕全身复位使能位（Task.flexiv_go_home_enable）：WBC **不消费**，只透传到
        // control_info 供下游观察。故此处不参与任何门控/选链判断。
        bool flexiv_go_home_enable = false;
    };

    // 手柄原始状态：A(/hmi/pad_cmd 的 HmiCommand.joy_cmd) 与 T(joy 话题 sensor_msgs.Joy)
    // 归一成同一 {axes,buttons}。cyber_interface 只做 proto→此结构的归一；
    // 按键边沿/组合键/模式切换语义由 joy_handler 消费本结构后实现。
    struct JoyState
    {
        std::int64_t timestamp_ns = 0;
        std::vector<float> axes;
        std::vector<int> buttons;
    };

    struct PicoJoyState
    {
        std::int64_t timestamp_ns = 0;
        std::vector<float> axes;
        std::vector<std::string> buttons;
    };

    // ===================== 输出 BodyCommands =====================
    // WBC 不显式传 state_request：chassis 使能/急停由下游 ts_wbd 驱动据 chassis 命令
    // 自动生成，关节侧驱动也不消费它，故此处不保留该字段。
    // JointControl 字段必须保留 proto2 optional 语义（用 optional，不用 0 缺省）：
    // ts_wbd 驱动逐字段 has_*() 分支，未置位的 kp/kd 走执行器默认增益——A 只发 position，
    // 若把未填字段显式发 0 会被当成"命令零增益"，关节打软。T 则五个全填。
    struct JointControl
    {
        std::optional<double> position; // rad
        std::optional<double> velocity; // rad/s
        std::optional<double> torque;   // Nm
        std::optional<double> kp;
        std::optional<double> kd;
    };
    struct JointCommand
    {
        std::string joint_name;
        std::uint32_t seq = 0;
        std::uint64_t timestamp_ns = 0;
        std::vector<JointControl> controls; // repeated：可多采样/多 DOF
    };
    struct ChassisCommand
    {
        std::uint32_t seq = 0;
        std::uint64_t timestamp_ns = 0;
        std::vector<ChassisVelocity> controls; // repeated
    };
    struct BodyCommands
    {
        Header header;
        std::vector<JointCommand> joints;
        std::optional<ChassisCommand> chassis;
        // 本周期受控 frame 的**目标**位姿（proto BodyCommands.poses）。语义 = solver 真正
        // 求解用的目标，即 ControlInfo.target_frames 同一份数据（hold 改写**之后**：被 hold
        // 的臂这里是锁定位姿，不是上游原始目标——否则可视化会显示"该动"而 WBC 故意没动）。
        // 由 scheduler.publish_target_poses 开关门控，默认关（见 controller_scheduler.hpp
        // Config）。空 vector = 本周期不发（开关关 / kWarmUp / kReady / controller 不出
        // ControlInfo）。
        //
        // ★★ 消费方按机型分两类，**别再当成"纯诊断字段"**（20260903 订正，原注释写的
        //    "driver 不消费"对 flexiv 是错的）：
        //  · A/T/X：driver 吃 joints，本字段确实只是诊断/可视化。
        //  · **flexiv**：wbd 只吃**本字段**（frame pose，控制器自己做笛卡尔控制），
        //    **不吃 joints** ⇒ 本字段是那条链的**控制通路**，不是诊断。
        //    连带两条：
        //      1) teleop 下发的表达系（各臂 {side}_base_link）经此**原样直通**到 wbd，
        //         中间无人变换；WBC 侧的 placo 会把它当世界系解，但那份 joint 输出无人消费。
        //      2) 填充点在 controller_scheduler.cpp:1381 的 `if (produced)` 内，而
        //         produced 只表示"controller 出了命令"，与 solver 是否 success 无关
        //         （s.success 仅进 success_rate 诊断）。**若给 produced 加上"解必须成功"
        //         的条件，flexiv 会整条链静默停发** —— 改那里前先看这条。
        std::vector<FramePose> poses;
    };

    // ===================== 调试输出（可选）=====================
    // A: /wbc/control_info —— proto tars.wbcinfo.ControlInfo 的精简子集（实际/命令对比 +
    //    控制 frame 误差 + 求解器状态）。proto 还有 frame 轨迹/历史/底盘/标定等重型字段，
    //    按需再在 cyber_interface 内补全。
    struct WbcJointStatus
    {
        std::string name;
        double q_actual = 0, q_command = 0;
        double dq_actual = 0, dq_command = 0;
    };
    struct WbcSolverStatus
    {
        bool success = false;
        int iterations = 0;
        double max_pos_error = 0, max_ori_error = 0;
        double compute_time_ms = 0;
    };
    struct WbcFrameError
    {
        std::vector<std::string> frame_names;
        std::vector<double> pos_error; // 每 frame 位置误差
        std::vector<double> ori_error; // 每 frame 姿态误差
    };
    // frame 名+位姿集合（target_frames / actual_frames 用）。
    struct WbcFrameStatus
    {
        std::vector<FramePose> frames; // name + pose
    };
    // 底盘控制状态（≡ A ChassisControlState 精简）：命令快照 + base 位置（control 误差近似）。
    struct WbcChassisState
    {
        std::optional<ChassisVelocity> chassis_cmd;
        double lon_pos_control_error = 0; // base_x
        double lat_pos_control_error = 0; // base_y
        double yaw_control_error = 0;     // base_z
    };
    // IK 求解结果（scheduler 代求 IK 后填，controller 直接用）。ControlInfo 内嵌它，故定义在前。
    struct IKOutput
    {
        std::vector<std::string> joint_names;
        std::vector<double> positions;  // rad
        std::vector<double> velocities; // rad/s（速度级 IK 时填）
        // Nm 重力补偿前馈（动力学 solver 填，additive ff 给执行器 PD；kin/nnik solver 留空）。
        // 与 joint_names 等长同序，base 关节不在 joint_names 内；mask/不可控关节填 0。
        std::vector<double> torques;
    };
    // DH 标定到位状态（仅标定链 traj_source=="calib" 填）。回报给上游判断当前标定点是否到位。
    struct CalibCheckStatus
    {
        bool arrived = false;
        std::string traj_uid;
    };
    struct ControlInfo
    {
        Header header;
        std::vector<WbcJointStatus> joints;
        std::optional<WbcFrameError> frame_errors;        // 控制 frame 误差(control_frame_errors)
        std::optional<WbcFrameError> actual_frame_errors; // 目标点 vs 实际 FK 误差
        std::optional<WbcSolverStatus> solver_status;
        std::optional<WbcFrameStatus> target_frames; // 本周期 frame 目标位姿
        std::optional<WbcFrameStatus> actual_frames; // 受控 frame 实际 FK 位姿
        std::optional<WbcChassisState> base_state;   // 底盘命令 + base 位置
        // NN 拟人初解（assemble 路径① ik_output；仅 teleop 链有）。随 control_info 一起发，
        // 不再单独 publish /wbc/ik_output_debug。joint_names/positions = 14 臂关节 NN 解。
        std::optional<IKOutput> nn_ik_seed;
        // DH 标定到位状态（仅标定链填）。经 WbcInfo.calib_check_status 发往上游。
        std::optional<CalibCheckStatus> calib_check_status;
        // 非夕全身复位使能位：原样透传 agent Task.flexiv_go_home_enable。optional 语义 =
        // "本拍没读到 task 就不填该 proto 字段"，与"读到了且为 false"区分开（下游据 has_ 判)。
        std::optional<bool> flexiv_go_home_enable;
    };

    // T: /lcmt/locomotion_motion_io —— 参考 motion 的关节/刚体状态（与实际对比调试）。
    //    proto tars.control_msgs.MotionInfo 把各量平铺成 {name,data}，由 cyber_interface 内部展开。
    struct MotionBodyState
    {
        std::string name;
        std::array<double, 3> pos{{0, 0, 0}};     // world 位置
        std::array<double, 4> quat{{0, 0, 0, 1}}; // world 姿态 x,y,z,w
        std::array<double, 3> lin_vel{{0, 0, 0}}; // world 线速度
        std::array<double, 3> ang_vel{{0, 0, 0}}; // world 角速度
    };
    struct MotionInfo
    {
        std::int64_t timestamp_ns = 0;
        std::string motion_name;
        std::vector<std::string> joint_names;
        std::vector<double> joint_pos;
        std::vector<double> joint_vel;
        std::vector<MotionBodyState> bodies; // 关心的刚体（如 pelvis/torso_link）
    };

    // ===================== controller 统一输入 =====================
    struct MotionEStopInfo
    { // 仅 WholeBodyMotionPlan 携带
        bool active = false;
        std::string reason;
        int trajectory_type = 0; // chassis/joint/frame/multidof
        int severity = 0;        // normal/caution/hazard/emergency
        int trajectory_index = 0;
    };

    // 逐周期轨迹匹配结果：scheduler 采样 mani_traj 一次装配，IK 与各 controller 复用。
    // IK 求解器取 frame_point/joint_point/frame_velocity/frame_acceleration。
    struct TrajMatchResult
    {
        // EE 末端
        std::optional<ManiFrameTrajectoryPoint> time_match_frame_point;          // 误差/完成判定
        std::optional<ManiFrameTrajectoryPoint> target_frame_point;              // EE 目标(已平滑)
        std::optional<ManiFrameTrajectory> target_frame_trajectory;              // EE 预览(crocoddyl)
        std::optional<std::vector<FrameVelocity>> target_frame_velocity;         // EE 速度前馈
        std::optional<std::vector<FrameAcceleration>> target_frame_acceleration; // EE 加速度(动力学)
        // 关节
        std::optional<MultiDOFJointTrajectoryPoint> target_multi_dof_point;
        std::optional<ManiJointTrajectoryPoint> target_joint_point; // 关节目标
        std::optional<ManiJointTrajectory> target_joint_trajectory; // 关节预览(crocoddyl)
        // 底盘
        std::optional<ChassisTrajectoryPoint> target_chassis_point; // 底盘单点(placo)
        std::optional<ChassisTrajectory> target_chassis_trajectory; // 底盘预览(crocoddyl/chassis_control)
        // 底盘移动意图（placo_dyn_wbc 据 ChassisAnchor 算：本帧底盘目标相对进入锚点的位移/转角，
        // 纯上游输入量、不含 base FK 反馈）。供 joint_slack 判"操作者是否真想动底盘"用，避免用
        // 实时 base FK 做差形成自激振荡。缺省（其它链/无 anchor）→ solver 回退旧行为。
        std::optional<double> chassis_move_intent_pos; // m，相对进入锚点平移
        std::optional<double> chassis_move_intent_yaw; // rad，相对进入锚点转角(绝对值)
    };

    // IK 求解结果定义已上移至 ControlInfo 之前（被其内嵌）。

    // 底盘遥操控制状态（≡ A 的 TeleopChassisInfo，TeleopWholebodyPlan.chassis_info）。
    struct TeleopChassisInfo
    {
        bool is_joy_control = false;
        bool is_pedal_control = false;
        bool is_override = false;
        bool is_takeover = false;
        bool is_lateral_control = false;
        bool is_reverse_control = false;
    };

    // cyber_interface 一次产出的"轨迹输入"：teleop/agent/e2e 三源归一成同一结构。
    // source 路由 key 由 interface 内部据 task(遥操 / E2E / WBP / WBC) 判定填充——
    // 谁是活跃源、叫什么名，全封闭在边界，调度器拿到的就是完整且已定源的输入。
    struct TeleopReferenceEvent
    {
        std::int64_t timestamp_ns = 0;
        bool hold_left_arm = false, hold_right_arm = false, hold_neck = false;
        bool resetting = false;
    };

    struct TrajectoryValidation
    {
        bool valid = true;
        std::string reason, detail;
        static TrajectoryValidation reject(std::string reason, std::string detail = {})
        { return {false, std::move(reason), std::move(detail)}; }
    };

    // 接收状态与采样/保持参考分开；读取缓存和控制拍不能刷新真实接收时刻。
    struct TrajectorySourceStatus
    {
        bool checked = false, received = false, accepted = false;
        std::string topic, rejection;
        std::uint64_t reception = 0;
        std::int64_t received_ns = 0, now_ns = 0, timeout_ns = 0, publish_ns = 0;
    };

    struct TrajectoryInput
    {
        std::uint32_t seq = 0; // MM navigation deduplicates goals by message sequence.
        // controller 路由 key（call-chain 名），如 "teleop" / "teleop_with_chassis" /
        // "whole_body" / "agent" / "e2e"。用字符串：新增来源只加 config、不必改类型重编译。
        std::string source;
        TrajectorySourceStatus source_status;
        bool teleop_resampled = false;
        bool teleop_reference_stale = false;
        bool teleop_reference_restarted = false;
        std::vector<TeleopReferenceEvent> teleop_reference_events;
        // 自动上肢轨迹是否取自 agent_traj_topic。meta_info.source 是业务阶段标签
        // （如 awr_trajectory / awr_home），不能用来判断 agent/e2e 生产者。
        bool from_agent_topic = false;
        // AWR Connect 的轨迹保持关闭 NNIK：scheduler 不运行节点级 NN seed 求解，controller
        // 也不消费 input.ik_output。仅 CyberInterface 对 agent topic 上 source 前缀为 awr_ 的
        // 轨迹置位；普通 agent / E2E / teleop / calib 均为 false。
        bool disable_nn_seed = false;
        // AWR 录制关节轨迹的严格透传标志：仅 agent topic 上 meta_info.source=awr_trajectory，
        // 且只有 joint trajectory（无 frame/multi-dof/chassis/hold）时置位。scheduler 据此只做
        // 时间采样、不做 transition，placo_kin_wbc 直接下发采样后的 q/dq，不经 Placo 二次求解。
        bool joint_trajectory_passthrough = false;
        ManiUnifiedTrajectory mani_traj; // 原始多点轨迹（收敛内核）

        // 轨迹起始时刻（消息 header.stamp，ns）：各点 time_from_start_sec 的时间基准。
        // 时间匹配 effective_time = now + preview − traj_start 用；未置位（0）=按当前时刻处理。
        std::int64_t traj_start_ns = 0;
        // true 表示 mani_traj 来自 TeleopWholebodyPlan，而非仅复用同一路由 key 的自动轨迹。
        bool mani_from_teleop = false;

        // teleop 专有（TeleopWholebodyPlan）
        bool is_chassis_active = false;
        bool is_mani_active = false;
        std::optional<ChassisVelocity> chassis_cmd;
        std::optional<TeleopChassisInfo> chassis_info; // 底盘遥操控制状态
        std::vector<double> anchor_lin_vel_b;          // noitom anchor
        std::vector<double> anchor_ang_vel_b;

        // planner/agent 专有（WholeBodyMotionPlan）
        std::vector<MotionEStopInfo> estop_info;

        // pad 腰升锁（≡ A lock_waist_lift_from_pad）：A 手柄 HmiCommand.joy_cmd.buttons[10]==1，
        // 由 cyber_interface 解析填充；controller 据它把 waist_lift_joint 加入 hold（锁住不动）。
        bool lock_waist_lift_from_pad = false;
    };

    struct ControllerInput
    {
        RobotState state;
        std::optional<ControllerReference> reference_start;
        bool hold_reference = false;
        bool chain_reference = false;
        TrajectoryInput plan; // cyber_interface 一次产出（轨迹 + source + teleop/estop）
        bool tracking_streams_fresh = true;

        std::optional<TrajectoryInput> nav_plan;
        MsgStatus nav_plan_status = MsgStatus::kUnknown;
        std::optional<PicoJoyState> pico_joy;

        // 原始手柄状态（轴/键电平）：RL locomotion 类 controller 需连续手柄速度指令
        // （vx/vy/wyaw 取自 axes）。scheduler run() 每周期读到 joy 后一并填入；无手柄帧则空。
        // 边沿/组合键/模式切换语义仍由 joy_handler 消费、不在此处。
        std::optional<JoyState> joy;

        // 导航假手柄状态（sensor_msgs.Joy @ /nav/joy_cmd）：导航节点发的连续速度指令
        // （axes 直接 vx/vy/wyaw），仅供 t_navigation 读；不参与 joy_handler。scheduler run()
        // 每周期读 nav_joy 填入；无导航帧则空（controller 返回零速度站立）。
        std::optional<JoyState> nav_joy;

        // 轨迹匹配结果：scheduler 一次装配，IK 与各 controller 复用。ik_output 仅当
        // scheduler 代求 IK 时填，controller 直接用；都不需要则空。
        std::optional<TrajMatchResult> traj_match_result;
        std::optional<IKOutput> ik_output;

        // 上肢（mani）重新激活上升沿：本拍 is_mani_active 由上一拍的 false 变 true。由 scheduler
        // 跨拍观测填充（见 controller_scheduler run()）。典型触发：teleop 持续发 chassis cmd 使 wbc
        // 常激活、上肢链在纯底盘阶段休眠，随后 E2E/agent 上肢轨迹到来使 mani 首次活跃——此刻上肢
        // 链首拍必须用**实测**重新同步（placo seed / transition 起点），否则沿用休眠期陈旧命令缓存
        // → cmd 跳变。上肢 controller 休眠期无法自察此沿（不 run），故由 scheduler 统一置位下发。
        bool mani_reactivated = false;
    };

} // namespace tars::wbc
