#pragma once
// controller 基类：声明 controller_scheduler 统一调用的虚接口。
// 新增 controller 继承本类并实现全部虚函数（见落地方案 §2.1）。
//
// 虚接口一览：
//   init           加载时一次   入参: 机器人配置 / exp 地址 / ik_solver 句柄
//                               内部完成配置读取（含原 load_config）；返回是否初始化成功
//   joint_names    加载后       该 controller 输出/受控的关节名列表（与 default_pos/get_joint_cmd 对齐）
//   default_pos    run 前       返回该 controller 的默认姿势（与 joint_names 同序）
//   default_gains  run 前       回 default pos 阶段的关节增益（关节名→kp/kd）；默认空=用节点 config
//   warm_up        切入前预热   灌入输入、填充 obs history、更新指令输出
//   run            运行期每周期 运行一步，更新指令输出
//   get_joint_cmd  每周期下发   关节指令(pos/vel/kp/kd/torq)
//   get_chassis_cmd每周期下发   底盘指令(vx/vy/vyaw)
//   apply_tune     运行期       在线调参（JSON payload），认领者自行解析生效；默认忽略
//   reset          切出时       清理残留状态
//   can_follow_from_current 切入  能否从当前姿态直接接管（true 跳过回 default）；默认 false
//   name/is_ready  调度时       名称标识 / 就绪判断

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/data_type.hpp"

namespace tars::wbc {

class IkSolverBase;  // 由 scheduler 持有并按需提供
class RobotModel;

struct ControllerInitArgs {
  std::shared_ptr<RobotModel> robot_model;            // 机器人配置/运动学模型
  std::string experiment_path;                        // exp 资产/config 地址
  std::shared_ptr<IkSolverBase> ik_solver;            // IK 句柄（可选）
  std::string experiment;                            // 链中的实验名，可含子目录
  // ONNX→TRT 转换通知：begin=true 开始 / false 成功写入；空则不上报。
  std::function<void(const std::string &experiment, bool begin)> converting_notify;

  std::function<void(bool, const std::string &)> model_conversion_callback() const {
    if (!converting_notify) return {};
    return [notify = converting_notify, exp = experiment](bool begin, const std::string &) {
      notify(exp, begin);
    };
  }
};

class ControllerBase {
 public:
  virtual ~ControllerBase() = default;

  // 加载时一次：初始化并在内部完成配置读取。返回是否成功（失败则整条 call chain 被 skip）。
  virtual bool init(const ControllerInitArgs& args) = 0;

  // 该 controller 输出/受控的关节名列表（与 default_pos / get_joint_cmd 对齐，用于回零对位）。
  virtual std::vector<std::string> joint_names() const = 0;

  // run 之前：返回该 controller 的默认姿势（与 joint_names 同序）
  virtual std::vector<double> default_pos() = 0;

  // run 之前：kWarmUp 回 default pos 时该 controller 指定的关节增益（关节名 → {kp, kd}）。
  // 命中的关节用此增益下发，替代节点 config 的 default_kp/kd；未命中的关节仍用 config 默认值。
  // 默认返回空 → 全部走 config default_kp/kd。
  // 用于个别必须与 policy 训练增益对齐的关节（不对齐会抖动），可按关节挑选而非全覆盖。
  virtual std::unordered_map<std::string, std::pair<double, double>> default_gains() { return {}; }

  // 切入前预热：灌入输入、填充 obs history、更新指令输出。
  // 返回是否成功——输入数据不足（如依赖的 IK 命令缺失，build_command_data 失败）时返回 false，
  // 状态机据此不进 RUN（留 kWarmUp 继续 hold default pos，不跳变）。
  virtual bool warm_up(const ControllerInput& input) = 0;

  // 运行期每周期：运行一步并更新指令输出。
  // 返回是否成功——本帧输入不足（cmd 无效等）时返回 false，未产出可下发命令，状态机不下发该帧
  //（保持上一帧/下游 hold），不崩。
  virtual bool run(const ControllerInput& input) = 0;

  // 每周期下发：全部受控关节的指令（每元素一个关节）；无输出返回空。
  virtual std::vector<JointCommand> get_joint_cmd() = 0;
  // 每周期下发：底盘指令；该 controller 不出底盘时返回 nullopt。
  virtual std::optional<ChassisCommand> get_chassis_cmd() = 0;

  // 调试输出（可选）：本周期 ControlInfo（实际/命令对比 + frame 误差 + solver 状态）。
  // 默认不出（nullopt）；scheduler 收集后经 cyber 发布到 /wbc/control_info（plot 工具用）。
  virtual std::optional<ControlInfo> control_info() { return std::nullopt; }

  // 调试输出（可选）：本周期内部自解的 IK 关节解。控制器自持 IK（路径②，如 t_e2e）时返回它，
  // scheduler 收集后经 cyber 发布到 /wbc/ik_output_debug（等价路径① scheduler 代求时发的同款流）。
  // 默认不出（nullopt）。
  virtual std::optional<IKOutput> ik_debug() { return std::nullopt; }

  // 运行期在线调参（可选）：payload 为 JSON 字符串，字段语义由各 controller 自定。
  // scheduler 收到调参消息后对当前链上每个 controller 调一次，认领者自行解析并生效、返回 true；
  // 默认忽略（false = 本 controller 不认这个 payload）。仅在控制线程内调用（与 run/warm_up 同线程）。
  virtual bool apply_tune(const std::string &payload) { return false; }

  // 参考生成器在 warm_up/run 成功后输出窗口，scheduler 交给链内后续 tracker；
  // 产轨迹者自身不计入电机命令或 warmup 就绪。普通 controller 默认不产轨迹。
  virtual std::optional<ManiUnifiedTrajectory> trajectory_output() { return std::nullopt; }

  // A failed reference generator must stop its downstream consumers for this tick.
  virtual bool is_trajectory_source() const { return false; }

  // 切出时清理残留状态
  virtual void reset() = 0;

  // T 切链实例复用：仅重置 ramp 锚点 + counter，保留 obs history。
  // 同 experiment 切源时 controller 实例共享，不需要毁灭性 reset，只需重新捕获锚点以触发
  // reference ramp 平滑过渡。默认空实现（非 RL controller 无 ramp 概念）。
  virtual void re_ramp() {}
  virtual void re_ramp(const ControllerReference &) { re_ramp(); }
  virtual std::optional<ControllerReference> model_reference() const { return std::nullopt; }

  // 能否从机器人当前任意姿态直接接管（无需先回 default pose）。
  // IK 跟随类（placo_kin/placo_dyn）返回 true：trajectory_transition 切入首拍从实测位姿平滑
  // 过渡到目标，无需回零。RL locomotion 类需从已知姿态启动 + 填 obs history → 保持默认 false。
  virtual bool can_follow_from_current() const { return false; }

  virtual bool handles_reference_tilt_recovery() const { return false; }

  virtual bool requires_explicit_start() const { return false; }
  virtual TrajectoryValidation validate_trajectory_source(const ControllerInput &) const { return {}; }
  virtual bool start_input_ready(const ControllerInput &) const { return true; }
  virtual bool run_input_ready(const ControllerInput &input) const { return start_input_ready(input); }

  // 调度用
  virtual std::string name() const = 0;
  virtual bool is_ready() const = 0;
};

}  // namespace tars::wbc
