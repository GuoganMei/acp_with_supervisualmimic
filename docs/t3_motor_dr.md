# T3 MotorDR、动作延迟与 push

`t3_27dof` 训练默认开启 MotorDR，可用 `--no-motor_dr` 关闭。电机参数按以下方式采样。

| 参数 | 分布 | 重采样时机 |
|---|---|---|
| 肩、肘、腕 Kp/Kd | 每关节、每个增益独立乘 U[0.9,1.1] | 每回合 reset |
| 腰、髋、膝、踝 Kp/Kd | 每关节、每个增益独立乘 U[0.8,1.2] | 每回合 reset |
| 全部活动关节 armature | 每关节独立乘 U[0.8,1.2] | 每环境启动一次，跨 reset 保持 |

armature 采用 HeFT 的标称值。肩、肘、腕为 0.007，踝为 0.014，髋 yaw、膝、腰 yaw 为 0.021，髋 pitch 和 roll 为 0.038。
每次 PD 采样相对编译模型的默认值缩放，不在上一次随机结果上累乘。
普通 reset 和 CUDA Graph masked reset 共用同一采样实现，未重置环境的增益保持不变。
armature 写入后执行 MuJoCo-Warp `set_const_0` 重算。

Kp、Kd、armature 的实际比例写入 sim context，合计增加 81 维；世界模型和 critic 读取，actor 不直接读取。
镜像增强按关节名称对应的左右置换交换这些比例，不翻转符号。
手腕负载仍由原训练入口控制，默认最高每腕 2 kg，没有因开启 MotorDR 自动关闭。

T3 默认动作延迟为 0、5 或 10 ms，每控制步、每环境独立抽取，回合首步为 0。

Push 默认关闭。`--push_interval 4 6` 从 U[4,6] 秒抽取等待间隔，每环境在 reset 和触发后重抽。
T3 默认世界系速度扰动半宽为 X/Y 各 0.5 m/s、Z 0.2 m/s，roll/pitch 各 0.52 rad/s、yaw 0.78 rad/s。
它是瞬时速度扰动，不是持续施加外力。结束回合的当前步不施加 push。
速度突变发生在当前 transition 的下一状态记录之后，真实 post-push 状态作为下一步起点。
Replay 的 `cut` 阻止世界模型多步监督跨越突变；SIL 不使用跨越 push 的真实回报窗口。
Push 不触发回合结束、不改变动作帧或平地/地形分组。CSV 的 `push_events` 是本进程累计扰动次数。

当前通用的每回合质量、solref 等随机化和有状态传感器链路仍不支持训练图；本次只接通隐式 PD 和启动 armature。

## 2026-12-09 实验基线

基线来自聊天 `01a2539f-c2a2-71c3-b6e3-afc3913188e8`，实际任务为：

`20261208_111855_pm_t3_4090_1gpu_mmstairs_flat50_joint_320k_s0`（DLC 40185）。

两个新实验均从头训练，单张 RTX4090、4096 环境、joint 输入、seed 0、320000 迭代，
使用现有 MM + MotionBricks 楼梯 NPZ，固定平地和楼梯各 2048 个环境；原有其他训练参数保持不变。
第一组增加当时默认关闭的 `--motor_dr`；第二组用 `--push_interval 4 6 --push_velocity 0.5 0.5 0 0 0 0` 增加水平推扰。
两组仍使用当时的标称 armature 0.01 和 5–20 ms 动作延迟。
新参数增加网络 context 维度，因此不加载旧 checkpoint。

每个运行的 `train/args.json` 记录完整参数，`train/domain_randomization.json` 记录启动时的参数比例范围与 context 对照，
`train/train_log.csv` 用于检查实际迭代、非有限计数、平地采集占比及第二组 push 次数。

## 验证

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_motor_dr.py -v
PYTHONPATH=src python -m unittest discover -s tests -p test_split_sampling.py -v
```

MotorDR 测试包括范围分组、context 镜像、push 后 replay 窗口截断；有 CUDA 时还验证真实模型参数、
普通与图捕获的部分 reset、armature 跨 reset 不变、PD context 对应实际模型、平地/地形分组和 push 屏蔽结束环境。
正式提交前另在锁定环境执行缩小网络的实际训练冒烟，覆盖采集、世界模型与策略图捕获。
