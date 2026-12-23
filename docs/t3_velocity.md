# T3_27 平地速度控制

## 本次结果

2026-12-16，DLC 44996 在单张 RTX 4090 上使用 PartyMimic 训练。平地阶段以
`ckpt_018000.pt` 为交付版本。平台已确认停止，最后一条日志为第 23,700 轮，
最后落盘的快照为第 22,000 轮。中途停止没有生成完整优化器存档 `last.pt`。
第 18,000 轮已采样 184,582,144 个环境步，参考分支和速度分支的日志回报分别为
0.841 和 0.674。至此 `nonfinite` 和 `wm_skip` 均为零，价值网络保护机制共跳过 8 次更新。

下表为第 18,000 轮的 MuJoCo 实测，关闭航向保持。每项从默认姿态独立启动，先站立
1 秒，再连续下发 8 秒相同指令，取后 4 秒对应速度轴的均值。

| 方向 | 输入 | 实测 |
| --- | ---: | ---: |
| 前进、后退 (m/s) | +0.80 / −0.80 | +0.724 / −0.683 |
| 快速前进、后退 (m/s) | +2.00 / −1.50 | +1.731 / −1.042 |
| 左移、右移 (m/s) | +0.55 / −0.55 | +0.143 / −0.402 |
| 左转、右转 (rad/s) | +0.55 / −0.55 | +0.450 / −0.381 |

34 组定速、10 组随机切换、10 组模拟摇杆和连续三轮 57 秒演示均未跌倒。
定速测试的前向、侧向、转向平均绝对误差依次为 0.160 m/s、0.125 m/s、0.075 rad/s。
33 组非零指令中 27 组达到下文的方向响应门槛。低速、侧移和急转时的多轴跟踪仍有缺口。
额外的 20 秒零指令测试中累计偏航约 111°，说明站立时也会转动。第 10,000 轮在相同
测试中方向响应为 32/33，零指令累计偏航约 −2°，保留为对照。未连接实体手柄或机器人。

默认演示权重和 ONNX 均取自第 18,000 轮。用 ONNX Runtime CPU 独立控制 950 帧，
与 PyTorch 在相同输入下的动作最大绝对差约为 2.15 × 10⁻⁶。当前工作区的
`logs/t3_velocity/` 中有 `velocity_report.png`、`commands.csv`、`sweep_018000.json`、
`stability_018000.json`、`demo.ort.json` 和独立包 `T3_27_flat_velocity.tar.gz`。

## 运行 play

在仓库根目录运行。需要 Linux 图形桌面和本仓库的 Python 环境。首次建环境用
`uv sync --locked --python 3.13`。默认权重为 `logs/t3_velocity/demo.pt`，也可以传入
`--ckpt /path/to/ckpt_XXXXXX.pt` 直接比较同类 DLC 快照。训练产物放在 git 忽略的 `logs/` 下。

```bash
.venv/bin/python motion_matching/play.py --velocity
.venv/bin/python motion_matching/play.py --velocity --auto
.venv/bin/python motion_matching/play.py --velocity --latest --auto
```

训练期间可用 `--latest` 选择本地 `logs/t3_velocity/ckpt_*.pt` 中迭代数最高的快照。
打开窗口时选取一次，保持同一策略直到退出。新快照需先从 DLC 任务目录同步到本地。
独立演示包中只带精简权重，直接使用前两条命令。

新工作区没有权重时，可通过任一能访问共享盘的 DSW 主机取回 DLC 44996 的训练快照。
本次平地演示固定使用第 18,000 轮。无需复制 `last.pt`、动作数据库或 MM SDK。
训练在选定版本后还生成了更高轮次的快照，使用 `--latest` 会选到不同的版本。

```bash
run=20261216_154427_pm_t3_flat_velocity_4090x1_32k_s0
remote=/mnt/data/make/partymimic/jobs/$run/train
mkdir -p logs/t3_velocity
rsync -a "${REMOTE_HOST:-dsw_4090_1}:$remote/ckpt_018000.pt" logs/t3_velocity/
.venv/bin/python motion_matching/play.py --velocity --ckpt logs/t3_velocity/ckpt_018000.pt --auto
```

演示循环持续 19 秒，依次站立、前进、左弧线、停、左移、右移、后退、右转、停。
拨动摇杆或按 WASD、Q、E 可随时接管。窗口失焦会暂停。需要时用 `--gamepad 0` 指定 GLFW 手柄编号。
左上角的 Command 和 Actual 按前、左、逆时针排列，后者为最近 0.5 秒的骨盆运动均值。
右上角以橙色和绿色分别绘制最近 4 秒的指令和实际速度。按 V 切换显示，小窗口会自动隐藏曲线。

| 动作 | 手柄 | 键盘 |
| --- | --- | --- |
| 前后和侧移 | 左摇杆 | W S A D |
| 左右转 | 右摇杆左右 | Q E |
| 加速 | LT | Shift |
| 慢移 | 轻推左摇杆 | Ctrl |
| 锁定零指令 | A | 空格 |
| 回中后解除 | Start | Enter |
| 演示开关 | B | F |
| 航向保持开关 | 使用键盘 | H |
| 重置、暂停 | 面板 | R、P |
| 退出 | 关闭窗口 | Esc |
| 跟随相机、录制 | 面板 | C、F9 |

松开摇杆即回零，锁定零指令后需要先回中再解除。按 R 仅重置仿真。手动和演示都以 50 Hz 更新，
单帧前向、侧向、转向变化量分别限制在 0.08 m/s、0.05 m/s、0.09 rad/s 内。
默认满杆前后为 ±0.8 m/s、横移 ±0.55 m/s、转向 ±0.55 rad/s。LT 满量时前进上限
2 m/s、后退 1.5 m/s、横移 1 m/s、行走转向 1.5 rad/s，原地转向仍为 0.55 rad/s。
这些是输入上限，实际速度由策略和动力学决定。当前只验证 MuJoCo 平地仿真。

默认直接评估原始策略。若长时间直走或侧移时出现偏航，可以按 H 或加 `--heading-hold`。
这个可选的手柄辅助功能在平移且转向杆回中时，用上帧本体角速度和重力向量估计相对航向变化，
对策略的转向输入施加最多 ±0.25 rad/s 的修正。转向、停下和重置均会清除积分。
窗口仍显示手柄指令，另列实际送给策略的转向速度。它不读取全局朝向或目标轨迹，
不参与训练，也不包含在导出的 ONNX 内。评估工具可加同名参数单独比较。

## 训练原理

参考 [Super Visual Mimic 项目](https://supervisualmimic.github.io/)、
[论文第 3 节和公式 6、7](https://supervisualmimic.github.io/SuperVisualMimic.pdf)
以及[官方实现](https://github.com/SuperVisualMimic/SuperVisualMimic)的多编码器联合训练。
在 PartyMimic 内保留原有 MuJoCo-Warp 采样、世界模型、BPTT、特权价值网络和 EMA。
本次用连续速度指令替换视觉任务输入，省去深度、地形和图像时延。

1. 4096 个采样环境固定平分。参考分支把未来 10 帧动作编码到 32 维 tanh 隐变量。
   速度分支只接收当帧生成动作时发出的三轴指令和最近 10 帧本体状态。两支共享动作解码器。
2. 世界模型用两类轨迹更新。每次从回放池采样 2048 个起点，在 32 步想象轨迹中各一半由两支控制。
   两支通过同一个模仿回报和价值函数联合优化。自模仿项只使用与当前分支匹配的回放动作。
3. 速度分支还在自身每一步用同一片段同一帧的参考编码作目标。辅助损失为每维均方误差，
   沿时间求和，对整个批次求均值，系数为 0.1。参考目标和辅助路径上的历史均停止梯度。
   这项损失只更新速度编码器，两支的回报梯度都能训练共享解码器。
4. 训练时已关闭参考关节直连，且每帧本体历史都移除了相对参考朝向。
   部署只保留本体归一化、速度编码器和动作解码器。运行阶段不调用 MM、参考编码器、动作文件、
   世界模型或价值函数。演示序列只模拟按键，无姿态回放。

## 数据和复现

离线生成时需要项目的盲 MM SDK 和 `mmrp-647c298a051715df` 运行包，使用全新目录。

```bash
.venv/bin/python motion_matching/velocity_data.py --out /tmp/t3_commands --clips 640 --seconds 36 --workers 8 --seed 20261216
bash configs/dlc/t3_flat_velocity.sh --dry-run
```

共 640 段，每段 36 秒、50 Hz，合计 1,152,000 帧、6.4 小时。其中 205,709 帧三轴均为零。
首段按 38 组有符号速度分层，后续随机切换定速、步变、斜坡、启停、斜走、弧线和原地转向。
输入范围分别为 [−1.5, 2] m/s、[−1, 1] m/s、[−1.5, 1.5] rad/s。实际参考骨盆速度的
1% 到 99% 分位约为 [−1.14, 1.94]、[−0.74, 0.74]、[−1.28, 1.21]。

每个普通 T3 NPZ 新增 `velocity_command[T,3]`，类型为 float32，坐标为骨盆水平朝向系。
第 t 行就是送入 `mmr_runtime_step` 的 `mmr_control.cmd`。写文件前对比 C++ 回显，写完重放
固定种子再逐行比对，实测速度仅用于审计。加载时校验帧数、频率、关节顺序、类型和有限性，
DLC 预检还会核对清单及各片段的 SHA256。无指令的旧库不能直接用于该分支。

本次远程数据目录为
`/mnt/data/make/partymimic/datasets/20261216_153940_t3_flat_cmd_v1/data/clips`。
按 [DLC 指南](dlc_training.md)准备独立任务目录和代码快照，使用以下命令替换指南中复制训练脚本的一步。

```bash
cp configs/dlc/t3_flat_velocity.sh "$JOB_LOCAL/train.sh"
bash "$JOB_LOCAL/train.sh" --dry-run
```

模板沿用项目的单卡 4090 和锁定环境，已设置数据路径和清单哈希。换数据需同时更新
`MOTION_DIR` 和 `MOTION_INDEX_SHA256`。默认 32,000 轮，每 50 轮记录
`tracker_rew`、`velocity_rew`、`velocity_falls_per_step`、`velocity_latent_mse`。
其中终止比例按环境步统计，不等于整段跌倒率。各分支奖励也无法替代闭环测速。

## 导出和闭环验证

```bash
model=logs/t3_velocity/ckpt_018000.pt
.venv/bin/python tools/export_velocity.py "$model" --out logs/t3_velocity/demo.pt --onnx
.venv/bin/python tools/eval_velocity.py logs/t3_velocity/demo.pt --sweep --seconds 8 \
  --random-trials 10 --pad-trials 10 --demo-loops 3 --out logs/t3_velocity/eval.json
```

导出器生成精简 PyTorch 权重、关节顺序和缩放参数 JSON。可选 ONNX 会核验输入和数值。
两个输入均为 float32，`proprio_history[1,10,87]` 由旧到新，每帧为关节角相对默认值 27、
关节速度 27、机身坐标系角速度 3、投影重力单位向量 3、上一步动作 27。
初始动作为零，首帧填满历史。`velocity_command[1,3]` 使用上表单位。输出为 `action[1,27]`，
逐关节目标为 `default_rad + scale_rad * clip(action, -20, 20)`，下一帧历史记录裁剪后的动作。

评估从默认关节角和足底贴地姿态起步，无参考初始化。每个独立测试先站一秒，统计保持段后半程的
局部平均速度。另有连续 27 秒无重置切换和固定种子的随机切换。上述测试直接发送阶跃指令。
演示测试另走一遍与 play 相同的按键映射和限速斜坡，`--demo-loops 3` 可连续跑三遍。
`--pad-trials 10` 额外生成十组连续模拟摇杆输入，每组十次随机变更摇杆和扳机，再持续回中三秒。
报告中的 `yaw_change_rad` 是整段累计的航向变化，便于检查直走时的偏航。

骨盆低于 0.55 米或自身竖直轴与世界竖直轴点积低于 0.25 记为跌倒。速度误差只统计未跌倒的
保持段，需同时看成功段数和首次跌倒时间。`moving_responses` 用于排除站着不动的假成功，
要求所有非零指令轴均同向且达到指令的 25%。这是筛查门槛，跟踪精度请查看逐段 `actual` 和 `error`。
