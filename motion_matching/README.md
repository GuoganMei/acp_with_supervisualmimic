# 用 WBC Motion Matching 生成 T3 训练动作

## 普通格式和 motion matching 模式

在 [flat.json](flat.json) 设置 `motion_format`，或用 `--motion-format` 覆盖。生成和训练默认均为 `ordinary`，可在同一批新 NPZ 上对比两种方式。

| 选择 | 控制帧 t 时策略可见的目标 | 片尾 |
|---|---|---|
| 普通格式 `ordinary` | 在最终参考轨迹上取 t+1 到 t+K | 超出片段时保持最后姿态 |
| motion matching 模式 `motion_matching` | 取 MM 在 t 发出的整行预览。到 t+1 时换成新的一行 | 保留这一帧实际发出的全部预览，绝不跨入下一段 |

### NPZ 精度和版本

两种格式都保存 `fps`、`body_pos_w[T,1,3]`、`body_quat_w[T,1,4]`、`joint_pos[T,27]` 和 `joint_names[27]`。这些字段始终是每个控制帧的当前 MM 参考，用于初始化、奖励、接触和终止判定。60 秒始终计 3000 帧。

MM 片段增加 `motion_format="motion_matching"`、`mm_version` 和 `mm_future[T,11,34]`。列 k−1 表示在 t 帧预测的 t+k 帧，k 从 1 到 11。每个点依次是 XYZ（米）、wxyz 四元数、按 joint_names 排列的 27 个关节角（弧度）。两种精度的当前姿态都保存为 FP32。

| mm_precision | mm_version | mm_future 的编码 |
|---|---|---|
| mixed（MM 默认） | 2 | FP16，XYZ 为相对本行当前根部的世界系位移，四元数和关节角为绝对值 |
| fp32 | 1 | FP32，XYZ 为世界系绝对坐标 |

加载器识别两个版本，在 FP32 下恢复世界坐标和归一化 v2 四元数，再做差分和目标计算。每个预测点都相对同一个当前点，无需逐点累加。直接读文件时可按下面的方式解码。使用仓库的 src 作为 PYTHONPATH。

```python
import numpy as np
from partymimic.mm_format import decode_future

with np.load(path, allow_pickle=False) as clip:
    future = decode_future(clip, clip["body_pos_w"][:, 0])
    xy_at_t = future[t, 9, :2]       # 预测 t+10
    xy_at_t1 = future[t+1, 8, :2]    # 再次预测 t+10
```

每 20 ms 先读原生参考窗口。点数不足 12 时按 WBC 的做法复制当前运行时，保持本帧摇杆输入，在副本上补齐。主运行时每个控制周期只前进一步。训练将当前姿态和本行 11 个预测点组成 12 点窗口，前 10 个未来点作为默认策略目标，第 11 点用于第 10 点的中心差分。根部线速度、角速度和关节速度都在这一行内求导。支持 `--goal_frames 1` 到 `10`，默认 joint 输入仍是 690 维。sparse5 的关键点和关节辅助监督也使用对应预览。

### 生成、重放和训练

```bash
# 用现有摇杆记录重建前 3 条。省略 --clips 3 可处理全部记录，输出目录必须全新。
python motion_matching/flat.py --replay-from data/mm_flat_50h \
  --motion-format motion_matching --clips 3 --out data/mm_preview_trial
python motion_matching/audit_flat.py --out data/mm_preview_trial

# 或按配置重新采样摇杆
python motion_matching/flat.py --config motion_matching/flat.json \
  --motion-format motion_matching --clips 3 --out data/mm_preview_fresh

# 在 PartyMimic 训练环境中运行，按实际数据目录调整
PYTHONPATH=src python -m partymimic.train --robot t3_27dof \
  --motion_dir data/mm_preview_trial/clips --motion_format motion_matching \
  --goal_frames 10 --log_dir logs/t3_mm_preview
```

重放从原目录的 inputs 和 records 读取摇杆及事件，逐条对比旧 NPZ 的全部五个字段，出现差异会停止。只有当前姿态的旧 NPZ 无法恢复历史预测。已有原始 `windows[T,12,34]` 时，给 `tools/data/t3_mm_stairs_to_npz.py` 加 `--motion-format motion_matching` 可以直接保留预览。简单生成器 `generate.py` 也支持此参数。

训练目录可混放 v1、v2 和普通楼梯片段。加载器打印 MM 与普通片段数量，全部是普通片段时显式选择 motion_matching 训练会报错。训练端将位置单独保存，对完全相同的旋转和关节数据去重。默认按需计算身体姿态，可用 `PM_LAZY_FK=0` 覆盖。50 小时的训练 NPZ 预计从 14.70 GB 降至 7.97 GB，不含 inputs。磁盘节省比例不代表显存节省比例。

`coverage.json` 中的 `mm_xy_revision` 比较相邻两帧对同一目标时刻的 XY 预测，记录超过 0.1 毫米、1 毫米的修正次数和最大修正距离（米）。使用 mixed 时 0.1 毫米量级的差异可能来自舍入。

### 小样本精度对比

```bash
for precision in fp32 mixed; do
  python motion_matching/flat.py --replay-from data/mm_flat_50h --clips 5 \
    --motion-format motion_matching --mm-precision "$precision" \
    --out "data/mm_trial/$precision"
done
python motion_matching/compare_precision.py data/mm_trial/fp32 data/mm_trial/mixed \
  --out data/mm_trial/comparison.json
```

比较工具会同时加载两份样例，适合小批量测试。它先逐项核对当前参考及预览编码，然后用训练加载器还原每帧目标。位置和速度以三维向量差的范数统计，根部姿态用两旋转的夹角，关节按单个关节的绝对误差统计。可重复追加 `--ckpt <可信的 T3 checkpoint>`，用 FP32 驱动 MuJoCo，在同一观测历史下比较两种输入的策略动作与目标关节角。相对 RMS 为误差的二范数除以 FP32 基准的二范数。该测量只反映单步策略差异。

## 实时操控

### T3 平地速度策略

用 `.venv/bin/python motion_matching/play.py --velocity` 启动手动控制，默认加载
`logs/t3_velocity/demo.pt`。加 `--auto` 先看连续启停和转向。也可用 `--ckpt PATH` 指定
带速度分支的 T3 权重。该模式只运行速度策略和 MuJoCo 物理仿真，无需 MM SDK、动作包、动作文件或深度输入。
按键、数据、训练、评估和导出见[平地速度控制](../docs/t3_velocity.md)。

### D435 直控上楼

在仓库根目录运行 `.venv/bin/python motion_matching/play.py --depth --group local --auto`。
「本地」是带平地动作蒸馏的试训版。左侧还可切换已下载的 DLC 组 A 原始动作、B 直推感知 MM、C 同 B 的稠密输入。部署只加载所选策略。
用 `--depth --group A --latest --auto` 打开 A 末轮并在面板里切换 B、C 末轮。窗口标题显示轮次。当前 A/B/C 的 `demo.pt` 取自第 500 轮，可用 `--depth --group B --terrain up10 --speed 1 --drive-seconds 10 --auto` 回放早期示例。
按 G 和 I 分别切换扫描点和右上角深度图，按 V 看速度，直接拨杆可接管。
数据过滤、训练、导出和评测见 [T3_27 深度上楼](../docs/t3_depth.md)。

### 感知 MM 与台阶面板

在仓库根目录运行。若本地缺少感知包，先执行 `bash motion_matching/sync_perception.sh /home/tars/AWE/wbc`。脚本只同步感知 SDK、当前架构的静态库和楼梯包 `mmrs-f6c989aec05aa1f7` 到本地 `motion_matching/lib/mm_perception`，保留普通 MM 环境。面板依赖 Pillow，安装 Noto Sans CJK 后显示中文。

```bash
.venv/bin/python motion_matching/play.py --mm-mode perceptive --terrain up15 --spawn 0 0 0
# 使用可信的策略权重进行物理跟踪
.venv/bin/python motion_matching/play.py --ckpt /path/to/ckpt_246000.pt \
    --motion-format motion_matching --mm-mode perceptive --terrain up15 --seed 42
```

- 左侧切换普通 MM 或感知 MM，切换地形或模式会按面板上的位姿重置机器人、历史、MM 和随机序列。普通模式默认平地，使用原有运行包。感知模式使用 WBC F11 楼梯包和当前时刻的预览。切回普通模式恢复原先的 `--motion-format` 设置。
- `--terrain` 支持平地 `flat`、六级上楼 `up10/up15/up18`、六级下楼 `down15`、四级上下组合 `bridge`（每级 12 cm）。楼梯沿世界 +X，第一处高度变化在 X=1.6 m，宽 3.2 m。按 W 前进。普通 MM 也有实体台阶，但匹配器收不到高度图。
- 调整 X、Y（每次 0.1 m）和朝向（每次 15°）后点“应用并重置”或按 R。高度由根部正下方的地形决定，尽量避开台阶边缘，以免脚穿入相邻台阶。点击“默认”回到原点。随机摇杆可用 F 开关，手动输入可接管。指定相同 seed 并重置可复现同一组随机操作。
- 感知接口使用 WBC 的 `geometry_truth` 路径，按同一组台阶几何构建 200×200、分辨率 4 cm 的分层地形图。参考位置移动 0.5 m 或跟踪偏移的栅格编号变化时刷新。带权重时使用实际机器人 XY 修正地图。没有模拟真实雷达遮挡、噪声和定位延迟。纯参考播放没有物理碰撞。

面板底部的“参考动作”显示与当前 XY 目标同一时刻的橙色半透明机器人，仅在加载策略后可切换。“高程点”显示感知 MM 收到的 200×200 个地形采样点，按高度从青色渐变到黄色，仅在感知模式下可见。两个开关独立，不触发重置。启动时可加 `--show-reference --show-elevation`。

### 键盘与手柄

在仓库根目录运行 `python motion_matching/play.py`。需要 Linux 图形桌面、g++、NumPy、Pillow、MuJoCo 和 GLFW。程序使用和 flat.json 默认配置相同的运行包，以 50 Hz 将实时输入送入 mm_core，并用 MuJoCo 正向运动学显示参考姿态。无需 NPZ、策略权重或机器人连接，不模拟策略跟踪或物理接触。

| 操作 | 键盘 | 标准手柄（Xbox 布局） |
|---|---|---|
| 开关自动随机控制 | F | B |
| 前进、后退、左移、右移 | W、S、A、D | 左摇杆 |
| 加速、慢走 | 按住 Shift、Ctrl 再移动 | 左扳机 LT 加速，左摇杆小幅推动慢走 |
| 左转、右转 | Q、E，可和移动键组合 | 右摇杆左右 |
| 朝指定方向转身 | 方向键，可组合斜向 | 按住右摇杆 R3 并拨向目标方向 |
| 切换角速度和 Face & Go 模式 | Y | Y |
| 切换待机动作 | X | X |
| 锁定停止 | 空格 | A |
| 摇杆回中并松开移动键后恢复 | Enter | Start |

默认从背后跟随。左键拖动进入自由视角，滚轮缩放，C 切换跟随。P 暂停，R 重置动作，Esc 退出。窗口失焦会暂停。普通停步只需松开摇杆，锁定停止需手动恢复。默认模式下 A/D 是侧移，Face & Go 模式下机器人会转向移动方向。

点击左侧底部的「录制视频」或按 `F9` 开始录制，再次操作停止并保存。正常关闭窗口也会保存已录帧。使用 `imageio-ffmpeg` 输出 H.264 MP4，每个仿真步录一帧，按 50 FPS 播放。暂停或窗口失焦时不写帧。视频保留仿真画面和状态文字，隐藏左侧面板，分辨率取开始录制时的视口大小。文件统一保存到用户主目录的 `~/Videos/` 下。

自动检测 GLFW 识别的标准手柄，连接成功后左上角显示 Keyboard + gamepad。多手柄时可加 `--gamepad 0` 按 GLFW 编号指定。用 `--package` 选择其他 MM 运行包。运行 `python motion_matching/test_play.py` 检查按键映射及在线和离线输出的一致性。

### 用训练好的 T3 策略跟踪

在有 PartyMimic 依赖的环境中运行 `python motion_matching/play.py --ckpt /path/to/ckpt_200000.pt --auto`。去掉 `--auto` 可直接手动控制。仅加载可信的 checkpoint 和源码。优先使用权重同目录下的 `source/src`、`source/tools` 和模型资源，缺少快照时使用本仓库。

支持 T3 的 joint 接口和 obs_err=none、xy 两种观测。xy 模式在每个历史帧末尾加入参考骨盆减去仿真骨盆的位置差，按仿真机器人的偏航方向转到局部坐标系并取水平分量，单位为米。使用训练配置构建平地 MuJoCo 场景，按策略动作和训练使用的关节增益做物理仿真，画面显示仿真结果。默认沿用 checkpoint 的 motion_format。普通格式和旧权重会缓冲后续 11 帧（K=10 时额外等待 220 ms）。motion matching 模式每步直接使用本帧预览，可给旧权重加 `--motion-format motion_matching` 测试。此时画面和 XY 叠加都取当前控制步开始时的状态。未开启训练时的域随机化。跌倒后可按 R 重置。

带 checkpoint 播放时，蓝色点和线表示仿真骨盆的全局 XY 位置和轨迹，橙色表示同一时刻的 MM 参考。黄色箭头从实际位置指向目标。右上角以实际位置为中心，+X 向右、+Y 向上，显示最近 3 秒的路径、两点世界坐标（米）及目标减实际的分量和距离（厘米）。主画面保留本轮历史路径，长时间运行会逐步降低路径采样密度。

- **T** 显示或隐藏两条轨迹，隐藏时仍记录。
- **V** 显示或隐藏位置点、箭头和右上角俯视图。
- **R** 重置仿真并清空轨迹。

### 自动模拟摇杆

```bash
python motion_matching/play.py --auto
python motion_matching/play.py --auto --config motion_matching/flat.json --seed 42
```

按 F 或手柄 B 可在运行中开关自动控制。启动时默认随机生成种子并打印到终端，传入 `--seed` 可复现。按 R 重置机器人，自动模式下会从第一组输入重新开始。按 P 或切到其他窗口暂停。手动移动、转向、按下左扳机或锁定停止会退出自动模式，松开后保持手动。锁定停止后需先回中并按 Enter / Start 恢复。

自动模式直接生成摇杆信号，不读取 NPZ。窗口显示当前输入组、时间、动作、左右摇杆和左扳机数值。使用 [flat.json](flat.json) 中的动作权重、速度、转弯和微调参数，默认每 60 秒接续一组新输入，保持位姿连续。每组开头如有需要会切回角速度模式。离线生成每条都会重置姿态，在线连续运行时后续轨迹可能不同。配置中的 clips、workers 不限制播放，命令行 --package 优先于配置中的运行包。

## 随机抽查动作

在仓库根目录运行 `python motion_matching/view.py --data data/mm_flat_50h --count 5`，用浏览器打开终端输出的本机地址（默认 http://127.0.0.1:8086）。需要 NumPy、MuJoCo 和 Viser 1.1，可使用项目虚拟环境。按 Ctrl+C 停止。数据目录需包含本工具生成的 index.json 和 clips。

- 默认暂停。点击播放，或选上一条、下一条和随机重抽。传入 `--seed 42` 可复现抽样顺序。
- 拖动进度条自动暂停，可键入帧号定位。支持逐帧、0.1 至 4 倍速、循环播放和轨迹开关。
- 默认开启「机器人后方跟随」。镜头随骨盆朝向平滑转动，侧移和后退时仍从背后观察。取消勾选后只跟随水平位置，视角方向保持固定。
- 蓝色是机器人左肢，橙色是右肢。鼠标左键旋转，滚轮缩放，右键平移。「重置视角」恢复当前模式的默认机位。
- 显示事件名、输入模式、摇杆、左扳机和 SDK 速度指令。指令与实际运动可能有滞后。播放直接按 NPZ 位姿做 MuJoCo 正向运动学。
- 默认使用原始网格，`--light-mesh` 仅对显示网格做 8 mm 顶点聚类以减少渲染开销，细节可能失真。播放控制在连接同一服务的浏览器之间共享。
## 50 小时平地遥控数据

本次配置见 [flat.json](flat.json)。在仓库根目录运行，下次生成请换一个全新的输出目录。使用 Linux、g++、NumPy 和 h5py，项目环境中可将 python 换成 `uv run --extra data python`。

```bash
python motion_matching/flat.py --config motion_matching/flat.json --out data/mm_flat_v2
python motion_matching/audit_flat.py --out data/mm_flat_v2
```

默认生成 3000 条，每条 60 秒、3000 帧。每条从同一运行包启动姿势独立开始，在水平地面上执行手柄指令。用启发式规则模拟人手操作，未从实测遥控记录拟合。动作来自 SDK 参考窗口当前点，保留自然的躯干起伏和侧倾。无台阶、高程图或物理跟踪仿真。

### 单独补充长时间站立

```bash
python motion_matching/flat.py --config motion_matching/flat.json --standing --out data/standing
python motion_matching/audit_flat.py --out data/standing
python motion_matching/flat.py --replay-from data/standing --out data/standing_replay
```

`--standing` 使用 `flat.json` 中的 `standing` 配置。默认生成 600 条 60 秒的混合精度 MM 预览数据，共 10 小时。普通遥控生成仍用原配置。用 `--clips`、`--workers` 覆盖条数和并行数。

- `approaches` 为预热动作的 lx、ly、rx。按序轮换，随机选择 `move_seconds`、`stick`，回中后等待 `settle_seconds`。预热仅保存到输入文件的 `warmup`，训练片段从静止阶段起算。不同起步动作可能收敛到同一姿势。复现时保留原始生成目录。
- `limits` 限制整段逐帧水平速度（m/s）、偏航速度（rad/s）、下肢 12 关节速度均方根（rad/s）、水平包围盒对角线（m）和偏航跨度（rad）。超限时换一个预热动作重试，达到 `max_attempts` 后报错。审计文件记录各指标峰值和不同 NPZ 内容数量。
- 合并时在一台能读取所有路径的机器上执行以下命令。输入为带 `flat_metadata` 及显式楼梯地形的 MM v2 数据集根目录，输出为新目录。独立保留原数据和检查点。

```bash
python motion_matching/append_standing.py OLD_DATASET data/standing NEW_DATASET
python motion_matching/extend_standing_bins.py OLD_RUN/train/last.pt NEW_DATASET NEW_RUN/stand220k.pt
sha256sum NEW_DATASET/index.json
```

只对可信的、使用平地和地形分池的完整检查点执行第二步。脚本按 50 Hz、一秒一个区间计算，核对旧动作排序和长度，新增文件按名称排在全部原动作之后。新平地区间用原平地池各项均值初始化，并重新归一化平地采样权重，楼梯统计不变。续训使用新检查点、新清单哈希和 `NEW_DATASET/clips`。时长占比不保证等于自适应采样占比。

### 调整配置

| 字段 | 含义 |
|---|---|
| motion_format | 普通格式 ordinary（默认）或逐帧预览 motion_matching。 |
| mm_precision | MM 预览存储精度，mixed（默认）或 fp32，可用 `--mm-precision` 覆盖。 |
| clips、seconds、seed、workers | 条数、单条秒数、种子、并行数。每条由种子和序号决定。试跑可只改 clips 为 10。 |
| events | 随机动作的相对抽取权重，时长占比还取决于动作持续时间。forward 前行，reverse 后退，strafe 横拨，arc_left/right 前进转弯，s_curve 连续反向弯，pivot 原地持续转向，target_turn 定角转身，stop_go 急停急启，change_speed 连续调速，idle 停留。 |
| strafe_start_fraction、strafe_s、strafe_stick、strafe_l2 | 每条额外强制安排左右各一次侧移，先后随机。首段在片长比例阈值后的动作边界开始。两次之间穿插随机动作。缩短片长时须为两次侧移和间隔留足时间。 |
| hold_s、turn_s、idle_s、abrupt_stop_s | 一般动作、原地转向、停留、急停的秒数范围。急停通过快速回中实现。SDK 仍有滤波和步态过渡，短暂停顿可能未完全停稳。 |
| ramp_s、snap_s | 一般推杆和快速拨杆的过渡时间，使用平滑曲线。 |
| correction_s、stick_noise_std | 微调时间间隔和每条随机选择的摇杆噪声标准差。松开的轴保持零位。 |
| speed_profiles | 每档 weight 为抽取权重，stick 为左摇杆幅度，l2 为左扳机开度，均归一化。四档是采样分组，实际速度也取决于运行包、方向和步态。 |
| turn_stick、target_degrees、target_hold_s | 右摇杆三种弯度区间等概率抽取。指定转身时按住 RS 并拨向目标角，方向随机。角度为输入目标，实际转角由运行时决定。 |
| face_and_go_probability | 完成双向侧移后按 Y 键切换 Face & Go 的片段概率。在该模式下后拨可能触发转向后前行。 |
| package | SDK 运行包目录名，更换后需重新核对输入映射。 |

### 数据和校验

训练仅指向 `clips/`。成功生成后根目录有 `index.json` 且 complete 为 true。不要递归混入 `inputs/`。配置快照保存在 `config.json`，可作为下一次 --config。每条记录有 SHA-256 和事件区间 [起帧, 结束帧)，最后一段可能截短。

`inputs/flat_XXXXX.npz` 保存逐帧原始输入 pad（lx、ly、rx、ry、l2、r2、buttons）与 SDK 输出 control（vx、vy、wz、mode、heading、turn_active、turn_remaining）。左右摇杆向右和向上为正。mode 为 0 角速度、1 指定朝向、2 Face & Go。

`coverage.json` 记录全量校验结果。speed_hours 的键为水平速度区间下界（m/s）。用约 0.5 秒窗口计算 pelvis 位移和偏航差，投影到自身朝向。前后行走要求纵向速度幅值大于 0.2 m/s，侧移要求横向大于 0.2 且纵向小于 0.15 m/s。转弯要求前进同时偏航速率超过 0.2 rad/s，原地转身要求平移小于 0.15 m/s 且偏航速率超过 0.3 rad/s。统计可重叠。每个强制侧移段另检查去掉前 0.8 秒后有符号的平均横向速度是否超过 0.15 m/s。急停急启统计要求停前和重启后都曾超过 0.2 m/s，中间降至 0.15 m/s 以下。关节限位按仓库 MJCF 逐帧统计，保留原始参考值。

## 简单随机样本


在仓库根目录执行。需要 Linux、g++（C++17）、NumPy 和 h5py。项目环境可用 `uv run --extra data python` 替换下方的 `python`。无需 GPU、机器人或 Cyber。

```bash
python motion_matching/generate.py --out data/mm_train --clips 100 --seconds 20 --seed 42
python tools/data/t3_h5_to_npz.py --out data/mm_train --verify-only
python motion_matching/test_generate.py
```

训练时把 `--motion_dir` 指向 `data/mm_train/clips`。生成器只写入新目录或空目录，先在同一文件系统的临时目录中生成，全部成功后再发布。每段长度取最接近的整数帧。更换 seed 可生成另一批输入，保持运行包、环境和 seed 相同可复现。默认使用 `mmrp-647c298a051715df`，用 `--help` 查看可选运行包。

每段重置运行时，从启动姿势开始。随机手柄输入以前进为主，包含侧移、后退、转向和停顿。每个输入持续 60 到 200 帧，末段按剩余长度截断。调整分布可修改 generate.py 的 commands 函数。index.json 保存每段输入、帧数、运行包、SDK 版本和校验值。输入是归一化摇杆量，实际速度由运行包决定。

rollout.cpp 每 20 ms 记录 mm_core 的当前点，motion matching 模式同时记录本次预览。generate.py 按 T3 MJCF 名称重排关节，保持相邻四元数符号连续，再调用仓库的 write_clip 写入并回读校验。NPZ 保存 50 Hz 的 pelvis 世界位置（米）、wxyz 四元数、27 个关节角（弧度）和关节名。速度及其他身体位姿由 PartyMimic 计算。输出是运动学参考轨迹，未经过物理仿真或策略跟踪筛选。
