# T3_27 ACP 纯 XY 目标

用 PartyMimic 训练，保留原速度版。训练参数 `--acp_command` 只能指定一次，选 `goal_xy` 或 `velocity`。省略时与旧权重一样使用三轴速度。两者禁止交叉加载。同一批次只使用一种指令。

## 发版默认数据

发版以 DLC 48975 为准。一阶段使用 48830 的完整 mixed1h 五类库，训练 16,000 轮。二阶段从本次一阶段的 last.pt 接续训练 10,000 轮，使用 reference 监督。两阶段均使用 Goal XY、地形终点、32 维 latent 和平地接触计划。原始任务名与父权重校验值见默认配置的 `release` 字段。

二阶段和原有第三阶段使用[筛选后的五类库](../configs/acp/goal_xy_defaults.json)。按每个目标的 `submit_frame` 读取根位置和偏航，保留左右各 60° 以内的目标。按 `goal_id` 切除不合格动作，不跨缺口拼接，去掉孤立的纯等待段。平地剩 280 个目标、60 段、167,959 帧。翻箱、上楼、下楼和坐椅的参考动作不变。全库 2,452 段，1,297,558 帧。目录名中的 noplan 只标识数据来源，发版仍启用平地接触计划和奖励。

使用下列命令生成新的三阶段发版脚本并预览。历史 G/H 组继续绑定各自原始数据。

```bash
run="$(date +%Y%m%d_%H%M%S)_pm_t3_acp_xy123_f60_4090x1_s0"
python3 scripts/dlc/prepare_acp_xy_sweep.py --release-run "$run"
bash "tmp/dlc/$run/train.sh" --dry-run
```

## 历史数据构建

从项目根目录执行以下命令，用原始 10 小时平地库和已校验的四任务库生成独立数据集。输出目录必须是新目录。

```bash
PYTHONPATH=src .venv/bin/python scripts/build_acp_goal_xy.py \
  /home/tars/AWE/perceptive_locomotion_mm_tracker/tars_bfm/data/T3_27/mm_goal_xy_10h_20261221_v2 \
  tmp/acp/four_stage1/data /path/to/new/data
```

- 四任务中间库共 2,480,939 帧。平地 600 条（含 30 条静止），翻箱 152 条，坐椅 1 条，上台阶 1,203 条。清单记录两个源清单和每条源文件的 SHA256。数据版本见[默认配置](../configs/acp/goal_xy_defaults.json)。
- 50 Hz 平地使用 SDK 给出的世界坐标 `goal_xy`，单位米。用 `goal_valid` 区分空闲帧，空闲帧以本帧参考根位置为停留点。有效目标共 1,617,660 帧。去掉速度上限、到达类型、目标 ID 和速度指令。
- 地形按[论文附录表 S4](https://arxiv.org/html/2610.31608v1)从本片段未来 25～75 帧均匀抽取根 XY，截断到片尾。用 seed 和片段名固定每帧抽样，训练、回放和单片段 Play 一致。片尾目标组将所有地形的目标固定到每段最后一帧的根 XY。
- 用目标减实际根位置，转入当前机体偏航坐标系，再除以距离和半径中的较大者。参考跟踪半径 0.3 m，自主到达半径 0.5 m。实际运动与世界模型想象使用各自的根状态。输入不含目标偏航和速度。
- 一阶段 L 的参考编码器仅用特权模仿信息，接触编码器输入 962 维，Decoder 输入 902 维。二阶段 D 用全身模仿奖励、只用接触策略，Planner 特征和回放 624 维。各阶段参考 Critic 增加二维目标。后两阶段关闭原手柄速度追踪损失，保留对参考运动本身的模仿。
- 三阶段沿用发版课程和双 Critic。四类参考池与三类程序地形的回放编号互不重叠。程序目标只给 XY，取消到达时的朝向要求，保留高度、站稳、向目标运动及实际速度上限。程序地形不生成新椅子。

此前的 Stage 1 双编码器库还包含 1036 段下楼，合计 2992 段、2,929,599 帧。固定索引为 `f7cc607246ef60cc016f60336c591746dd67ce93d8f48f675f67d7170c1be906`。复建时在四任务中间库上追加审核通过的下楼轨迹。

```bash
PYTHONPATH=src python -m tools.data.acp_add_descents /path/to/four/data \
  /mnt/data/mgg/project_2026/partymimic_data/T3_27/mm_landing_turn10_stairs_20261203_npz_v1 \
  /path/to/new/updown/data assets/t3_27dof/t3_27.xml
```

### 坐椅默认动作

新建四任务 XY 库时，坐椅使用已审核的 [quick_turn_v2](../assets/motions/t3_27dof/acp_chair/quick_turn_v2/audit.json)。只收录一条 `sit_walk_turn`。T3_27 从距椅面中心 4.11 米处面向椅子站立，起步走近、转身、坐下并保持两秒。全长 525 帧，50 Hz。第 314 帧起完整保留原地坐下的 111 帧，原始座面支撑标签从第 392 帧开始，帧号从零计。六个盒体的位置、形状及座高 0.382 米沿用原场景。快转身由盲 MM 离线生成，XY 训练和部署均不读取 MM 控制记录。

原实验 47947 和 47967 使用原地坐下的 `sit_chair`，共 2,480,525 帧。重建时给构建命令追加 `--chair stationary`，训练脚本使用 [原版存档](../configs/dlc/archive/goal_xy_stationary/)。两种坐椅参考在训练库中互斥，保持原有采样比例。四任务 4096 环境分别分配给平地 2048、翻箱 684、上台阶 684、坐椅 680。

## 训练

2026-12-22 的完整三阶段对照见[Goal XY 九组实验](t3_acp_xy_sweep.md)。下文保留之前两阶段运行的记录。

`configs/dlc/t3_acp_stage{1,2,3}_goal_xy.sh` 分别对应 L、D、第三阶段发版。历史 48046 的脚本和哈希见[快转身四任务存档](../configs/acp/goal_xy_final_sit_v2.json)。DLC 单卡提交步骤见 [DLC 指南](dlc_training.md)。本次一二阶段串行使用一个 4090 任务，4096 环境，seed 0。任务目录包含以下内容。

- `train.sh` 复制自 `configs/dlc/t3_acp_goal_xy_chain.sh`。
- `stage1/train.sh` 和 `stage2/train.sh` 各复制对应的 Goal 脚本。
- `data/` 存放二阶段四任务库，`source/` 是共享代码快照。当时的一阶段读取 48220 的五类地形库，也可用 `ACP_STAGE1_GOAL_DATA` 指向相同哈希的 clips 目录。旧一阶段存档继续使用原四任务库。
- 每段独立记录 `stdout.log`、`preflight.json`、`train/` 和 `exit_code`。Stage 1 正常退出后才计算 `last.pt` 的 SHA256。Stage 2 校验父级为 16,000 轮 Goal 权重并训练 10,000 轮，Planner 观测和奖励的接管起点为 1,000 和 2,500，过渡各 5,000 轮。
- 单独运行后续阶段时设置 `ACP_GOAL_DATA`（clips 路径）、`ACP_GOAL_PARENT`、`ACP_INIT_SHA256`。Stage 3 要求父级 Planner 已训练且完成接管。本次不提交第三阶段。

## 第一阶段单 Tracker 对照

[配对评测和逐片段记录](../reports/acp_goal_xy/single_updown/README.md)包含单 Tracker 基线、未来监督和下文双策略的结果。[坐椅诊断](../reports/acp_goal_xy/single_updown/chair.md)另列二阶段各数据版本的差别。

两组均使用 T3_27、PartyMimic、1 张 RTX 4090、4096 环境、seed 0、16000 轮，从头训练。只运行第一阶段。两组保留 L 的全身模仿和表面支撑奖励、逐回合课程、平地真实 XY 与地形片尾 XY。原有双编码器脚本和权重继续使用原入口。

| 组别 | 训练脚本 | 训练时的额外监督 |
|---|---|---|
| [base · 48220](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261221_225737_pm_t3_acp_stage1_single_xy_updown_4090x1_16k_s0&page=1&pageSize=20) | [单 Tracker](../configs/dlc/t3_acp_stage1_goal_xy_single.sh) | 无 |
| [future · 48221](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261221_230521_pm_t3_acp_stage1_single_xy_updown_future_4090x1_16k_s0&page=1&pageSize=20) | [单 Tracker 加运动预测](../configs/dlc/t3_acp_stage1_goal_xy_single_future.sh) | `--acp_future_weight 0.1` |

两个任务都在 `/mnt/data/make/partymimic/jobs/<任务名>/train/` 存放日志和权重。用任务根目录的 `train.sh`、`source.tar.gz` 及 `data/index.json` 复现该组。Play 标题显示 Single / Base 或 Single / Future。楼梯面板上 `↑5` 选择五级上楼，`↓5` 选择五级下楼，踏高按钮沿用当前方向。

按照 [ACP 附录网络结构及表 S4](https://arxiv.org/html/2610.31608v1)，策略采用 512、256、128 三层 ELU MLP。每次输入 5 帧本体历史（5 × 87）、9 × 7 高程、9 个未来接触点的局部 XYZ 和二维目标，共 527 维，输出 27 个关节控制量。所有环境都用接触提示。第一阶段仍需参考接触计划，Critic 与奖励可访问参考运动。这里按 T3 自由度及项目 XY 接口调整了论文维度。

future 从最后一个 128 维隐藏层线性预测 100、200 ms 后的骨盆位移、姿态、局部线速度和角速度，以及全身 27 维关节角和角速度。标签取自回放起点对应的 10 帧 Critic 参考，按片段边界截断。预测损失采用 Smooth L1，单独回传到预测器和隐藏层，输入及标签停止梯度。奖励和动作输出层保持原样。训练日志增加 `future_loss`、`future_q_rmse`（rad）及 `future_qd_rmse`（rad/s），它们衡量预测误差，实际运动跟踪误差另用 MuJoCo 评测。两个实验的 `pi` 权重形状相同，预测头单独保存在 `acp_future` 字段。

在含快转身坐椅的库上，用 [下楼数据构建工具](../tools/data/acp_add_descents.py) 从远程 `mm_landing_turn10_stairs_20261203_npz_v1` 添加真实下楼动作。沿用上楼的通道和足底 FK 检查，增加下楼朝向、落差、下层地面支撑检查。只在检查时反向遍历，保留源文件时序和几何。共 600 条平地、152 条翻箱、1203 条上楼、1036 条下楼、1 条快转身坐椅，合计 2929599 帧。2048 个平地环境、684 个翻箱环境、684 个楼梯环境、680 个坐椅环境。上楼和下楼在楼梯池内按片段均匀抽取，方向数量随重置变化。

以下命令支持按相同轮次配对回放。省略 `--iteration 1000` 时取最新存档。用 `--terrain stairs` 查看上楼，`--terrain stairs_down` 查看下楼。也支持 `flat`、`box58` 和 `sit`。

```bash
bash scripts/play_acp.sh --goal-stage 1 --single base --iteration 1000 --terrain stairs_down
bash scripts/play_acp.sh --goal-stage 1 --single future --iteration 1000 --terrain stairs_down
```

#### 在 Play 查看未来姿态

左侧控制面板的「仿真高程图」下方有「未来姿态预测」，默认关闭。点击总开关或按 `P` 同时显示两帧，再点击关闭。蓝色 `+0.1 s` 和粉色 `+0.2 s` 按钮可以分别切换，对应快捷键 `4` 和 `5`。按 `G` 隐藏橙色参考动作，按空格暂停，用 `.` 单步。左上角同步显示预测的根线速度大小和关节角速度均方根。启动时也可加 `--show-prediction`，此选项要求存档有预测头。

两帧都是从画面中机器人当前的观测历史、高程、接触计划和 XY 目标计算，以仿真当前根位置和偏航映射回世界系。可视化使用独立的 MuJoCo 数据，不推进物理或控制历史。预测的监督信号是未来参考姿态，实际执行结果可能与预测不同。

48221 提交时只在训练结束的 `last.pt` 中保存预测头。此任务中间轮次可以正常 Play，面板会提示缺少预测权重。第 16000 轮通过下列命令播放时，脚本会自动下载并校验同目录的 `last.pt`。Play 仅在轮次相同、全部策略张量一致时载入其预测头。使用当前代码新训练的 future 组每份中间存档都含预测头。没有该辅助任务的策略沿用旧面板。

```bash
bash scripts/play_acp.sh --goal-stage 1 --single future --iteration 16000 --terrain stairs --show-prediction
```

用下文的配对评测脚本比较同一轮次。数据中含下楼时额外等距抽取 14 段，单独记为 `stairs_down`。下楼要求从顶层出发，沿梯面直行，在至少两个中间踏面上有足底受力，最后 20 帧到达下方平地并站稳，其中至少 10 帧有足底支撑。平地同时记录分部位关节角 RMSE、平均姿态误差、关节活动幅度误差、步频与足滑。用平均姿态和活动幅度辅助判断动作风格，降低纯时间对齐误差对结论的影响。

## 第一阶段双策略 DAgger 对照

两组从头联合训练参考教师和接触学生。以 48220 的单 Tracker 为基础，两套策略分别用独立的 1024、512、256 三层 ELU MLP 直接输出 27 维关节动作。训练配置与哈希见[实验记录](../configs/acp/stage1_dagger.json)，实现见 [dagger.py](../src/partymimic/acp/dagger.py)。

| DLC | 教师 | 学生 | 训练入口 |
|---|---|---|---|
| [48269](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_000627_pm_t3_acp_stage1_dagger_only_direct1024_xy_4090x1_16k_s0&page=1&pageSize=20) | PartyMimic MBRL | 仅 DAgger | [only](../configs/dlc/t3_acp_stage1_goal_xy_dagger_only.sh) |
| [48270](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_000627_pm_t3_acp_stage1_dagger_rl_direct1024_xy_4090x1_16k_s0&page=1&pageSize=20) | PartyMimic MBRL | DAgger + PartyMimic MBRL | [rl](../configs/dlc/t3_acp_stage1_goal_xy_dagger_rl.sh) |

教师输入为 435 维本体历史、630 维相对当前实际根位姿的参考运动和 2 维目标 XY，共 1067 维。参考帧偏移从 0 到 45，间隔 5 帧，在片尾截断。学生使用 435 维历史、63 维高程、27 维接触计划和 2 维 XY，共 527 维。两套策略的归一化统计、参数和梯度裁剪各自独立，无编码器、解码器、共享 latent 或未来运动预测头。

每组单卡 4090、4096 环境、16000 轮、seed 0、学习率 0.0002、想象长度 32。每四个环境按两个教师、两个学生分配，各有一个课程槽位。每套策略有 1024 个平地、342 个翻箱、342 个上下楼和 340 个坐椅环境。世界模型读取全部物理样本。价值网络用额外一维区分教师和学生，此标记只进入 Critic。

采集时用当前教师查询学生真实动作前的历史、状态、参考时刻和 XY，将动作截断到 ±20 后再存为标签。动作探索噪声在打标后加入。回放仅存学生实际访问的状态，保留最近 64 个采集步，共 131072 条。学生用当前归一化统计重算动作，对 27 维动作使用 Smooth L1，β 为 0.5。每轮抽 2048 条，分两批计算，蒸馏损失系数为 0.1。若教师、学生的平均可微想象回报分别为 Jt、Js，蒸馏均值为 D，纯蒸馏组总损失为 `-0.5 Jt + 0.5 × 32 × 0.1 D`，混合组再减 `0.5 Js`。蒸馏标签停止梯度，纯蒸馏学生不接收回报梯度。两组均沿用 PartyMimic 的世界模型和回报计算。两组教师分别在线学习，比较结果会包含各自采集分布和教师演化的影响。

```bash
bash scripts/play_acp.sh --goal-stage 1 --single dagger-only --terrain flat
bash scripts/play_acp.sh --goal-stage 1 --single dagger-rl --terrain box58 --acp-encoder reference
```

默认运行接触学生。用 Tab 或点击面板的策略行切换参考教师，当前姿态、动作历史和时间不重置。可在 `--terrain` 前加 `--iteration 1000` 固定轮次。推理存档将学生保存到 `pi`，教师保存到 `acp_teacher`。移除教师字段后学生仍能运行。第一阶段学生依赖参考接触计划，不具备二阶段自由规划能力。`last.pt` 另含 `pi_live` 和优化器，续训重新预热回放。双策略属于单独的一阶段实验，不替换旧版双编码器或二阶段父权重。

同轮评估用 `scripts/eval_acp_goal_xy.py CKPT --clips CLIPS --policy contact --output student.json`，教师用 `--policy reference --output teacher.json`。每份报告取 `native` 的 77 个样本，片尾组的 `common_final` 是同一次回放。两组之间用相同轮次的学生对比，在组内另看教师到学生的差距。训练日志的 `dagger_action_rmse` 是学生与本组在线教师的动作误差，不能替代闭环任务通过率。

完整翻箱复核可加 `--all-boxes`。该开关将 32 段翻箱扩展到全部 152 段，保留原来的平地、楼梯和坐椅片段，共 197 段。用 `scripts/compare_acp_stage1_xy.py left.json right.json` 配对前须在两侧使用相同选项及 CPU 推理环境。跨机器复核时可在启动 Python 前同时设定 `ATEN_CPU_CAPABILITY=avx2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2`。在 48220、48221 的末轮复核中，默认 AVX512 与 AVX2 在 4 段翻箱上的成败判定不同，详见[完整记录](../reports/acp_goal_xy/single_updown/all_boxes.json)。

## Play

```bash
bash scripts/play_acp.sh --goal-stage 1 --terrain flat
bash scripts/play_acp.sh --goal-stage 2 --terrain mixed --acp-goal-input mouse
```

第一阶段默认显示当前帧的录制目标。历史 L 双编码器的参考分支只显示这个点。DAgger 的参考教师与接触学生都使用该点，可用 M 进入手动目标模式。绿色标记和左上角给出世界位置、距离，画面边缘箭头指向视野外目标。第二阶段默认自主，使用预测接触，无需参考文件或 MM。加 `--paired` 可用配对场景。

`--terrain sit` 默认选择快转身。配对回放允许用 `[` 和 `]` 切换，或用 `--clip sit_chair` 查看旧版原地坐下。自由模式仅设置起点、初始朝向和椅子位置，手柄或鼠标控制目标点，执行动作由策略决定。用 `--sit-v2` 选择片尾 XY 的快转身训练任务，`--final` 仍选择原片尾 XY 任务。

```bash
PYTHONPATH=src:motion_matching:. .venv/bin/python scripts/preview_acp_chair.py
bash scripts/play_acp.sh --goal-stage 1 --sit-v2 --terrain sit
bash scripts/play_acp.sh --goal-stage 2 --sit-v2 --terrain sit --acp-goal-input mouse
bash scripts/play_acp.sh --goal-stage 1 --final --terrain sit --clip sit_chair
```

第一条命令只预览参考动作，按 C 跳至转身前，斜线键切换慢放。

按 M 或点面板切换摇杆和鼠标，配对模式另有录制目标选项。左摇杆或 WASD 沿当前机体前后左右移动目标点，松开后目标保持世界位置。鼠标模式左击地面或地形选点，T 把手动目标收回到当前位置，R 重置，B 切换地形。用 `--ckpt` 可指定本地权重。

## 片尾目标对照组

只在纯 XY 训练中加 `--acp_terrain_goal final`。翻箱、上台阶、坐椅的每个参考帧都使用同一条片段最后一帧的世界根 XY，包含从中间重置的轨迹。每一步根据当前实际或想象根状态重新计算机体相对指令。平地、自动导航、速度版不受影响。省略参数或使用 `lookahead` 时仍按 25～75 帧采样，包括没有该字段的旧权重。

独立使用 `t3_acp_stage1_goal_xy_final.sh` 和 `t3_acp_stage2_goal_xy_final.sh`，由同一个串行入口调用。新组第一阶段独立从头训练，第二阶段必须使用本组第一阶段的完整权重。训练和配对 Play 读取同一字段。手动和自由 Play 的目标仍由用户控制。

```bash
bash scripts/play_acp.sh --goal-stage 1 --final --terrain box58
bash scripts/play_acp.sh --goal-stage 2 --final --paired --terrain stairs
bash scripts/play_acp.sh --goal-stage 2 --final --terrain mixed
```

去掉 `--final` 可查看原组。配对 Play 左上角标记当前目标来源。对比两组自主策略时使用相同的手动目标，配对跟踪才使用各组的训练目标。

### 同轮次复核

`--iteration` 可指定已保存的轮次。该轮尚未生成时会报错，不会偷偷播放其他轮次。两组均可省略该参数以播放最新权重。

```bash
bash scripts/play_acp.sh --goal-stage 1 --iteration 4000 --terrain stairs
bash scripts/play_acp.sh --goal-stage 1 --final --iteration 4000 --terrain stairs
bash scripts/play_acp.sh --goal-stage 2 --final --iteration 8000 --paired --terrain sit
```

用 `PYTHONPATH=src:motion_matching:. .venv/bin/python scripts/eval_acp_goal_xy.py CKPT --clips 目录 --output 结果.json` 复核配对场景。以 `--free` 代替 `--clips 目录` 可复核第二阶段的自主场景。

- `native` 从参考首帧的姿态和速度开始，使用各自的训练目标。第一阶段用参考接触，第二阶段每步使用预测接触。固定 32 条翻箱和 14 条上台阶，使用项目原有评测片段。坐椅使用传入数据集实际收录的那条示范。比较同一坐椅动作时给两个模型传入相同的 `--clips`。平地按名称排序后等距选 16 条运动片段，各测前 10 秒。
- `common_final` 给两组完全相同的片尾世界 XY，起点、参考接触来源和 0.3 米缩放半径与配对场景一致。片尾组的 native 已经是相同输入，直接复用分数。
- `free` 使用 Play 的自由场景，站立出发，只给固定的世界目标，缩放半径为 0.5 米。每条测试 15 秒，平地和箱子各 5 个目标，台阶逐厘米测试 10～20 厘米，另测从正面走近椅子的任务。这里不提供路径、朝向、参考接触或动作。
- 完成翻箱要求从前方越过箱面、全程未绕行并在对侧落稳。上台阶要求最后 20 帧站在顶层。坐椅要求最后 20 帧至少 10 帧骨盆受座面支撑。自主平地要求最后 20 帧距目标小于 0.5 米。各项均要求未跌倒且最后 20 帧直立。到达误差、关节误差、足滑单独报告。配对测试来自训练数据，不能替代自主测试。
