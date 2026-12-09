# T3_27dof 接入

PartyMimic 的机器人参数名为 `t3_27dof`。本页说明模型、训练接口、动作数据和评估方式。

## 模型和控制参数

`assets/t3_27dof/` 来自 SuperMimic 的 `mjlab_research/src/mjlab/asset_zoo/robots/t3_27/`。
保留了模型网格、碰撞几何、显式自碰撞 pair、惯量、关节限位、armature、被动阻尼和摩擦。
`partymimic_provenance.json` 记录来源 XML 的 SHA-256 及本地兼容处理。

来源 XML 使用 MuJoCo 3.16 的 `input="pos"` 注记，本地副本移除了这个不兼容 MuJoCo 3.11 的注记，保留已有的 PD gain/bias 参数。
实体构建时移除原有地面、与地面的 pair 和执行器，由 mjlab 的场景和位置执行器接管。
碰撞分组、接触参数和地面接触筛选沿用 SuperMimic 的 T3 适配。

`control_metadata_1102233007.json` 的顺序与 MJCF 不同，所有参数均按关节名称映射后放入 MJCF 顺序。
保留元数据中的 Kp、Kd、力矩上限、默认关节角和 action scale：下肢及腰部 scale=0.5，上肢 scale=1.0。
执行器采用 PartyMimic 的 `BuiltinPositionActuatorCfg`：力矩受限，位置目标允许超出关节限位，不额外裁剪到来源 XML 的 ctrlrange。

跟踪身体集合与 SuperMimic 一致，首项为 `pelvis`，共 14 个身体；质心随机化作用于有质量的 `torso_link`。
地面摩擦范围为 0.5–1.2，编码器偏置范围为 ±0.02 rad。
PartyMimic 的手腕负载、接触奖励、控制延迟等训练选项仍由 PartyMimic recipe 控制。

T3 躯干为固定 link。公共 FK 已支持固定 link 的位姿和速度传播，保留每个 body 最多一个 hinge 的结构约束。
T3 的 hinge anchor 和 reference 均为零，符合当前 FK 的计算约定。
镜像符号根据模型零位姿的实际关节轴计算。
脚部碰撞体的底面距踝关节原点约 4 cm，现有 4.5 cm 接触阈值可作为初始设置。

可用 `PARTYMIMIC_T3_ASSET_DIR` 覆盖资源目录，目录内需包含 XML、控制 JSON 和 meshes。
`PARTYMIMIC_T3_MOTION_DIR` 可以覆盖默认动作路径。

Kp/Kd、armature 与 push 的可选训练配置及对照实验见 [T3 MotorDR](t3_motor_dr.md)。

## SOMA 数据

在 `dsw_4090_7` 上，设置：

```bash
SUPERMIMIC_DIR=/mnt/data/mgg/project_2026/supermimic
DATA_ROOT=/mnt/data/mgg/project_2026/partymimic_data
DATASET_DIR="$DATA_ROOT/T3_27/soma_0.6_npz_v1"
```

本次已在该目录生成 29,145 个片段，共 11,136,602 帧，约 61.87 小时；NPZ 合计 1,633,547,762 字节。
训练直接使用 `$DATASET_DIR/clips`。原始 H5 和 SuperMimic 缓存均保留在原目录，动作数据只保存在远程。
`input_audit.json` 记录 12 类原始数据与缓存的抽样交叉核对，`verification.json` 保存最终目录和实际加载核验结果。

`soma_0.6` 原始 H5 按动作分组，每组包含 `root_trans`、`root_wxyz`、`dof_pos`、`joint_names` 和 `fps`。
`processed_h5_cache` 中对应缓存包含 `root_pos_w`、`root_quat_w`、`joint_pos`、关节名、片段 starts/lengths 和 50 Hz 设置。
两者都足够构建 PartyMimic 参考动作，无需重新重定向，也无需预先存储全部身体的 FK。

转换仅使用 `soma_0.6/` 下的 12 个 H5。优先选择源路径及文件签名一致的完整缓存；旧缓存只有在源文件 SHA-256 一致时才可复用。
每个动作保留原有片段边界，独立输出一个 NPZ，名称包含类别和动作标识摘要，避免不同类别中的同名动作互相覆盖。
转换不会继承 SuperMimic 配置中的类别采样权重，也不做动作筛选或额外的地面高度修改。

每个 NPZ 包含：

| 字段 | 内容 |
|---|---|
| `fps` | `[1]`，50 Hz |
| `joint_pos` | `[T,27]`，弧度，按 MJCF 顺序排列 |
| `body_pos_w` | `[T,1,3]`，pelvis 世界坐标，米 |
| `body_quat_w` | `[T,1,4]`，pelvis 世界旋转，wxyz |
| `joint_names` | 27 个关节名，便于核对 |

其他身体的位姿和速度在 PartyMimic 中计算。
加载已经是 50 Hz 的动作时直接保留帧，避免浮点重采样导致部分长度的动作丢掉末帧。

持久化目录中 `clips/` 是训练输入；`index.json` 是完整数据清单，包含帧数、来源、名称和逐文件 SHA-256；`sources/` 保存各类别的转换记录及关节角范围。
只有整个转换成功才会写入 `complete: true` 的总清单。
转换器逐文件回读验证形状、有限值和四元数，对已完成的类别校验输出后复用。
转换过程使用目录级文件锁；重启时清理已中断写入的临时文件。
输入或转换配置变化时应使用新的输出目录。

首次转换命令如下。此命令只用于准备数据，不需要放进训练启动脚本：

```bash
uv sync --extra data
uv run python tools/data/t3_h5_to_npz.py \
  --source-dir "$SUPERMIMIC_DIR/data/motions/T3_27/soma_0.6" \
  --cache-dir "$SUPERMIMIC_DIR/data/motions/processed_h5_cache" \
  --out "$DATASET_DIR"
```

可单独校验已生成数据：

```bash
uv run python tools/data/t3_h5_to_npz.py --out "$DATASET_DIR" --verify-only
```

## 后续远程训练

MM 停走/转向与带显式地形的 MotionBricks 楼梯混合数据，见 [数据适配说明](t3_mm_stairs.md)。

从本地 agent 提交 DLC 任务的完整流程、默认配置和续训方法见 [DLC 启动训练文档](dlc_training.md)。

将适配后的 PartyMimic 代码和模型同步到远程、准备好本仓库依赖后，直接读取已生成的 `clips/`：

```bash
export PARTYMIMIC_T3_MOTION_DIR="$DATASET_DIR/clips"
PM_LAZY_FK=1 bash scripts/train.sh logs/t3_27dof_soma06_s0 \
  --robot t3_27dof --seed 0
```

`PM_LAZY_FK=1` 让大动作库按需计算身体状态，适用于显存较紧张的单卡环境。
可先用较少环境和少量动作进行训练联调，再扩展到全量数据。
本地适配不会自动安装或更换远程训练环境，也不会将远程动作数据复制到本地。

导出使用通用路径：

```bash
mkdir -p deploy
uv run python tools/export_deploy_onnx.py logs/t3_27dof_soma06_s0/last.pt deploy/t3_27dof.onnx
```

外部 EGalahad/sim2real 的机器人注册和真机通信还需单独接入；现有 `scripts/eval.sh` 依赖该外部注册。

### 跟踪精度评估

当前 SOMA NPZ 目录用于全量训练，没有预留测试划分。README 的 G1/RP1 测试集不能直接用于 T3。
可将远程 `T3_27/lafan1/` 的 H5 用 `tools/data/t3_h5_to_npz.py` 转到独立目录，作为外部来源测试；
转换前核对关节顺序、帧率、来源标识及与训练集的重叠。2026-11-27 转换得到 60 段、639,371 帧，
约 3.55 小时，训练清单与该集合没有相同的来源标识或 NPZ SHA-256；此检查不等于逐姿态近重复去重。
原 SOMA 目录中抽取的动作只能称为训练集对照，不能事后标为 held-out。

`tools/eval_tracking.py` 支持将不同输入接口的 checkpoint 在同一动作集上依次评估：

```bash
PYTHONPATH=src PM_LAZY_FK=0 uv run python tools/eval_tracking.py \
  /path/to/joint/train/ckpt_012000.pt /path/to/sparse5/train/ckpt_012000.pt \
  --motion_dir /path/to/t3_lafan1_npz/clips --worlds 128 --group 1024 \
  --out /path/to/results/lafan1_tracking.json
```

每个完整动作从首帧运行一次，关闭噪声、随机化、推力和负载。输出包含逐动作结果、完成率、播放进度、
14 个跟踪身体的位置 MPJPE/RMSE、身体旋转误差、腕/踝位置误差、关节角 MAE 和全局漂移。
局部身体误差按训练 reward 对齐参考的 XY 与 yaw，保留参考高度；全局身体和根位置误差不做此对齐。
误差按终止前有效控制帧加权，包含终止步；必须同时阅读完成率，并区分 `all_alive_steps` 和
`completed_clips_only`，避免把提前终止造成的短轨迹误判为更高精度。`--max_clips` 仅用于 smoke 检查。
动作库过大时降低 `--group` 并使用 `PM_LAZY_FK=1`。

评估额外输出最后 `--tail_frames` 个参考控制步的 `tail_metrics`（默认 10 步，即 0.2 秒）、
最后一个有效步的 `last_alive_metrics` 和全程的峰值误差。提前终止且未进入末段时，末段样本数为零，
`tail_metrics` 为 `null`，不会把缺失的末段误报为零误差。
`completion_rate` 要求完整播放且未触发训练终止；时间上限导致的提前截断不算完成。
`tracking_success_rate` 还要求每个有效步的身体 MPJPE、关节 MAE 和全局根位置误差都达标，默认阈值分别为
100 mm、10° 和 300 mm，可用 `--max_body_error_mm`、`--max_joint_error_deg` 和
`--max_root_error_mm` 修改。这些阈值是可配置的诊断口径，不是论文的统一成功标准；JSON 保存实际阈值。
训练终止仍检查根部高度和倾斜，因此未触发终止或播放完成本身都不代表跟踪达标。

### 片尾参考目标

未来目标超过片段边界时保持该片段最后的位姿，不能跨入下一个片段。joint 接口的目标速度按这段
冻结后的位置/旋转序列取中央差分：真实最后一帧使用原单边速度的 1/2，越界补帧的根线速度、根角速度和
关节速度均为零。片段内部的目标与 sparse5 位姿接口保持原有计算方式；状态、奖励及重置使用的真实
参考速度不修改。这样 `MotionLib.goal` 与部署 ONNX 从钳制原始窗口计算的目标一致，导出检查也覆盖片尾
和短于目标窗口的片段。

2026-12-09 对照了 [Uni-SuperMimic 的动作实现](https://github.com/Motphys/Uni-SuperMimic/blob/main/tasks/src/unisupermimic_g1/motion.py)
和 [终止实现](https://github.com/Motphys/Uni-SuperMimic/blob/main/tasks/src/unisupermimic_g1/mdp.py)：
该版本同样钳制未来帧并复用末帧速度，硬终止同样只检查高度和倾斜。本地修复是在保留片段边界和训练终止
口径的基础上补齐目标序列的一致性，没有迁入其 G1 配置或训练流程。
已有 checkpoint 可直接加载，但 joint 接口片尾输入会发生变化，比较新旧结果时应注明此修复；
合成数据和接口回归不能替代原 checkpoint、原动作的片尾复测。

## 验证

```bash
uv run --extra data python -m unittest discover -s tests -v
```

测试覆盖 T3 的 Torch FK 与 MuJoCo 位姿/速度、末端 Jacobian 梯度、左右镜像、实体关节顺序、执行器参数、joint/kp/sparse5 输入及世界模型反传。
转换器测试覆盖关节重排、帧数和类别隔离、缓存版本筛选、重复运行、损坏输出、非法片段边界和四元数。
G1mj/RP1 的 FK 回归检查使用可用的模型资源，未下载 RP1 时跳过对应检查。

另用合成动作和小型随机策略完成三种参考输入的实际 ONNX 导出，并用 ONNX Runtime 对比 PyTorch 输出；这只验证接口和导出一致性，不代表训练效果。

在本地 CPU 上也完成了 MuJoCo-Warp 的实际步进检查，开启手腕负载与控制延迟后状态保持有限；FK 可被 `torch.compile(fullgraph=True)` 捕获。
远程使用已有 SuperMimic 环境完成 NPZ、FK、观测和参考目标的加载检查。正式训练仍应使用本仓库锁定的依赖环境。
对照渲染时移除原模型内的地面及其接触 pair，再添加渲染器地面，避免 T3 的地面名称冲突；T3、G1mj 和 RP1 的双机器人渲染 XML 均通过编译检查。
