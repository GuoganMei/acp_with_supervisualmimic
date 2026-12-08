# MM 停走 / 转向与 MotionBricks 楼梯训练数据

本次仅准备训练输入和执行加载、仿真检查，不提交 DLC 训练。原始数据及转换结果均在远程
`dsw_4090_7` 上；不修改源文件，也不下载动作到本地。

## 数据来源和适配规则

- MM：`/mnt/data/mgg/project_2026/InstinctLab-local/datasets/mm_landing_turn10_20261203`。
  282 条动作，包含 walk、brake、stand、turn。
- 楼梯：`/mnt/data/RL_WBC_DATA/motion_data/wbc_retarget/UMR_retarget/motionbricks_t3_27dof_stairs_20261126_30fps.h5`。
  原有 2,340 条，排除 9 条 `quality_status=error` 及其 9 条来源质量为 error 的镜像，保留
  2,322 条。warning 与其镜像保留；unchecked 镜像没有因此被宣称通过独立质检。

MM 的 `windows[T,12,34]` 是每个控制时刻的当前姿态及未来预览，布局为 root XYZ、WXYZ 和 27
个关节角。转换使用 `windows[:,0,:]` 作为实际发生的 50 Hz 时间线，不把 12 个点展开为额外帧。
上游生成器和加载端分别位于 InstinctLab 的
`source/instinctlab/instinctlab/tasks/shadowing/pgmt/offline_mm/generate.py`、
`offline_mm/buffer.py` 和 `online_mm/buffer.py`。
在线 runtime 的未来预览可能在下一个控制时刻修订；转换后 PartyMimic 从这条实际时间线构造未来目标，
并不逐窗口复现上游在线预览。源 `stable` 表示停稳，不能当作左右脚接触标签。

楼梯从 30 Hz 转到 50 Hz，位置和关节角线性插值，根四元数使用最短弧 SLERP。
不外推末帧，采样时刻不超过源动作最后一个时间戳。两种来源均按关节名称重排到本仓库 MJCF 顺序。
不改变动作的根位置、地面高度、缩放或朝向，不裁剪关节角。

H5 的 `terrain/box_center`、`box_half_extents` 和 `box_quaternion_wxyz` 转为
`[cx,cy,cz,hx,hy,hz,yaw]`。地形已经位于 `root_trans` 的世界坐标系，不能再应用 source scale、
坐标变换或镜像。所有楼梯 box 均为直立 box；每条 5–7 个，在 PartyMimic 的 16 个上限以内。
场景的 `z=0` 支撑面由现有环境提供。

## 远程输出

```text
/mnt/data/mgg/project_2026/partymimic_data/T3_27/mm_landing_turn10_stairs_20261203_npz_v1/
  clips/
    mm_walk__*.npz, mm_brake__*.npz, mm_stand__*.npz, mm_turn__*.npz
    stairs_up__*.npz, stairs_down__*.npz
    terrain.json
  conversion.json          # 输入签名和 SHA-256、模型及转换器版本
  index.json               # 完整清单、来源和分类、帧数、逐文件 SHA-256
  excluded.json            # 排除的 error 原始动作及镜像
  verification.json       # 全量输出形状、数值、四元数、SHA-256 和地形映射检查
  runtime_verification.json # 实际训练加载器、FK、目标、接触和少量仿真步进检查
```

`terrain.json` 的 key 与 NPZ stem 严格一致，覆盖全部动作；MM 条目为空列表，楼梯条目为真实
box 列表。开启 `--terrain` 时可直接加载，不触发地形推断，也不会因推断移动动作文件。
`index.json` 保留各来源和类别。默认采样仍不设置平地/楼梯比例；训练时可用下面的环境分组开关。

## 平地 / 地形环境各半

训练添加 `--terrain --terrain_flat_split`，并指定此数据集的 `clips/`：前半环境固定采空地形条目，
后半环境固定采非空地形条目。4096 环境即平地、楼梯各 2048 个，异步重置不会改变所属组。
开关要求偶数环境、已有的显式 `terrain.json`，且平地和地形两组都有动作；不触发地形推断。

每组内部继续按 1 秒 bin 抽起点。多样性使用该组出现的特征簇计算簇质量，当前回报 softmax、
历史难度、失败点分布分别在组内归一化后混合。某组没有失败统计时只回退到该组基础分布，
楼梯困难或频繁失败不会占用平地环境。普通重置和 CUDA Graph 的 masked 重置均执行相同分组。
此开关暂不与 `--reset_alloc lp` 或 `--start_alloc lp` 组合。

每个仿真步写入 replay 的两类 transition 数量相同。replay minibatch 仍均匀抽样，策略还会过滤
片尾不足想象长度的起点，因此不承诺每个优化 batch 严格各半。训练 CSV 增加 `flat_env_share`、
两组即时奖励与失败终止占比，以及最近一次策略更新有效起点的 `pi_flat_share`。
平地池包含 walk、brake、stand、turn，不代表纯 walk 获得一半环境。

验证命令（仿真检查只读远程动作数据，不创建训练优化器）：

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_split_sampling.py -v
PM_SPLIT_TEST_MOTION_DIR=/path/to/clips PYTHONPATH=src \
  python -m unittest discover -s tests -p test_split_sampling.py -v
```

已生成并全量回读验证 2,604 条、1,176,704 帧，均为 50 Hz，按帧数/帧率计约 6.537 小时：

| 类别 | 条数 | 小时 |
|---|---:|---:|
| MM brake | 234 | 0.540 |
| MM stand | 12 | 0.034 |
| MM walk | 12 | 0.100 |
| MM turn | 24 | 0.044 |
| stairs_up | 1,270 | 3.289 |
| stairs_down | 1,052 | 2.531 |

其中 282 条使用平地，2,322 条使用原始楼梯几何。楼梯插值后帧数变化，严格时间跨度使用
`(T-1)/fps`；清单同时记录源帧率、源帧数和源/目标时间跨度，避免将重采样误认为增加独立数据。

实际训练加载器已在 CUDA 上加载全部动作：检查 23,436 个采样帧的 FK 及 joint/sparse5 目标，
计算全部 1,176,704 帧的地形相对接触标签，未发现非有限值或关节角超出当前模型限位。
另以 8 个不同动作（四类 MM、上下楼各自的原始与镜像）完成每个环境 10 个控制步的参考 PD 检查，
box 尺寸与位置匹配，状态和奖励均有限。检查报告在 `runtime_verification.json`。

## 重现转换与校验

代码及模型快照在：
`/mnt/data/make/partymimic/adaptations/20261203_mm_landing_stairs_v1/source`。
验证环境在同级 `venv_check`，使用本仓库 `uv.lock` 和 `data` extra（Python 3.12），
以符号链接复用这台 DSW 的离线 wheel 缓存；DLC 正式训练仍单独创建自己的环境。

在远程执行：

```bash
cd /mnt/data/make/partymimic/adaptations/20261203_mm_landing_stairs_v1/source
ADAPT_PY=/mnt/data/make/partymimic/adaptations/20261203_mm_landing_stairs_v1/venv_check/bin/python
DATASET=/mnt/data/mgg/project_2026/partymimic_data/T3_27/mm_landing_turn10_stairs_20261203_npz_v1

"$ADAPT_PY" tools/data/t3_mm_stairs_to_npz.py \
  --mm-dir /mnt/data/mgg/project_2026/InstinctLab-local/datasets/mm_landing_turn10_20261203 \
  --stairs-h5 /mnt/data/RL_WBC_DATA/motion_data/wbc_retarget/UMR_retarget/motionbricks_t3_27dof_stairs_20261126_30fps.h5 \
  --mm-package /mnt/data/mgg/project_2026/InstinctLab-local/online_mm/mmrp-1f61305125736dd4/package.json \
  --out "$DATASET"

"$ADAPT_PY" tools/data/t3_mm_stairs_to_npz.py --out "$DATASET" --verify-only
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 "$ADAPT_PY" tools/data/check_t3_terrain_dataset.py \
  "$DATASET" --device cuda:0 --simulate
```

转换器对输出目录加锁，输入、模型或转换器改变时要求新目录。完成的输出会先校验再复用；
只有完整清单与地形映射写入后才标记 complete。检查不加载策略、不创建优化器，少量参考 PD 步进
只证明数据和地形可进入仿真，不代表已经训练成功或具备稳定跟踪能力。

之后明确要求训练时，使用 `--robot t3_27dof --motion_dir "$DATASET/clips" --terrain`，
仍按 [DLC 启动流程](dlc_training.md) 准备独立训练快照和任务配置。
