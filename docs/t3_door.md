# T3_27 行走和推门

V9 使用 [V5 的训练配置](../configs/dlc/t3_depth_box58_v5.sh)，通过 [独立入口](../configs/dlc/t3_depth_door.sh) 开启 `--passive_door`。平地和推门各 2048 个环境。保持深度分支三轴连续速度、48×32 D435、3–4 帧延迟、50 Hz 控制和 16,000 次策略更新。手柄部署不依赖 MM，不输入门状态或地形类型。

## 数据

原始 motion.npz 的 SHA-256 为 `46b4b819af790097224d41570fb2dd8f09e52c5ecda8da24b179ef097219a162`。531 帧，50 Hz，根姿态按 wxyz 存储。door_pos_w 表示门板中心，door_hinge_pos_w 表示铰链。door_raw_* 是 1 kHz 采样。演示用轨迹驱动骨盆和双腿，不能据此认定自由基座能稳定通过。

在仓库根目录准备 V5 使用的 V2 数据目录、原始文件和一个未使用的输出目录，执行

```bash
PYTHONPATH=src:motion_matching:tools/data:. .venv/bin/python motion_matching/door_data.py "$V2_DATA" "$MOTION_NPZ" "$OUT"
```

保留 640 条固定未来平地动作。用盲 MM 生成接近与离开动作，匹配双方脚位、速度和关节角，在门的世界坐标系内做 27 帧过渡。修正手部网格与训练胶囊之间的接触差异。动作库按帧保存真实 MM 指令，技能阶段延用进入时的直行指令。排除重复、接缝跳变、过度穿透、接触不匹配和前进不足的样本。首批 280 条候选通过 195 条，速度 0.45–1.15 m/s。训练前将生成目录作为独立任务的 data 目录，核对 index.json 哈希。数据变动后必须更新训练副本中的校验值。

## 被动铰链

场景以 (2.24, 0.50, 0.01) m 为铰链原点，向 +Z 旋转。门板厚 3 cm、宽 1 m、高 2 m，门板重 6 kg，横杆重 0.4 kg。铰链限位 0–1.70 rad，弹簧刚度 1.1 N·m/rad，阻尼 2.4 N·m·s/rad，摩擦力矩 0.01 N·m。重置用当前参考帧的角度和角速度，之后完全由接触与被动关节动力学驱动。平地环境将门移至 500 m 外。

MuJoCo 以胶囊模拟横杆，D435 和 TerrainProbe 用随门转动的包围盒近似横杆。延迟采样时使用曝光当时的门板和横杆位姿。世界模型和 critic 使用 216 维探针以及门角、开门角速度。世界模型在被动弹簧阻尼预测上学习接触造成的角速度变化，监督来自同一回合连续仿真帧。策略推演使用预测门状态，不读取未来的参考门角。奖励沿用 V5。

## 验证和查看

```bash
PYTHONPATH=src:motion_matching:tools/data:. PM_DOOR_TEST_DIR="$OUT/clips" .venv/bin/python -m unittest tests.test_passive_door
bash scripts/play_door.sh
```

Play 拉取当前任务最新的已保存权重，默认手动控制。可按 F 切换 0.65 m/s 演示，或在面板上切换平地和推门。真机使用前需独立验证安全性。受控参考回放只能核验接触和回闭，评估策略需从关门状态起步，检查主动伸手、开门角度、骨盆穿越、继续走出和是否摔倒。
