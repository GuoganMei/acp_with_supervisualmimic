# T3_27 站立、走近、转身、坐下

[校正后的动作回放](aligned.mp4) · [50 Hz 骨架动作](aligned/sit_walk_turn.npz) · [椅子几何](aligned/terrain.json) · [逐帧检查](aligned_audit.json)

该片段只用于检查参考动作与策略。DLC 47947 和 47967 的数据与参数保持原样，坐椅训练池仍只有 111 帧原地坐下。

## 轨迹

- 从原有 MM 行走库的 `mm__velocity_00230__d4323cb608e06dd1` 取第 349 到 783 帧的姿态。所有帧号从 0 开始。去掉速度指令，对齐站立末帧与坐椅示范首帧的根 XY 和偏航。
- 起步前站立 0.9 秒，面向 3.74 米外的椅面中心。用逐步减小的起始偏航修正旋转前段行走位移，保留原地转身轨迹。用转身结束后的 0.4 秒平滑过渡到坐下的初始站姿。
- 第 479 帧即 9.58 秒开始接入 `sit_chair` 的 111 帧，保留所有坐下原始姿态。原数据第 78 帧的座面支撑标记对应新片段第 557 帧。末尾额外停留 100 帧。整段 690 帧，13.8 秒。
- 校正前有 8 帧原始足部碰撞体低于地面 1 厘米以上。校正只调整拼接前的根高度，尽量使高度变化及加速度小。逐帧复核后脚底最低间隙 0.2 毫米，走近转身时与椅子最近间隙 32.74 毫米，末帧骨盆距座面 0.087 毫米。座面高 38.2 厘米。
- NPZ 为世界系米、弧度、wxyz，保存参考姿态和座面标记。Goal 由 Play 依据权重在读取运动时计算。前瞻组使用片段内未来根位置，片尾组固定指向世界 XY 约 (−0.411884, 0.002973) 米。接触点由全身几何重新标注。

## 重放

在项目根目录运行以下命令，单独查看校正后的参考动作。空格暂停，R 重播，斜杠慢放，左右键逐帧，A/D 旋转，滚轮缩放，T 恢复视角，Esc 关闭。

```bash
PYTHONPATH=src:motion_matching:. .venv/bin/python scripts/preview_acp_chair.py reports/acp_goal_xy/chair/aligned
```

如需从源数据重新生成，使用未占用的新目录。输出仅含 `sit_walk_turn.npz` 与 `terrain.json`。

```bash
PYTHONPATH=src:motion_matching:. .venv/bin/python scripts/preview_acp_chair.py \
  tmp/chair_preview --build tmp/acp/four_stage1/data/clips --headless
```

用第一阶段权重跑物理仿真，以下指令启动接触分支。Tab 可切换到参考分支，R 从头重播，G 可开关参考机器人。查看片尾组时在 `--goal-stage 1` 后面加 `--final`。

```bash
bash scripts/play_acp.sh --goal-stage 1 --iteration 7000 \
  --clips reports/acp_goal_xy/chair/aligned --clip sit_walk_turn --acp-encoder contact
```

## 分支诊断

[三路仿真视频](stage1_7000/branches.mp4) 用的是[首次预览的参考](reference.mp4)。三路都在同一起始状态连续仿真，第三路在 9.58 秒从参考分支切到接触分支，未重置位姿或速度。座面支撑要求骨盆测得竖直载荷大于 1 N，接触中心在座面范围且高度误差小于 4 厘米。持续坐稳要求最后 100 帧中至少 90 帧受到支撑，同时满足末尾直立和未跌倒条件。

| 原组一阶段 | 全程接触 | 全程参考 | 转身后切到接触 |
|---|---|---|---|
| [7,000 轮，首次预览](stage1_7000/lookahead.json) | 0/100 | 100/100 | 100/100 |
| [7,000 轮，校正后](aligned_results/stage1_7000/lookahead.json) | 0/100 | 100/100 | 100/100 |
| [8,000 轮，校正后](aligned_results/stage1_8000/lookahead.json) | 0/100 | 100/100 | 19/100 |

表中为最后两秒骨盆受到座面支撑的帧数。7,000 轮全程接触在开始下坐时仍面向椅子，偏航误差约 168°。8,000 轮全程接触的偏航误差约 154°。参考分支可跟踪这段连续动作，手动切分支的保持能力随权重变化。第一阶段使用参考接触或参考动作，自主到达与坐下需另测第二阶段。
