# ACP Stage 1 D 组参考动作对照

[DLC 46807](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0&page=1&pageSize=20) 使用 T3-27、单卡 RTX 4090、4096 环境、seed 0、16000 轮。C 的配置和代码快照只读。D 组仅用于诊断，训练和回放均要求参考片段。

## 变量

D 在 C 的 528 维观测上拼接 PartyMimic 的普通 joint 参考窗口。每步取参考时钟的第 1 到 10 个未来帧，时间为 20 到 200 ms，按原有 MotionLib.goal 处理片尾。每帧有 69 维，含根部相对平移 3、朝向 6、局部线速度和角速度各 3、关节角 27、缩放后的关节角速度 27。共 690 维，由采集数据更新独立的 RunningNorm。

Actor 输入为 1218 维，隐藏层仍为 512/256/128。首层增加的 353280 个参数从零初始化，原有权重和随机数流保持不变。没有额外参考编码器、动作直通或参考误差反馈。三轴速度命令、未来接触、理想高程、Critic、14 个奖励项和课程保留。已逐项比较远端 args.json，仅 acp_motion_ref、log_dir 有差异。

[训练脚本](../../../tmp/dlc/20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0/train.sh) · [Actor](../../../tmp/dlc/20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0/source/src/partymimic/acp/stage1.py) · [训练入口](../../../tmp/dlc/20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0/source/src/partymimic/train.py) · [本地 Play 启动器](../../../tmp/dlc/20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0/play_d.sh) · [直行评测](../../../tmp/dlc/20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0/compare.py)

远端训练目录为 `/mnt/data/make/partymimic/jobs/20261219_154457_pm_t3_acp_stage1_D_ref10_4090x1_16k_s0/train/`。

## 如何判断

同轮比较 C、D 的 16 段固定直行，先统计存活，再按共同存活片段看关节、腿、腕 RMSE、根部偏差、脚底高度 P95 和双脚近地率，同时复测混合平地和翻箱。已用新评测入口复核 C 组第 16000 轮，16/16 存活，关节 RMSE 0.1541 rad，脚底高度 P95 为 3.03 cm，双脚近地率 30.52%。

对同一 D 权重可用 `compare.py --mask-reference` 将参考归一化后的特征清零，保留其他输入。此消融衡量依赖度，存在分布变化。若 D 明显改善且屏蔽参考后退化，说明参考窗口信息有帮助。单 seed、首层扩容和参考窗口同时包含多个物理量，无法据此直接认定某一项是唯一原因。

## 九个接触部位

![T3-27 九个接触部位](t3_acp_contacts.png)

序号按模型通道顺序从 1 编号。[连杆和碰撞体清单](contact_links.json) 来自 T3-27 MJCF。橙点是两个位置跟踪项使用的连杆原点，绿色外轮廓来自参与支撑力统计的碰撞体正投影。两只脚各有 7 个碰撞体，参考标签的几何近似各用其中 3 条纵向胶囊。图中显示全部候选部位，接触时刻的受力点会变化。
