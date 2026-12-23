# H1～H7 二阶段 DLC 启动记录

核验时间为 2026-12-22T11:45:14+08:00。表格取核验时共享盘上最新的训练轮次，Planner 更新和跳过数取首次 50 轮记录。任务链接可查后续进度。启动核验只确认已发生学习，未评估最终通行率或步态质量。

| 组别 | DLC | 核验时平台状态 | 已记录轮次 | 首次 Planner 更新 | 跳过 | 任务目录名 |
|---|---|---|---:|---:|---:|---|
| H1 | [48442](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_105455_pm_t3_acp_stage2_H1_rebase_4090x1_10k_s0&page=1&pageSize=20) | Running | 2150 | 78 | 0 | `20261222_105455_pm_t3_acp_stage2_H1_rebase_4090x1_10k_s0` |
| H2 | [48471](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_113429_pm_t3_acp_stage2_H2_fixed_retry1_4090x1_10k_s0&page=1&pageSize=20) | Running | 500 | 78 | 0 | `20261222_113429_pm_t3_acp_stage2_H2_fixed_retry1_4090x1_10k_s0` |
| H3 | [48472](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_113429_pm_t3_acp_stage2_H3_start_retry1_4090x1_10k_s0&page=1&pageSize=20) | Running | 50 | 78 | 0 | `20261222_113429_pm_t3_acp_stage2_H3_start_retry1_4090x1_10k_s0` |
| H4 | [48473](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_113429_pm_t3_acp_stage2_H4_hybrid_retry1_4090x1_10k_s0&page=1&pageSize=20) | Running | 50 | 78 | 0 | `20261222_113429_pm_t3_acp_stage2_H4_hybrid_retry1_4090x1_10k_s0` |
| H5 | [48450](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_105455_pm_t3_acp_stage2_H5_dual_4090x1_10k_s0&page=1&pageSize=20) | Running | 1950 | 78 | 0 | `20261222_105455_pm_t3_acp_stage2_H5_dual_4090x1_10k_s0` |
| H6 | [48475](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_113429_pm_t3_acp_stage2_H6_wm_plan_retry1_4090x1_10k_s0&page=1&pageSize=20) | Running | 400 | 78 | 0 | `20261222_113429_pm_t3_acp_stage2_H6_wm_plan_retry1_4090x1_10k_s0` |
| H7 | [48449](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_105455_pm_t3_acp_stage2_H7_combo_4090x1_10k_s0&page=1&pageSize=20) | Running | 1850 | 78 | 0 | `20261222_105455_pm_t3_acp_stage2_H7_combo_4090x1_10k_s0` |

每个任务的目录为 `/mnt/data/make/partymimic/jobs/<任务目录名>/`。实际参数在 `train/args.json`，数值在 `train/train_log.csv` 与 `train/planner.jsonl`，首个权重为 `train/ckpt_000050.pt`。每组从 [G3 第 16,000 轮](../../../configs/acp/goal_xy_stage2_h.json) 独立启动，固定为 T3_27、二维 Goal、4,096 环境、seed 0、单张 RTX 4090、10,000 轮。未串联其他阶段。

[组间差异与 Play 用法](../../../docs/t3_acp_stage2_h.md) · [启动证据与 SHA-256](launch.json)

## 首次调度中断

H2（48443）、H3（48445）、H4（48444）、H6（48448）的初次任务在 2026-12-22 11:32:01 开始，11:32:41 同时被平台标为 Failed，均未写出预检文件、训练日志、Python 回溯或退出码。平台未报告确切根因。上表为有效的重提任务。保留原目录，重提只更新名称与输出位置，训练脚本和源码包的 SHA-256 均与初次提交相同。工作区配置的 `prior_attempts` 记录旧编号，Play 指向新任务。

## 启动核验

- 每组通过平台 dry-run，检查共享盘的代码快照、数据清单、父权重和容器预检结果，核对每个任务的参数、首行损失、Planner 更新与第 50 轮权重。
- 本地用 G3 原权重跑了 7 组 64 环境、8 轮的 CUDA 图训练，缩短了接管和解冻时间。每组均完成无界面 Play，H5 还验证了配对模式。H6 和 H7 另用正式 96 × 16 的 Planner 推演规模分别检查模仿与目标进展的梯度。
- H2、H6 将 24 个接触策略张量及世界模型和 Critic 总计 56 个张量逐一与父权重比较。H5 另核对 13 个参考编码器和归一化张量。H7 在第 50 轮应仍保持整个接触策略冻结，解冻后的行为由本地缩短课程验证。
- 抽取按文件名排序的前 29 条平地行走片段，参考水平速度大于 0.2 m/s 的帧共 71,279 个。沿参考朝向将根向后移 0、0.4、0.6 m，原足部标签有效率为 96.4%、55.6%、13.6%，重新对齐后均为 96.4%。测试额外旋转 90° 的结果及回放匹配数见 JSON。此指标只描述训练标签。
- 原库与增强库分别核对了 2,992 和 3,504 条片段。增强动作的 61,952 个有效帧与原始参考姿态、关节和 Goal 完全一致。采样覆盖全部 512 个起步片段、8 个方位扇区与 126 种等待长度。
