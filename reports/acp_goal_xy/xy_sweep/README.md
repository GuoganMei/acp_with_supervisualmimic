# T3_27 Goal XY 启动记录

这是各任务通过二阶段迭代和 checkpoint 核验时的记录。实际进度请打开 DLC 链接。训练入口、数据和差异见[九组实验](../../../docs/t3_acp_xy_sweep.md)，机器可读记录见[launch.json](launch.json)。

| 组别 | DLC | 核验阶段 | 核验轮次 | latent | 任务目录 |
|---|---|---:|---:|---:|---|
| G1 | [48329](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_014733_pm_t3_acp_xy123_G1_no_box_z32_4090x1_s0&page=1&pageSize=20) | 2 | 250 | 32 | `20261222_014733_pm_t3_acp_xy123_G1_no_box_z32_4090x1_s0` |
| G2 | [48330](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_014733_pm_t3_acp_xy123_G2_flat_sit_z32_4090x1_s0&page=1&pageSize=20) | 2 | 700 | 32 | `20261222_014733_pm_t3_acp_xy123_G2_flat_sit_z32_4090x1_s0` |
| G3 | [48328](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_014733_pm_t3_acp_xy123_G3_all_z32_4090x1_s0&page=1&pageSize=20) | 2 | 400 | 32 | `20261222_014733_pm_t3_acp_xy123_G3_all_z32_4090x1_s0` |
| G4 | [48331](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_014733_pm_t3_acp_xy123_G4_all_z64_4090x1_s0&page=1&pageSize=20) | 2 | 800 | 64 | `20261222_014733_pm_t3_acp_xy123_G4_all_z64_4090x1_s0` |
| G5 | [48332](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_014733_pm_t3_acp_xy123_G5_all_z128_4090x1_s0&page=1&pageSize=20) | 2 | 800 | 128 | `20261222_014733_pm_t3_acp_xy123_G5_all_z128_4090x1_s0` |
| G6 | [48353](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_014733_pm_t3_acp_xy123_G6_progress_z32_4090x1_s0&page=1&pageSize=20) | 2 | 150 | 32 | `20261222_014733_pm_t3_acp_xy123_G6_progress_z32_4090x1_s0` |
| G7 | [48354](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_020224_pm_t3_acp_xy123_G7_forward16_z32_4090x1_s0&page=1&pageSize=20) | 2 | 300 | 32 | `20261222_020224_pm_t3_acp_xy123_G7_forward16_z32_4090x1_s0` |
| G8 | [48355](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_020224_pm_t3_acp_xy123_G8_flat_ref_z32_4090x1_s0&page=1&pageSize=20) | 2 | 200 | 32 | `20261222_020224_pm_t3_acp_xy123_G8_flat_ref_z32_4090x1_s0` |
| G9 | [48356](https://open.tars-ai.com/pai/distributed-training?onlyMe=false&userId=2296&jobName=20261222_020224_pm_t3_acp_xy123_G9_flat_teacher_z32_4090x1_s0&page=1&pageSize=20) | 2 | 150 | 32 | `20261222_020224_pm_t3_acp_xy123_G9_flat_teacher_z32_4090x1_s0` |

共享盘根目录为 `/mnt/data/make/partymimic/jobs/`。每组使用独立目录，按 `stageN/train/` 存放权重。G6 到 G9 共用 G3 一阶段，二、三阶段独立。

共用一阶段完整权重的 SHA-256 为 `6a1ddda989a81fc692128c067592bf36667f8a208851d0548b93071650f5b2f9`。

二阶段核验时间为 2026-12-21T20:07:15Z。所有任务都使用 4096 个环境和单卡 RTX 4090，数据索引相同。第三阶段由各任务在二阶段正常结束并通过权重与接管检查后启动。

本地 64 环境的 23 段短训练均运行 8 次更新，检查命令、回放、权重维度、接管和数值。Play 验证覆盖平地、58 cm 箱子、上下楼、坐椅和混合场景。短训练只验证训练和推理流程，运动质量要用正式权重评估。
