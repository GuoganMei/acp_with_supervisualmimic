# PartyMimic 工作约定

## 本地 agent 启动 DLC 训练

收到启动、续训或检查 DLC 训练的请求时，先读 [docs/dlc_training.md](docs/dlc_training.md)。
默认机器人为 `t3_27dof`，使用文档中的远程 SOMA NPZ 数据集和单卡 4090 配置。
远程代码仓位于 `/mnt/data/make/partymimic`，动作数据仍位于 `/mnt/data/mgg/project_2026/partymimic_data/T3_27/soma_0.6_npz_v1/clips`。
训练依赖本仓库 `uv.lock`，代码和模型先同步到共享盘；动作数据保留在远程。
用户要求写文档、修改配置或 dry-run 时，只完成这些工作；明确要求启动训练时，按文档提交并检查实际运行。
不要将 `tars_bfm` 的 stage123、torchrun 或 `_human` 自动后处理流程套用到本项目。

机器人和数据适配细节见 [docs/t3_27dof.md](docs/t3_27dof.md)。
