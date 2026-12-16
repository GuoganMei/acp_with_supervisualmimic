# Motion Matching 与 tracker

本分支 `t_sm_blind_mgg` 从 `zhhyan/t_motion_matching_joy` 复用 MM 参考生成器和 `lib/mm_core` SDK，链尾分别使用 `t_nabla_blind_mm`、`t_sm_blind_mm`。原有 `t_nabula_blind`、`t_sm_blind` 遥操控制器继续使用自己的配置。

```text
Joy / Pico / NavIntent
  → t_motion_matching_joy（mm-core，30 Hz 搜索 / 50 Hz 参考窗口）
  → scheduler 链内轨迹中转并刷新实测状态
  → t_nabla_blind_mm / t_sm_blind_mm / t_xpgmt_mm（50 Hz，TensorRT）
  → 27 关节 PD 目标
```

## 配置与选链

`config/default_t.yaml` 中的 `traj_source: none` 控制链如下。

| joy_source | 选链组合键 | 链尾 |
| --- | --- | --- |
| `nabla_blind_mm` | `LB + X + Y` | `t_nabla_blind_mm` |
| `sm_blind_mm` | `RB + X + Y` | `t_sm_blind_mm` |
| `xpgmt_mm` | `LB + RB + Y` | `t_xpgmt_mm` |

选链后按现有 START 流程回到 MM startup pose、预热并进入运行；BACK 沿用现有失能流程。两个控制器共用该链的单字符串 `exp`：目录中同时包含 `t_motion_matching_joy.yaml`、tracker YAML、原模型与 metadata。MM 与 tracker 各读取自己的文件。切换两条链时 MM runtime 和 tracker 状态相互独立。

MM YAML 的 `runtime_package` 选择 `lib/mm_core/runtime_packages/<包名>/`。blind tracker 使用 `mmrp-647c298a051715df`。xPGMT 使用 `mmrp-1f61305125736dd4`，开启 `xpgmt_preview` 后以 50 Hz 提供第 0..11 点，末点用于计算 +200 ms 处的前向差分速度，并要求有效雷达高程图才接受 START。部署时需包含 SDK、对应运行包和实验目录。相对路径以 `/apollo` 为工作目录。参见 [xPGMT 接入说明](../../../docs/t_xpgmt.md)。

blind tracker 的窗口包含第 0..6 点，步距 20 ms，根位姿是世界系命名 `pelvis`（Pose 内部 xyzw），关节按名称提供。tracker 始终以首点为当前参考，采样 +20..120 ms，不叠加遥操延迟。短窗口、无效位置/四元数、缺失关节会使该拍失败。停止/恢复仍由 MM 管理，tracker 的动作语义分别见相邻控制器 README。

## 输入与日志

- `input_joy_source: pad` 使用 `/hmi/joycmd`；`pico` 使用 `/hmi/pico_cmd`。轴、按钮、死区、速度和停止行为沿用 SDK 输入 profile 与运行包。
- `nav_intent.enabled: true` 时，独立 A 键在 joy/nav 间切换；导航输入 `/nav/mm_intent` 沿用 `WholeBodyMotionPlan`。导航不改变选链。
- `upper_override` 是 MM 参考窗口上肢覆盖，LS 切换；要接收遥操数据需把相应链配置为 `traj_source: teleop`。两个 tracker 始终对全部策略关节推理。
- `log.capture: full/hash/none` 控制 MM 日志。默认日志目录 `/apollo/data/mm_runtime/logs`，每次 warm_up..reset 独立会话。日志记录原始 MM 窗口，上肢覆盖和 tracker ramp 在之后应用。

MM 是适配层，搜索、切换、混合和 30→50 Hz 窗口都由 SDK 实现。SDK 源码未包含在仓库中。更新 SDK 时保留 `MANIFEST.sha256` 一致；更新动作包时放入完整包并修改两个实验目录中的 YAML。

## 离线验证

```bash
bash lib/mm_core/release/check_manifest.sh lib/mm_core
lib/mm_core/bin/x86_64-linux-gnu/mm_pkg selftest \
  lib/mm_core/runtime_packages/mmrp-647c298a051715df \
  --expect-replay ba5b992ed4417ff9
bash tools/mm_blind_offline/run_x86.sh /tmp/wbc_mm_blind_offline
```

`tools/mm_blind_offline` 编译真实生成器、SDK、两种 tracker 与观测构造，仅用确定性 CPU 推理替身隔离 CUDA。它验证参考和动作连接；实际神经推理及闭环效果需另外验证。`tools/mm_offline` 保留原 MM 的导航/日志回放检查工具。

生产组件构建：在 platform 容器工作区运行 `bazel build --config=gpu //modules/ts_wbc/src/component:lib_ts_wbc_component.so`。两个 tracker 的 TensorRT 缓存沿用本分支现有转换/通知机制，在目标 GPU 生成。
