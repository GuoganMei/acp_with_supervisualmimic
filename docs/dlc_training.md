# 从本地 agent 启动 T3 的 DLC 训练

在本地准备代码和任务配置，通过 `tars_bfm` 的 PAI CLI 提交 DLC 任务；DLC 容器读取共享盘上的代码、模型和动作，日志与权重也写回共享盘。`dsw_4090_7` 用于上传文件和查看输出，训练由 DLC 调度。

本文参考本地 `/home/tars/wbc/tars_bfm/auto_dlc_train/README.md` 和其中的 4090 模板。复用提交工具及本地登录态，PartyMimic 使用自己的训练入口和锁定依赖。

## 默认配置

| 项目 | 默认值 |
|---|---|
| 机器人 | T3，命令行名称 `t3_27dof`，27 个关节 |
| 实验基线 | DLC 44321，MM 平地 1024 + SOMA 0.6 平地 1024 + 楼梯 2048 |
| 动作目录 | 根目录 `train.sh` 中的 `MOTION_DIR` 和 `SOMA_DIR`，均为远程 T3 NPZ |
| 训练资源 | 集群1 / RTX4090-Group1，1 节点、1 张 RTX4090 |
| 训练参数 | seed 0，4096 environments，320000 iterations，joint 输入，MLP reference encoder |
| 内存选项 | `PM_LAZY_FK=1`，按需计算参考身体状态 |
| 远程代码仓及工作根目录 | `/mnt/data/make/partymimic` |
| 模型资源 | 代码快照中的 `assets/t3_27dof/` |
| 启动脚本 / YAML | `train.sh` / `configs/dlc/t3_4090.yaml` |

训练直接读取这些 NPZ。每个文件保存关节角与 pelvis 位姿，PartyMimic 在加载时计算速度和其余身体的 FK。数据的来源和字段见 [T3 适配说明](t3_27dof.md)。已有数据可反复训练，启动流程不重新转换、不重新重定向，也不下载动作到本地。

每次新实验复制仓库根目录的 [train.sh](../train.sh) 到本次任务目录，按需求修改副本。DLC 直接执行该副本，副本调用代码快照内的 `scripts/dlc/train_t3.sh` 安装依赖、预检并训练。资源配置保留在 YAML。不要修改已提交任务的脚本和代码快照。

**ACP 实验**沿用这里的单卡提交步骤。新的一阶段速度训练复制 [L 五类地形脚本](../configs/dlc/t3_acp_stage1.sh)，XY 版本和 DAgger 对照见 [Goal XY 训练](t3_acp_goal_xy.md)。二阶段默认使用 [D 组脚本](../configs/dlc/t3_acp_stage2.sh)，见 [D 组配置](../configs/acp/stage2_D.json)。第三阶段及历史发版复现使用 [ACP 版本表](../configs/acp/versions.json) 指定的脚本。旧权重对应的地形库与新的一阶段默认库分开固定，见[一阶段](t3_acp_stage1.md)和[后续阶段](t3_acp_post.md)。

默认使用 [MM + 楼梯混合数据](t3_mm_stairs.md) 和独立 SOMA 平地池。修改 `SOMA_ENVS` 可调整平地配比，设为 0 时只使用 MM 和楼梯。若明确要求旧版纯 SOMA 训练，在副本中将 `MOTION_DIR` 和对应校验值切到 SOMA，整个采样配置段改为 `NUM_ENVS=4096; sampling=()`，删除启动段的分组统计行，并按需求设置迭代数。纯 SOMA 不开地形。

### 逐帧更新 MM 预测

默认 `ordinary` 从最终轨迹取未来目标。要使用每个控制帧独立发出的预测，在任务副本的 training 数组添加 `--motion_format motion_matching`，并使用包含 `mm_future` 的数据，`--goal_frames` 取 1 到 10。奖励、重置和终止仍使用实际轨迹。普通楼梯和 SOMA 可以混用，详见 [MM 生成与播放](../motion_matching/README.md)。

如果混合库已包含筛选后的 `soma__` 片段，设置该库的 `MOTION_DIR` 和 `MOTION_INDEX_SHA256`，保留 `--soma_envs "$SOMA_ENVS"` 并移除 `--soma_dir "$SOMA_DIR"`，避免再次加载全量 SOMA。此时所有片段都要在 terrain.json 中有记录。

## 给 agent 的任务示例

之后可以直接在本地对 agent 说：

> 按 docs/dlc_training.md 在 DLC 启动默认 T3 训练。使用 44321 的混合数据配比，单张 4090、seed 0、320000 iterations。同步当前工作区代码，完成 dry-run 后提交，并检查是否真正进入训练；返回任务链接、远程日志目录和实际参数。

这类明确的启动请求包含同步、查询资源、dry-run 和正式提交。若只要求准备文档、配置或 dry-run，就停在对应步骤。已有默认值无需重复询问；遇到登录失效、挂载不匹配或用户指定参数冲突时，再沟通缺少的信息。

## 1. 本地变量与提交工具

以下命令在本地同一个 Bash 会话中执行。路径集中定义；每次实验生成新的 `RUN_ID`，后续各步沿用它。

```bash
set -euo pipefail
export PROJECT_DIR=/home/tars/wbc/partymimic
export DLC_TOOL_DIR=/home/tars/wbc/tars_bfm/auto_dlc_train
export REMOTE_HOST=dsw_4090_7
export REMOTE_ROOT=/mnt/data/make/partymimic
export RUN_ID="$(date +%Y%m%d_%H%M%S)_pm_t3_4090_mm50h25_soma06x25_stairs50_joint_320k_heftarm_push6_s0"
export JOB_LOCAL="$PROJECT_DIR/tmp/dlc/$RUN_ID"
export REMOTE_RUN="$REMOTE_ROOT/jobs/$RUN_ID"
mkdir -p "$JOB_LOCAL"

# 临时提供 CLI 所需依赖，不修改 PartyMimic 的依赖。
dlc() {
  uv run --no-project --with-requirements "$DLC_TOOL_DIR/requirements.txt" \
    python "$DLC_TOOL_DIR/run_example.py" "$@"
}
dlc --list-resources | tee "$JOB_LOCAL/resources.json"
```

本地需要 `uv`、SSH、rsync、tar 和 sha256sum；可用 `command -v uv ssh rsync tar sha256sum` 检查。CLI 自动按 `TARS_TOKEN` → 原工具目录中的 refresh 缓存 → 原工具目录中的账号配置获取登录态。沿用已有配置，不把凭证、token 或缓存写进本仓库、任务 YAML 和上传包；也不运行会把 access token 打印出来的 `get_token.py`。

`--list-resources` 用于查看当前集群和资源池。模板中的镜像、项目、数据集名称来自参考仓库，提交前还需由 dry-run 解析确认。资源池无空卡时任务可能排队；如需改用 A100/A800，应同步调整集群、规格、资源池及挂载配置。

本仓库没有 `tars_bfm` 的 stage123 流程。任务名默认不追加 `_human`，避免被它的自动模型后处理监控接管。

## 2. 生成本次 YAML 与代码快照

先复制训练脚本并生成资源 YAML。在上传前按本次需求修改副本。

```bash
cd "$PROJECT_DIR"
cp train.sh "$JOB_LOCAL/train.sh"
python3 - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["PROJECT_DIR"])
text = (root / "configs/dlc/t3_4090.yaml").read_text()
text = text.replace("__RUN_ID__", os.environ["RUN_ID"])
text = text.replace("__REMOTE_ROOT__", os.environ["REMOTE_ROOT"])
assert "__RUN_ID__" not in text and "__REMOTE_ROOT__" not in text
(Path(os.environ["JOB_LOCAL"]) / "job.yaml").write_text(text)
PY
cat "$JOB_LOCAL/job.yaml"
```

修改后执行 `bash "$JOB_LOCAL/train.sh" --dry-run` 检查分组和参数。此命令仅预览，不访问平台。任务名应标明 seed、卡数和主要改动。所有训练参数写在该副本中，完整解析结果见远程 `train/args.json`。

按目录白名单打包工作区，包含尚未提交的 T3 改动和模型，排除本地环境、数据、日志和凭证：

```bash
git rev-parse HEAD > "$JOB_LOCAL/git_head.txt"
git status --short > "$JOB_LOCAL/git_status.txt"
tar --exclude='__pycache__' --exclude='*.pyc' \
  -czf "$JOB_LOCAL/source.tar.gz" -C "$PROJECT_DIR" \
  src assets scripts tools configs tests docs \
  pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md AGENTS.md
(cd "$JOB_LOCAL" && sha256sum source.tar.gz > source.tar.gz.sha256)
```

`git_head.txt` 记录基线提交，归档文件及 SHA-256 记录实际运行代码，未提交的文件同样进入快照。远程代码仓位于 `$REMOTE_ROOT`；本流程将每次实验的快照放在其 `jobs/$RUN_ID/source/` 下。提交后保持该快照目录不变，避免后续同步修改正在运行的实验。

## 3. 上传到共享盘

```bash
# source 必须是新目录；重名会报错，改用新的 RUN_ID。
ssh "$REMOTE_HOST" \
  "mkdir -p '$REMOTE_ROOT/runtime' '$REMOTE_RUN'; mkdir '$REMOTE_RUN/source'"
rsync -a "$JOB_LOCAL/" "$REMOTE_HOST:$REMOTE_RUN/"

# 上传 Linux x86_64 的 uv 可执行文件，供 DLC 在自己的镜像中创建环境。
# 后续已有可用 runtime/uv 时复用它；升级时使用新路径，不覆盖正在使用的工具。
ssh "$REMOTE_HOST" "test -x '$REMOTE_ROOT/runtime/uv'" || \
  scp "$(command -v uv)" "$REMOTE_HOST:$REMOTE_ROOT/runtime/uv"

ssh "$REMOTE_HOST" \
  "set -eu; cd '$REMOTE_RUN'; sha256sum -c source.tar.gz.sha256; tar -xzf source.tar.gz -C source; test -x '$REMOTE_ROOT/runtime/uv'; test -f '/mnt/data/mgg/project_2026/partymimic_data/T3_27/soma_0.6_npz_v1/index.json'"
```

这里同步的是代码和模型。远程数据保持原位。DSW 上可见数据不代表 DLC 一定挂载成功；DLC 容器仍会执行自己的预检。

YAML 将参考仓库的 `RL-Group-Elvis-Li-shanghai-cpfs-taplab` 挂到 `/mnt/data/`，`readOnly: false` 用于写入代码目录、日志和权重。必须确认该挂载同时包含代码所在的 `make/partymimic` 和数据所在的 `mgg/project_2026/partymimic_data`。训练只读 `partymimic_data`，混合库开启地形时必须有完整的显式 `terrain.json`，禁止对共享数据推断地形。

## 4. Dry-run，然后提交

```bash
dlc --from-yaml "$JOB_LOCAL/job.yaml" --dry-run | tee "$JOB_LOCAL/dry_run.json"
python3 - <<'PY'
import json
import os
from pathlib import Path

r = json.loads((Path(os.environ["JOB_LOCAL"]) / "dry_run.json").read_text())
assert r.get("status") == "dry_run", r
assert r["will_submit"]["gpuCount"] == 1
assert r["will_submit"]["podCount"] == 1
assert os.environ["RUN_ID"] in r["will_submit"]["command"]
PY
```

检查解析后的镜像、GPU 数、节点数、资源池、数据挂载及 command。dry-run 会访问平台查询名称和 ID，**不会创建任务，也不会检查容器内 CUDA 或文件可见性**。如果调整为双卡，以上卡数断言也要调整。

用户已要求启动训练、且检查通过后执行正式提交：

```bash
dlc --from-yaml "$JOB_LOCAL/job.yaml" | tee "$JOB_LOCAL/submit.json"
python3 - <<'PY'
import json
import os
from pathlib import Path

r = json.loads((Path(os.environ["JOB_LOCAL"]) / "submit.json").read_text())
assert r.get("status") == "ok", r
print(r.get("job_url", ""))
PY
rsync -a "$JOB_LOCAL/" "$REMOTE_HOST:$REMOTE_RUN/"
```

CLI 有些业务失败会返回 `status: error` 而进程仍以 0 退出，因此需要检查 JSON 内容。记录返回的任务标识和 `job_url`。提交请求超时或返回结果不明时，先在平台按 `RUN_ID` 查询已有任务，再决定是否重试，避免重复占卡。

## 5. 容器启动和运行检查

`scripts/dlc/train_t3.sh` 自动完成：

1. 在任务目录创建启动标记和 `stdout.log`，阻止同一输出目录被再次启动覆盖。
2. 共享环境按锁文件、项目配置、架构、uv 版本和 Python 版本分组。首次加锁执行 `uv sync --locked --no-install-project --python 3.13`，就绪后复用。训练代码由本次快照的 `src/` 提供。默认缓存根目录为 `$(dirname "$UV_BIN")/partymimic`。按 GPU 和软件版本复用 Warp、CUDA、FX 和 AOT 缓存，并在容器临时目录隔离并发编译。单目录 MM 库在清单校验通过后还可复用 lazy FK 动作张量，设置 `PM_MOTION_CACHE=""` 可禁用动作缓存。独立 SOMA 双目录模式直接加载 NPZ。
3. 检查数据清单完整性、片段数量和文件集合、关节顺序及一个 NPZ 的字段；检查 T3 模型加载、CUDA 张量操作及 BF16 支持，写入 `preflight.json`。
4. 启动 `python -u -m partymimic.train`，将所有输出写到持久化任务目录；正常退出或普通报错时记录 `exit_code`。

首次启动需要容器能访问依赖源，下载 Python、PyTorch cu128 及锁定包。依赖安装失败时先检查容器网络和源；不通过换用 SuperMimic 的已有虚拟环境绕过错误。镜像名沿用参考模板，是否兼容本仓库的 Torch/CUDA 组合由实际容器预检确认。

打开返回的 `job_url` 查看 Pending / Running / Failed 等状态，并在本地检查共享盘输出：

```bash
ssh "$REMOTE_HOST" "tail -n 80 '$REMOTE_RUN/stdout.log'"
ssh "$REMOTE_HOST" "cat '$REMOTE_RUN/preflight.json'"
ssh "$REMOTE_HOST" "tail -n 5 '$REMOTE_RUN/train/train_log.csv'"
ssh "$REMOTE_HOST" "ls -lh '$REMOTE_RUN/train/'"
```

尚未调度或初始化时文件可能不存在。安装依赖、读取 29,145 个文件、首次 Torch/Warp 编译期间也可能尚无迭代日志，先看 `stdout.log` 的当前阶段。

报告“已进入训练”至少需要看到 `it 50 | ...` 或 CSV 中实际递增的 iteration；“平台接受提交”和“Running”本身不证明训练已经开始。检查 `wm_loss`、`pi_loss` 等核心损失及 nonfinite 计数，留意 CUDA OOM、接触容量错误和 traceback。最终向用户返回任务链接、实际资源和参数、远程输出路径及当前迭代。

输出布局如下：

```text
$REMOTE_ROOT/jobs/$RUN_ID/
  train.sh                             # 本次实际启动脚本
  job.yaml, dry_run.json, submit.json    # 配置、解析及提交结果
  source.tar.gz, source.tar.gz.sha256    # 运行代码快照及校验值
  git_head.txt, git_status.txt
  source/                              # 解压后的代码和 T3 模型
  uv.lock.sha256                       # 共享环境对应的锁文件校验值
  stdout.log, preflight.json, exit_code
  train/
    args.json, train_log.csv
    ckpt_002000.pt, ...                 # 中间策略快照
    last.pt                            # 正常结束时的完整训练状态
```

## 6. 续训、双卡和显存调整

**续训。** 使用新的 `RUN_ID` 和输出目录，在新任务 `train.sh` 的 training 数组内设置 `--resume /旧任务绝对路径/train/last.pt --iterations 640000`。`iterations` 是累计目标，需要大于 checkpoint 中已完成的 iteration；机器人、网络结构、接口及其他参数应与原任务一致。

当前只有正常结束或 `--max_hours` 到期才保存完整的 `last.pt`；中间的 `ckpt_*.pt` 通常只有策略，不能用于恢复训练。平台强杀、OOM 或取消不保证留下可续训的状态。需要分段保留完整状态时，将每段设为明确的 iteration 目标，正常结束后再提交下一段。`--init` 是重新开始优化的微调入口，也要求包含 world model、critic 的完整 checkpoint，不与 `--resume` 同用。

新目录续训时，训练代码不会重新写 CSV 表头。提交前把旧任务的 `train/train_log.csv` 复制到新任务的同名位置，保留表头和历史行：

```bash
# 将 OLD_RUN 改成实际的旧任务目录；在新 RUN_ID 的上传步骤之后执行。
OLD_RUN="$REMOTE_ROOT/jobs/实际旧任务名"
ssh "$REMOTE_HOST" \
  "mkdir -p '$REMOTE_RUN/train'; cp '$OLD_RUN/train/train_log.csv' '$REMOTE_RUN/train/train_log.csv'"
```

续训仍会重新填充 replay buffer、初始化仿真状态及随机流，并非逐步完全复现中断点；使用 `--max_hours` 时预算包含 checkpoint 中已经累计的训练时间。

**双卡。** 保持 `podCount: 1`，将 `gpuCount` 改成 2，并在副本的 training 数组内添加 `--pipeline`。一个 Python 进程使用两张卡：cuda:0 负责采集和 world model，cuda:1 负责 policy 和 critic。当前入口没有 torchrun/DDP 多机训练支持；单纯增加卡数不会自动加速。

**显存不足。** 保留 `PM_LAZY_FK=1`，在副本中按比例缩小 `NUM_ENVS` 和 `SOMA_ENVS`；必要时再减少 `--buffer_steps`、`--pi_batch`、`--wm_batch`，记录实际改动。全量参考数据本身也占显存，降低环境数不保证解决所有 OOM。首次联调可以把少量 NPZ 复制到远程独立测试目录，再用自定义 command 直接运行训练入口；正式入口会检查完整清单，不直接使用随意删减的片段目录。保持全量数据目录完整。

## 本文维护范围

本文及配套模板提供启动流程；写入这些文件本身不会同步代码、安装远程环境或创建 DLC 任务。默认值用于本项目，`tars_bfm` 的分阶段训练、wandb 配置和自动发布流程不适用于这里。
