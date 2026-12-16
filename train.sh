#!/usr/bin/env bash
# PartyMimic T3，基线为 DLC 44321。每次复制到 jobs/<RUN_ID>/train.sh 后修改副本。
# DLC 资源由 configs/dlc/t3_4090.yaml 分配：集群1 / RTX4090-Group1，单机单卡。
# 本地预览：bash train.sh --dry-run。DLC 执行：bash "$RUN_DIR/train.sh"。
set -Eeuo pipefail

# ===== 任务目录与运行环境 =====
# 任务目录下的 source/ 是本次代码和模型快照。日志及权重写入 train/。
RUN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR
export UV_BIN=/mnt/data/make/partymimic/runtime/uv
export OMP_NUM_THREADS=4
# train_t3.sh 固定使用 t3_27dof、PM_LAZY_FK=1、Python 3.13 和快照里的 uv.lock。
launcher="$RUN_DIR/source/scripts/dlc/train_t3.sh"

# ===== 数据集 =====
# 换数据时同步更新对应的 index.json SHA256。混合库还需带有显式 terrain.json。
DATA_ROOT=/mnt/data/mgg/project_2026/partymimic_data/T3_27
export MOTION_DIR="$DATA_ROOT/mm_flat_50h_stairs_20261215_1559_mixed_v2/clips"
export MOTION_INDEX_SHA256=6d6725cb92154c513e2fd49a6b6a36d005367cf25e2156007c3ef3ce3bd74cce
SOMA_DIR="$DATA_ROOT/soma_0.6_npz_v1/clips"
export SOMA_INDEX_SHA256=f80394fdf93de885a125f964153b0c080900a8006aeca312d29eca51e28cf168

# ===== 采样 =====
# 楼梯固定占一半。平地中 SOMA 占 SOMA_ENVS 个，其余为 MM。
# 4096 环境下，SOMA_ENVS 取 0/614/1024/1434/2048 对应总量的 0/15/25/35/50%。
NUM_ENVS=4096
SOMA_ENVS=1024
if (( NUM_ENVS < 2 || NUM_ENVS % 2 || SOMA_ENVS < 0 || SOMA_ENVS > NUM_ENVS / 2 )); then
  echo 'NUM_ENVS 须为正偶数，SOMA_ENVS 须在 0 到 NUM_ENVS/2 之间' >&2
  exit 2
fi
sampling=(--terrain --terrain_flat_split --terrain_soft 0 --reset_alloc none --start_alloc none)
if (( SOMA_ENVS > 0 )); then
  sampling+=(--soma_dir "$SOMA_DIR" --soma_envs "$SOMA_ENVS")
fi

# ===== 训练与记录 =====
# 从头训练。续训时在数组里加 --resume /旧任务/train/last.pt，iterations 为累计目标。
training=(
  --seed 0 --num_envs "$NUM_ENVS" --iterations 320000
  --interface joint --ref_enc mlp --amp bf16
  --ckpt_every 2000 --log_every 50
)

# ===== 动力学与扰动 =====
# HeFT 标称 armature 由 T3 模型定义。关闭电机随机化用 --no-motor_dr。
# act_lag 单位为 5 ms。关闭推扰时删除 --push_interval 行。
randomization=(
  --motor_dr --act_lag 0,2
  --wrist_payload 2.0 --payload_p0 0.25
  --push_interval 4 6                       # 间隔秒数
  --push_velocity 0.5 0.5 0.2 0.52 0.52 0.78  # xyz (m/s)，roll/pitch/yaw (rad/s) 半宽
)

# ===== 学习与采样参数 =====
# 其余默认值随 source/src/partymimic/train.py 一起归档，完整生效参数见 train/args.json。
learning=(
  --buffer_steps 1000 --utd 0.4 --warmup_steps 64
  --horizon 32 --goal_frames 10 --hist 10 --gamma 0.99 --lam 0.95
  --std_scale 0.35 --contact_reward 0.25 --fail_reset 0.3 --div_k 24 --div_tau 0
  --wm_batch 2048 --wm_batches 5 --wm_window 8 --wm_opt muon
  --pi_batch 2048 --pi_opt muon --pi_ema 0.995 --sil 1
  --critic_epochs 5 --critic_minibatches 4
  --lr 4e-4 --pi_lr_mult 4 --lr_decay_iters 250000
  --lr_decay_ret 0.75 --lr_decay_len 300 --lr_decay_by 1400
)

# ===== 启动 =====
cmd=(bash "$launcher" "${training[@]}" "${sampling[@]}" "${randomization[@]}" "${learning[@]}")
printf 'MM=%d SOMA=%d stairs=%d\n' "$((NUM_ENVS / 2 - SOMA_ENVS))" "$SOMA_ENVS" "$((NUM_ENVS / 2))"
printf 'MOTION_DIR=%s\nRUN_DIR=%s\n' "$MOTION_DIR" "$RUN_DIR"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $# == 1 && $1 == --dry-run ]]; then exit 0; fi
if (( $# )); then echo 'Usage: bash train.sh [--dry-run]' >&2; exit 2; fi
[[ -f "$launcher" ]] || { echo "缺少任务快照 $launcher，请先按 docs/dlc_training.md 准备任务目录" >&2; exit 1; }
exec "${cmd[@]}"
