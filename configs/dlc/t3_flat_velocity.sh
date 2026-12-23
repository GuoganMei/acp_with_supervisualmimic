#!/usr/bin/env bash
# PartyMimic T3，平地速度联合训练。每次复制到 jobs/<RUN_ID>/train.sh 后修改副本。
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

# 只读取使用显式 vx、vy、wz 生成的盲 MM 平地数据。
export MOTION_DIR=/mnt/data/make/partymimic/datasets/20261216_153940_t3_flat_cmd_v1/data/clips
export MOTION_INDEX_SHA256=8631db709bca530e4b40f977541359e9a365e59dc20faf704a37c6246e5b3d0f
NUM_ENVS=4096
training=(
  --seed 0 --num_envs "$NUM_ENVS" --iterations 32000
  --velocity --velocity_align 0.1 --no-pi_ref_skip --interface joint --obs_err none
  --ref_enc mlp --amp bf16 --motion_format ordinary
  --enc_hidden 1024,512,256 --dec_hidden 1024,512,256
  --ckpt_at 500,1000,1500 --ckpt_every 2000 --log_every 50
)
randomization=(
  --motor_dr --act_lag 0,2 --wrist_payload 0 --action_noise 0.08
)
learning=(
  --buffer_steps 700 --utd 0.4 --warmup_steps 64
  --horizon 32 --goal_frames 10 --hist 10 --gamma 0.99 --lam 0.95
  --std_scale 0.55 --contact_reward 0.25 --fail_reset 0.25 --div_k 24 --div_tau 0
  --wm_batch 2048 --wm_batches 5 --wm_window 8 --wm_opt muon
  --pi_batch 2048 --pi_opt muon --pi_ema 0.995 --sil 1
  --critic_epochs 5 --critic_minibatches 4
  --lr 4e-4 --pi_lr_mult 2 --lr_decay_iters 40000
  --lr_decay_ret 0.75 --lr_decay_len 300 --lr_decay_by 1400
)

cmd=(bash "$launcher" "${training[@]}" "${randomization[@]}" "${learning[@]}")
printf 'MOTION_DIR=%s\nRUN_DIR=%s\n' "$MOTION_DIR" "$RUN_DIR"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $# == 1 && $1 == --dry-run ]]; then exit 0; fi
if (( $# )); then echo 'Usage: bash train.sh [--dry-run]' >&2; exit 2; fi
[[ -f "$launcher" ]] || { echo "缺少任务快照 $launcher，请先按 docs/dlc_training.md 准备任务目录" >&2; exit 1; }
exec "${cmd[@]}"
