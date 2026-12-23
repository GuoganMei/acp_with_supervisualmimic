#!/usr/bin/env bash
set -Eeuo pipefail
GROUP=box58_mm
RUN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR
ROOT=/mnt/data/make/partymimic
export UV_BIN="$ROOT/runtime/uv" OMP_NUM_THREADS=4
export MOTION_DIR="$RUN_DIR/data/clips"
export MOTION_INDEX_SHA256=e7fb6ba49df250655447ea8414027311c3270414e5980921fa681d473b3c35a1
FLAT="$ROOT/jobs/20261216_154427_pm_t3_flat_velocity_4090x1_32k_s0/train/ckpt_010000.pt"
WM="$ROOT/jobs/20261215_221130_pm_t3_4090_mm50h25_soma06x25_stairs50_joint_320k_heftarm_push6_s0/train/ckpt_320000.pt"
cmd=(
  bash "$RUN_DIR/source/scripts/dlc/train_t3.sh"
  --depth --depth_flat_init "$FLAT" --depth_wm_init "$WM"
  --terrain --terrain_flat_split --fail_reset 0.25 --div_k 24 --terrain_soft 0 --reset_alloc none --start_alloc none
  --seed 0 --num_envs 4096 --iterations 16000 --velocity_align 0.1
  --no-pi_ref_skip --interface joint --obs_err none --ref_enc mlp --amp bf16 --motion_format ordinary
  --enc_hidden 1024,512,256 --dec_hidden 1024,512,256
  --ckpt_at 250,500,750,1500 --ckpt_every 1000 --log_every 50
  --motor_dr --act_lag 0,2 --wrist_payload 2 --payload_p0 1 --action_noise 0.06
  --buffer_steps 512 --utd 0.4 --warmup_steps 64
  --horizon 32 --goal_frames 10 --hist 10 --gamma 0.99 --lam 0.95
  --std_scale 0.5 --contact_reward 0.25 --div_tau 0
  --wm_batch 2048 --wm_batches 5 --wm_window 8 --wm_opt muon
  --pi_batch 2048 --pi_opt muon --pi_ema 0.995 --sil 1
  --critic_epochs 5 --critic_minibatches 4
  --lr 2.5e-4 --pi_lr_mult 1 --lr_decay_iters 20000 --lr_decay_ret 0 --lr_decay_by 0
)
printf 'GROUP=%s\nMOTION_DIR=%s\nRUN_DIR=%s\n' "$GROUP" "$MOTION_DIR" "$RUN_DIR"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $# == 1 && $1 == --dry-run ]]; then exit 0; fi
if (( $# )); then echo 'Usage: bash train.sh [--dry-run]' >&2; exit 2; fi
[[ -s "$FLAT" && -s "$WM" && -f "$RUN_DIR/source/scripts/dlc/train_t3.sh" ]]
exec "${cmd[@]}"
