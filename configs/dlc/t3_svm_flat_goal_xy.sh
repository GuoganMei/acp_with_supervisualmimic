#!/usr/bin/env bash
set -Eeuo pipefail
GROUP=svm_flat_goal_xy
RUN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR
ROOT=/mnt/data/make/partymimic
export UV_BIN="$ROOT/runtime/uv" OMP_NUM_THREADS=4
export MOTION_DIR=/mnt/data/make/partymimic/jobs/20261222_141123_pm_t3_acp_stage1_G11_flat_only_xy_4090x1_16k_s0/data/clips
export MOTION_INDEX_SHA256=209b4e8e300d75e2ee963bfc0f06c0b53ccf6d7dea5f6e3fd078d8b32f3af207
cmd=(
  bash "$RUN_DIR/source/scripts/dlc/train_t3.sh"
  --depth --depth_cnn --depth_goal_xy --depth_resolution 48x32
  --terrain --depth_flat_only --depth_zero_terrain --uniform_bins --fail_reset 0 --div_k 0 --terrain_soft 0 --reset_alloc none --start_alloc none
  --seed 0 --num_envs 4096 --iterations 16000 --velocity_align 0.1
  --no-pi_ref_skip --interface joint --obs_err none --ref_enc mlp --amp bf16 --motion_format ordinary
  --enc_hidden 2048,1024,512,256 --dec_hidden 2048,1024,512,256
  --ckpt_at 250,500,750,1500 --ckpt_every 1000 --log_every 50
  --motor_dr --act_lag 0,2 --wrist_payload 2 --payload_p0 1 --action_noise 0.1
  --buffer_steps 1000 --utd 0.4 --warmup_steps 64
  --horizon 32 --goal_frames 10 --hist 10 --gamma 0.99 --lam 0.95
  --std_scale 0.5 --contact_reward 0.25 --div_tau 0
  --wm_batch 2048 --wm_hidden 1024,1024,1024 --wm_batches 5 --wm_window 8 --wm_opt muon
  --pi_batch 2048 --pi_chunks 2 --pi_opt muon --no-pi_muon_io --pi_ema 0 --sil 0 --v_gcons 0
  --critic_epochs 5 --critic_minibatches 4
  --lr 2e-4 --pi_lr_mult 1 --lr_decay_iters -1 --lr_decay_ret 0 --lr_decay_by 0
)
printf 'GROUP=%s\nMOTION_DIR=%s\nRUN_DIR=%s\n' "$GROUP" "$MOTION_DIR" "$RUN_DIR"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $# == 1 && $1 == --dry-run ]]; then exit 0; fi
if (( $# )); then echo 'Usage: bash train.sh [--dry-run]' >&2; exit 2; fi
[[ -f "$RUN_DIR/source/scripts/dlc/train_t3.sh" ]]
exec "${cmd[@]}"
