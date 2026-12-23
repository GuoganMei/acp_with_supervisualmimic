#!/usr/bin/env bash
set -Eeuo pipefail
GROUP=acp_xy_G10_stage1_all_flat_right_foot
RUN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR
ROOT=/mnt/data/make/partymimic
export UV_BIN="$ROOT/runtime/uv" OMP_NUM_THREADS=4
export MOTION_DIR=/mnt/data/make/partymimic/datasets/t3_acp_xy_h_starts_d6f856e503d4/clips
export MOTION_INDEX_SHA256=d6f856e503d49acf355290bfabb0bf6b720c3d9d470a2c21c271ab90df500852
cmd=(
  bash "$RUN_DIR/source/scripts/dlc/train_t3.sh"
  --acp --acp_command goal_xy --acp_terrain_goal final --acp_dual_encoder --acp_latent_weight 0.1 --acp_v5 --acp_svm_goal --acp_paper_reward --acp_hybrid_reward --acp_surface_support --acp_label_weight 2.5 --v_clip 10 --wm_mirror 0
  --enc_hidden 2048,1024,512,256 --dec_hidden 2048,1024,512,256 --acp_episode_csi
  --terrain --terrain_flat_split --fail_reset 0 --div_k 0 --terrain_soft 0 --reset_alloc none --start_alloc none
  --seed 0 --num_envs 4096 --iterations 16000
  --no-pi_ref_skip --interface joint --obs_err none --ref_enc mlp --amp bf16 --motion_format ordinary
  --ckpt_at 50,250,500,750,1500 --ckpt_every 1000 --log_every 50
  --motor_dr --act_lag 0,2 --wrist_payload 2 --payload_p0 1 --action_noise 0.1
  --buffer_steps 1000 --utd 0.4 --warmup_steps 64
  --horizon 32 --goal_frames 10 --hist 10 --gamma 0.99 --lam 0.95
  --std_scale 0.35 --wrist_kernel 0 --wrist_std_mult 0.5 --contact_reward 0 --div_tau 0
  --wm_batch 2048 --wm_hidden 1024,1024,1024 --wm_batches 5 --wm_window 8 --wm_opt muon
  --pi_batch 2048 --pi_chunks 2 --pi_opt muon --no-pi_muon_io --pi_ema 0 --sil 0 --v_gcons 0
  --critic_epochs 5 --critic_minibatches 4
  --lr 2e-4 --pi_lr_mult 1 --lr_decay_iters -1 --lr_decay_ret 0 --lr_decay_by 0
)
cmd+=(--acp_latent_dim 32 --acp_flat_no_contact --acp_forward_starts --acp_right_foot_start --acp_all_flat_starts)
printf 'GROUP=%s\nMOTION_DIR=%s\nRUN_DIR=%s\n' "$GROUP" "$MOTION_DIR" "$RUN_DIR"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $# == 1 && $1 == --dry-run ]]; then exit 0; fi
if (( $# )); then echo 'Usage: bash train.sh [--dry-run]' >&2; exit 2; fi
[[ -f "$RUN_DIR/source/scripts/dlc/train_t3.sh" ]]
exec "${cmd[@]}"
