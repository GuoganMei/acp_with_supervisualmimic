#!/usr/bin/env bash
set -Eeuo pipefail
GROUP=acp_stage2_goal_xy_final_f60
RUN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR
ROOT=/mnt/data/make/partymimic
export UV_BIN="$ROOT/runtime/uv" OMP_NUM_THREADS=4
export MOTION_DIR="${ACP_GOAL_DATA:-$ROOT/jobs/20261222_173440_pm_t3_acp_stage12_mixed1h_noplan_f60_4090x1_16k_10k_s0/data/clips}"
export MOTION_INDEX_SHA256=7b4ae745ae9a59b396ac1d23087a0f050dcc76602dc678ba9da88734c8eee0c2
PARENT="${ACP_GOAL_PARENT:-$RUN_DIR/../train/last.pt}"
if [[ ${1:-} != --dry-run ]]; then
    : "${ACP_INIT_SHA256:?Pin the preceding Goal stage checkpoint}"
    export ACP_INIT_SHA256
fi
cmd=(
  bash "$RUN_DIR/source/scripts/dlc/train_t3.sh"
  --acp --acp_command goal_xy --acp_terrain_goal final --acp_stage 2 --acp_stage2_variant l_body --init "$PARENT" --acp_v5 --acp_paper_reward --v_clip 16 --wm_mirror 0
  --acp_obs_start 1000 --acp_rew_start 2500 --acp_anneal 5000 --acp_goal_warmup 500
  --acp_updates_per_24 10 --acp_planner_batch 4096 --acp_planner_chunks 8
  --acp_cmd_weight 0 --acp_replay_episodes 160 --acp_tile_episodes 12
  --enc_hidden 2048,1024,512,256 --dec_hidden 2048,1024,512,256
  --terrain --terrain_flat_split --fail_reset 0 --div_k 0 --terrain_soft 0 --reset_alloc none --start_alloc none
  --seed 0 --num_envs 4096 --iterations 10000
  --no-pi_ref_skip --interface joint --obs_err none --ref_enc mlp --amp bf16 --motion_format ordinary
  --ckpt_at 50,250,500,750,1500 --ckpt_every 500 --log_every 50
  --motor_dr --act_lag 0,2 --wrist_payload 2 --payload_p0 1 --action_noise 0.1
  --buffer_steps 512 --utd 0.4 --warmup_steps 64
  --horizon 32 --goal_frames 10 --hist 10 --gamma 0.99 --lam 0.95
  --std_scale 0.35 --wrist_kernel 0 --wrist_std_mult 0.5 --contact_reward 0 --div_tau 0
  --wm_batch 2048 --wm_hidden 1024,1024,1024 --wm_batches 5 --wm_window 8 --wm_opt muon
  --pi_batch 2048 --pi_chunks 2 --pi_opt muon --no-pi_muon_io --pi_ema 0 --sil 0 --v_gcons 0
  --critic_epochs 5 --critic_minibatches 4
  --lr 1e-4 --pi_lr_mult 0.35 --lr_decay_iters -1 --lr_decay_ret 0 --lr_decay_by 0
)
cmd+=(--acp_planner_supervision "${ACP_PLANNER_SUPERVISION:-reference}")
printf 'GROUP=%s\nMOTION_DIR=%s\nRUN_DIR=%s\n' "$GROUP" "$MOTION_DIR" "$RUN_DIR"
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $# == 1 && $1 == --dry-run ]]; then exit 0; fi
if (( $# )); then echo 'Usage: bash train.sh [--dry-run]' >&2; exit 2; fi
[[ -f "$RUN_DIR/source/scripts/dlc/train_t3.sh" ]]
exec "${cmd[@]}"
