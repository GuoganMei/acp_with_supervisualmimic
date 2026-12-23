#!/usr/bin/env bash
# Small T3_27 experiment using the fixed local clips, separate from the three DLC jobs.
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
resolution=${1:-32x18}
case "$resolution" in 32x18|87x58) ;; *) echo "Expected 32x18 or 87x58" >&2; exit 2 ;; esac
if (( $# > 2 )) || [[ -n ${2:-} && $2 != --dry-run ]]; then
    echo 'Usage: bash scripts/train_depth_local.sh [32x18|87x58] [--dry-run]' >&2
    exit 2
fi
recipe=${RECIPE:-logs/t3_depth/local_recipe}
out=${OUT:-logs/t3_depth/runs/$(date +%Y%m%d_%H%M%S)_$resolution}
export PM_LAZY_FK=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
cmd=(
    .venv/bin/python -u -m partymimic.train
    --robot t3_27dof --motion_dir "$recipe/data/clips" --log_dir "$out"
    --depth --depth_resolution "$resolution" --terrain --terrain_flat_split
    --depth_flat_init "$recipe/flat_010000.pt" --depth_wm_init "$recipe/terrain_320000.pt"
    --depth_flat_teacher "$recipe/flat_010000.pt" --depth_distill_weight 1.5
    --seed 0 --iterations 6000 --ckpt_every 500 --ckpt_at 250,750 --log_every 50
    --num_envs 128 --buffer_steps 512 --warmup_steps 64 --horizon 8
    --pi_batch 128 --wm_batch 128 --wm_batches 2 --goal_frames 10 --hist 10
    --amp bf16 --enc_hidden 1024,512,256 --dec_hidden 1024,512,256
    --motor_dr --act_lag 0,2 --wrist_payload 2 --payload_p0 1 --action_noise 0
    --lr 0.0002 --pi_lr_mult 1 --contact_reward .25 --fail_reset .25
    --lr_decay_iters 9000 --lr_decay_ret 0 --lr_decay_by 0 --motion_format ordinary --velocity_align .1
)
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ ${2:-} == --dry-run ]]; then exit 0; fi
if [[ -e "$out" ]]; then echo "Choose a fresh OUT directory. Found $out" >&2; exit 1; fi
(cd "$recipe" && sha256sum --check --quiet sha256sums)
exec "${cmd[@]}"
