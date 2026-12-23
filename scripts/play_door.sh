#!/usr/bin/env bash
# Fetch the latest saved V9 policy and start direct joystick control at the passive door.
set -euo pipefail
cd "$(dirname "$0")/.."
run=20261217_201000_pm_t3_v9_flat_door_lite_16k_s0
host=${DOOR_DSW_HOST:-dsw_4090_1}
remote=/mnt/data/make/partymimic/jobs/$run/train
dir=logs/t3_depth/$run
mkdir -p "$dir"
read -r digest file < <(ssh -o ConnectTimeout=12 "$host" "cd '$remote' && f=\$(ls ckpt_??????.pt | tail -1) && test -n \"\$f\" && sha256sum \"\$f\"") || {
    echo "No checkpoint available in $remote" >&2
    exit 1
}
[[ "$file" =~ ^ckpt_[0-9]{6}\.pt$ && "$digest" =~ ^[0-9a-f]{64}$ ]]
if ! echo "$digest  $dir/$file" | sha256sum --status -c - 2>/dev/null; then
    tmp=$(mktemp "$dir/$file.XXXXXX")
    scp "$host:$remote/$file" "$tmp"
    echo "$digest  $tmp" | sha256sum -c -
    mv "$tmp" "$dir/$file"
fi
export PYTHONPATH="$PWD/src:$PWD/motion_matching:$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python -u motion_matching/play.py --depth --terrain door --ckpt "$dir/$file" --spawn 0 -.12 0 --speed .65 "$@"
