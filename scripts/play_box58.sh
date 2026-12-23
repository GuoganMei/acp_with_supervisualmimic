#!/usr/bin/env bash
# Fetch only the completed box58 run, then open the D435 controller in MuJoCo.
set -euo pipefail
cd "$(dirname "$0")/.."
run=20261217_121230_pm_t3_depth_box58_v4_4090x1_16k_s0
file=ckpt_016000.pt
wait_minutes=480
if [[ ${1:-} == --v6 ]]; then
    run=20261217_155355_pm_t3_v6_flat_box58_stairs_probe_40k_s0
    file=ckpt_040000.pt
    wait_minutes=2880
    shift
elif [[ ${1:-} == --v4 ]]; then
    run=20261217_133651_pm_t3_box58_v4_probe_cnn_40k_s0
    file=ckpt_040000.pt
    wait_minutes=2880
    shift
elif [[ ${1:-} == --v3 ]]; then
    run=20261217_132646_pm_t3_box58_v3_flat_teacher_16k_s0
    shift
elif [[ ${1:-} == --v2 ]]; then
    run=20261217_122730_pm_t3_depth_box58_v2_mm_4090x1_16k_s0
    shift
fi
host=${BOX_DSW_HOST:-dsw_4090_1}
remote=/mnt/data/make/partymimic/jobs/$run
local_dir=logs/t3_depth/$run
mkdir -p "$local_dir"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=20 -o ServerAliveCountMax=3)
if [[ ! -s "$local_dir/$file" ]]; then
    echo "Waiting for $run / $file"
    for ((attempt=0; attempt<wait_minutes; attempt++)); do
        if result=$(ssh "${ssh_opts[@]}" "$host" "cd '$remote' || exit 1
            if test -s exit_code; then
                if test \"\$(cat exit_code)\" = 0 && test -s train/$file; then
                    sha256sum train/$file
                else echo failed; fi
            else echo running; fi"); then
            if [[ "$result" == failed ]]; then
                echo "Training exited without a successful final checkpoint. Check $remote/stdout.log" >&2
                exit 1
            fi
            if [[ "$result" =~ ^([a-f0-9]{64})[[:space:]] ]]; then
                digest=${BASH_REMATCH[1]}
                if scp "${ssh_opts[@]}" "$host:$remote/train/$file" "$local_dir/$file.part.$$" &&
                    echo "$digest  $local_dir/$file.part.$$" | sha256sum -c -; then
                    mv "$local_dir/$file.part.$$" "$local_dir/$file"
                    break
                fi
            fi
        fi
        sleep 60
    done
fi
test -s "$local_dir/$file" || { echo 'Checkpoint wait timed out' >&2; exit 1; }
export PYTHONPATH="$PWD/src:$PWD/motion_matching:$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python -u motion_matching/play.py --depth --terrain box58 --ckpt "$local_dir/$file" "$@"
