#!/usr/bin/env bash
# A single DLC allocation with two disjoint run directories and one immutable snapshot.
set -Eeuo pipefail
job="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Current scripts pin their own dataset. Archived four-task scripts use the job-local copy.
run_stage() {
    local script="$job/stage$1/train.sh"
    shift
    if grep -q '^GROUP=.*_four$' "$script"; then
        ACP_GOAL_DATA="$job/data/clips" bash "$script" "$@"
    else
        bash "$script" "$@"
    fi
}
export ACP_GOAL_PARENT="$job/stage1/train/last.pt"
if [[ ${1:-} == --dry-run ]]; then
    for stage in 1 2; do
        run_stage "$stage" --dry-run
    done
    exit 0
fi
[[ $# == 0 ]]
for stage in 1 2; do
    ln -s ../source "$job/stage$stage/source"
done
run_stage 1
sha256sum "$ACP_GOAL_PARENT" > "$job/stage2/parent.sha256"
read -r ACP_INIT_SHA256 _ < "$job/stage2/parent.sha256"
export ACP_INIT_SHA256
run_stage 2
