#!/usr/bin/env bash
# PartyMimic only. One allocation and a distinct output directory for each stage.
set -Eeuo pipefail
job=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:-}
[[ $# == 0 || ( $# == 1 && "$mode" == --dry-run ) ]] || exit 2
start=1
parent=
if [[ -f "$job/shared_stage1" ]]; then
    start=2
    read -r parent < "$job/shared_stage1"
    [[ "$parent" = /*/stage1 && "$parent" != "$job/stage1" ]]
fi
if [[ "$mode" != --dry-run ]]; then
    (set -o noclobber; : > "$job/started")
    trap 'code=$?; printf "%s\n" "$code" > "$job/exit_code"' EXIT
fi
for ((s=start;s<=3;s++)); do
    dst="$job/stage$s"
    if ((s > 1)); then
        export ACP_GOAL_PARENT="$parent/train/last.pt"
        if [[ "$mode" != --dry-run ]]; then
            [[ $(<"$parent/exit_code") == 0 && -s "$ACP_GOAL_PARENT" ]]
            sha256sum "$ACP_GOAL_PARENT" > "$dst/parent.sha256"
            if [[ "$s" == 2 && -f "$job/shared_stage1" ]]; then
                cmp "$job/shared_stage1.sha256" "$dst/parent.sha256"
            fi
            read -r ACP_INIT_SHA256 _ < "$dst/parent.sha256"
            export ACP_INIT_SHA256
        fi
    fi
    if [[ "$mode" == --dry-run ]]; then
        bash "$dst/train.sh" --dry-run
    else
        ln -s ../source "$dst/source"
        echo "$s" > "$job/current_stage"
        echo "Starting PartyMimic stage $s at $(date -u)"
        bash "$dst/train.sh"
        [[ $(<"$dst/exit_code") == 0 && -s "$dst/train/last.pt" ]]
    fi
    parent=$dst
done
