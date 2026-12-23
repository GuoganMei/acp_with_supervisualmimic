#!/usr/bin/env bash
# Use the latest atomically written checkpoint unless a local --ckpt is given.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD/motion_matching:$PWD${PYTHONPATH:+:$PYTHONPATH}"
run=${ACP_RUN:-20261220_203310_pm_t3_acp_stage1_L_svmroot_stairs_4090x1_16k_s0}
host=${ACP_HOST:-dsw_4090_1}
root=/mnt/data/make/partymimic/jobs
first_future_run=20261221_230521_pm_t3_acp_stage1_single_xy_updown_future_4090x1_16k_s0
pin=
goal_file=
subdir=
data_remote=20261217_155355_pm_t3_v6_flat_box58_stairs_probe_40k_s0
if [[ ${1:-} == --goal-stage ]]; then
    stage=${2:?Use --goal-stage 1, 2 or 3}
    [[ "$stage" =~ ^[123]$ ]] || exit 2
    shift 2
    subdir=/stage$stage
    goal_data_run=
    if [[ $stage == 3 && ${1:-} != --sweep && -z ${ACP_RUN:-} ]]; then
        echo 'Select a three-stage run with --sweep G1..G9 or ACP_RUN' >&2
        exit 2
    fi
    if [[ ${1:-} == --final && ${2:-} == --sit-v2 ]]; then shift; fi
    if [[ ${1:-} == --h ]]; then
        [[ $stage == 2 && ${2:-} =~ ^H[1-7]$ ]] || { echo 'Use --goal-stage 2 --h H1..H7' >&2; exit 2; }
        choice=$(python3 - "$2" <<'PYH'
import json, sys
from pathlib import Path
cfg = json.loads(Path('configs/acp/goal_xy_stage2_h.json').read_text())
print(cfg["groups"][sys.argv[1]]["run"], Path(cfg["libraries"]["full"]["path"]).parents[1].name)
PYH
)
        read -r run goal_data_run <<< "$choice"
        subdir=
        ACP_CLIPS=${ACP_CLIPS:-tmp/acp/goal_xy_updown_f7cc6072/clips}
        shift 2
    elif [[ ${1:-} == --sweep && ${2:-} == G11 ]]; then
        [[ $stage == 1 ]] || { echo 'G11 supports Stage 1 only' >&2; exit 2; }
        run=${ACP_RUN:-20261222_141123_pm_t3_acp_stage1_G11_flat_only_xy_4090x1_16k_s0}
        subdir=
        goal_data_run=$run
        shift 2
        set -- "$@" --terrain flat
    elif [[ ${1:-} == --sweep && ${2:-} == G10 ]]; then
        case "$stage" in
            1) run=${ACP_RUN:-20261222_115151_pm_t3_acp_stage1_G10_flat_no_contact_xy_4090x1_16k_s0} ;;
            2) run=${ACP_RUN:-20261222_122458_pm_t3_acp_stage2_G10_flat_no_contact_xy_4090x1_10k_s0} ;;
            *) echo 'G10 supports Stage 1 and 2' >&2; exit 2 ;;
        esac
        subdir=
        goal_data_run=20261221_225737_pm_t3_acp_stage1_single_xy_updown_4090x1_16k_s0
        ACP_CLIPS=${ACP_CLIPS:-tmp/acp/goal_xy_updown_f7cc6072/clips}
        shift 2
    elif [[ ${1:-} == --sweep ]]; then
        [[ ${2:-} =~ ^G[1-9]$ ]] || { echo 'Expected --sweep G1..G9' >&2; exit 2; }
        choice=$(python3 - "$2" "$stage" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path('configs/acp/goal_xy_release_sweep.json').read_text())
item = cfg["groups"][sys.argv[1]]
if sys.argv[2] == "1" and "shared_stage1" in item:
    item = cfg["groups"][item["shared_stage1"]]
print(item["run"], Path(cfg["libraries"]["full"]["path"]).parents[1].name)
PY
)
        read -r run goal_data_run <<< "$choice"
        ACP_CLIPS=${ACP_CLIPS:-tmp/acp/goal_xy_updown_f7cc6072/clips}
        shift 2
    elif [[ ${1:-} == --single ]]; then
        [[ $stage == 1 ]] || { echo 'Use --goal-stage 1 for a single contact tracker' >&2; exit 2; }
        case ${2:-} in
            base) run=${ACP_RUN:-20261221_225737_pm_t3_acp_stage1_single_xy_updown_4090x1_16k_s0} ;;
            future) run=${ACP_RUN:-$first_future_run} ;;
            dagger-only) run=${ACP_RUN:-20261222_000627_pm_t3_acp_stage1_dagger_only_direct1024_xy_4090x1_16k_s0} ;;
            dagger-rl) run=${ACP_RUN:-20261222_000627_pm_t3_acp_stage1_dagger_rl_direct1024_xy_4090x1_16k_s0} ;;
            *) echo 'Use --single base, future, dagger-only or dagger-rl' >&2; exit 2 ;;
        esac
        shift 2
        subdir=
        # Standalone Stage 1 jobs share an immutable XY up/down library.
        ACP_CLIPS=${ACP_CLIPS:-tmp/acp/goal_xy_updown_f7cc6072/clips}
    elif [[ ${1:-} == --sit-v2 ]]; then
        shift
        run=${ACP_RUN:-20261221_192037_pm_t3_acp_stage12_goal_xy_final_sitv2_4090x1_16k_10k_s0}
    elif [[ ${1:-} == --final ]]; then
        shift
        run=${ACP_RUN:-20261221_173720_pm_t3_acp_stage12_goal_xy_final_four_4090x1_16k_10k_s0}
    else
        run=${ACP_RUN:-20261221_170648_pm_t3_acp_stage12_goal_xy_four_4090x1_16k_10k_s0}
    fi
    data_remote=${goal_data_run:-$run}
    if [[ ${1:-} == --iteration ]]; then
        [[ ${2:-} =~ ^[0-9]{1,6}$ ]] || { echo 'Expected a Goal iteration number' >&2; exit 2; }
        printf -v goal_file 'ckpt_%06d.pt' "$((10#$2))"
        shift 2
        if [[ " $* " == *" --ckpt "* || " $* " == *" --ckpt="* ]]; then
            echo 'Choose either an iteration or an explicit --ckpt' >&2
            exit 2
        fi
    fi
    if [[ ${1:-} == --paired ]]; then
        shift
    elif [[ $stage != 1 && " $* " != *" --acp-free "* ]]; then
        set -- --acp-free "$@"
    fi
    ACP_CLIPS=${ACP_CLIPS:-tmp/dlc/$run/data/clips}
elif [[ ${1:-} == --stage ]]; then
    stage=${2:?Use --stage 1, 2 or 3}
    shift 2
    [[ "$stage" =~ ^[123]$ ]] || { echo 'Use --stage 1, 2 or 3' >&2; exit 2; }
    variant=
    iteration=8000
    if [[ ${1:-} == --variant ]]; then
        [[ $stage == 2 ]] || { echo 'Comparison runs require --stage 2' >&2; exit 2; }
        variant=${2:?Use --variant base, A, B or C}
        shift 2
        if [[ ${1:-} == --iteration ]]; then
            iteration=${2:?Use a matched iteration or best}
            shift 2
        fi
        if [[ " $* " == *" --ckpt "* || " $* " == *" --ckpt="* ]]; then
            echo 'Choose a comparison run or an explicit --ckpt' >&2
            exit 2
        fi
    fi
    selection=$(python3 - "$stage" "$variant" "$iteration" <<'PY'
import json, sys
from pathlib import Path
stage, variant, iteration = sys.argv[1:]
if variant:
    registry = json.loads(Path("configs/acp/stage2_variants.json").read_text())
    if variant not in registry["groups"]:
        raise SystemExit("Available comparisons: base, A, B, C")
    meta = registry["groups"][variant]
    root = Path("reports/acp_stage2_variants")
    if iteration == "best":
        results = json.loads((root / "comparison.json").read_text())[variant]
        if results["job"] != meta["dlc_id"]:
            raise SystemExit("Mismatched comparison job")
        iteration = str(results["selected"])
    if iteration not in {str(n) for n in meta["available"]}:
        raise SystemExit("No verified checkpoint for this comparison")
    row = json.loads((root / "audit" / f"{variant}_{iteration}.json").read_text())
    if str(row["iteration"]) != iteration or row["variant"] != (meta["variant"] or "base"):
        raise SystemExit("Unexpected audit record for this comparison")
    print(meta["run"], row["checkpoint"], row["sha256"])
    sys.exit(0)
pin = json.loads(Path("configs/acp/versions.json").read_text()).get(stage)
if pin is None:
    raise SystemExit("No qualified checkpoint for this stage")
print(pin["run"], pin["checkpoint"], pin["sha256"])
PY
)
    read -r run pin digest <<< "$selection"
    [[ "$pin" =~ ^ckpt_[0-9]+\.pt$ && "$digest" =~ ^[a-f0-9]{64}$ ]] || exit 2
    if [[ ${1:-} == --paired ]]; then
        shift
    elif [[ $stage != 1 && " $* " != *" --acp-free "* ]]; then
        set -- --acp-free "$@"
    fi
fi
dir=logs/acp/"$run$subdir"
clips=${ACP_CLIPS:-tmp/acp/mixed/clips}
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
cache_weight() {
    local name=$1 sha=$2 tmp="$dir/$1.part.$$"
    if echo "$sha  $dir/$name" | sha256sum -c --status 2>/dev/null; then return 0; fi
    if scp "$host:$root/$run$subdir/train/$name" "$tmp" && echo "$sha  $tmp" | sha256sum -c -; then
        mv "$tmp" "$dir/$name"
    else
        rm -f "$tmp"
        return 1
    fi
}
if [[ " $* " != *" --acp-free "* && ! -s "$clips/terrain.json" && " $* " != *" --clips "* && " $* " != *" --clips="* ]]; then
    mkdir -p "$clips"
    rsync -a "$host:$root/$data_remote/data/clips/" "$clips/"
fi
if [[ " $* " != *" --ckpt "* && " $* " != *" --ckpt="* ]]; then
    mkdir -p "$dir"
    if [[ -n "$pin" ]]; then
        row="$digest  $pin"
    elif [[ -n "$goal_file" ]]; then
        row=$(ssh -o ConnectTimeout=10 "$host" "cd '$root/$run$subdir/train' && sha256sum '$goal_file'" || true)
    else
        row=$(ssh -o ConnectTimeout=10 "$host" "cd '$root/$run$subdir/train' && f=\$(ls ckpt_*.pt | sort | tail -1) && test -n \"\$f\" && sha256sum \"\$f\"" || true)
    fi
    if [[ "$row" =~ ^([a-f0-9]{64})[[:space:]]+(ckpt_[0-9]+\.pt)$ ]]; then
        digest=${BASH_REMATCH[1]}
        file=${BASH_REMATCH[2]}
        cache_weight "$file" "$digest"
    elif [[ -n "$goal_file" ]]; then
        file=$goal_file
        [[ -s "$dir/$file" ]] || { echo "$run$subdir/$file is not available" >&2; exit 1; }
        echo "Using the requested cached $file" >&2
    else
        file=$(find "$dir" -maxdepth 1 -name 'ckpt_*.pt' -printf '%f\n' | sort | tail -1)
        [[ -n "$file" ]] || { echo "No checkpoint yet for $run" >&2; exit 1; }
        echo "Remote unavailable, using cached $file" >&2
    fi
    # The first Future run predates saving the readout in Play checkpoints.
    # Only the final policy has a matching full snapshot. Play also verifies
    # its iteration and each policy tensor before using the readout.
    if [[ $run == "$first_future_run" && $file == ckpt_016000.pt ]]; then
        full=$(ssh -o ConnectTimeout=10 "$host" "cd '$root/$run/train' && sha256sum last.pt" || true)
        if [[ "$full" =~ ^([a-f0-9]{64})[[:space:]]+last\.pt$ ]]; then
            cache_weight last.pt "${BASH_REMATCH[1]}" || echo "Could not fetch the optional prediction weights" >&2
        fi
    fi
    set -- --ckpt "$dir/$file" "$@"
fi
cmd=(motion_matching/play.py --acp --clips "$clips" "$@")
if [[ -x ${ACP_PYTHON:-.venv/bin/python} ]]; then
    exec "${ACP_PYTHON:-.venv/bin/python}" -u "${cmd[@]}"
fi
exec uv run --locked --no-install-project python -u "${cmd[@]}"
