"""Materialize immutable PartyMimic stage scripts. This script never submits a job."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/acp/goal_xy_release_sweep.json"
REMOTE = "/mnt/data/make/partymimic"


def materialize(cfg, group, job):
    exp = cfg["groups"][group]
    shared = exp.get("shared_stage1")
    job.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ROOT / "configs/dlc/t3_acp_xy_release_chain.sh", job / "train.sh")
    if shared:
        parent = cfg["groups"][shared]
        assert all(exp[k] == parent[k] for k in ("latent_dim", "stage1_library"))
        (job / "shared_stage1").write_text(f"{REMOTE}/jobs/{parent['run']}/stage1\n")
    for stage in range(2 if shared else 1, 4):
        name = exp["stage1_library"] if stage == 1 else cfg["post_library"]
        data = cfg["libraries"][name]
        base = cfg["stages"][str(stage)]
        file = ROOT / base["script"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != base["sha256"]:
            raise ValueError(f"Changed release recipe {file}")
        body = file.read_text()
        args = ["--acp_latent_dim", str(exp["latent_dim"])]
        if stage == 1 and name != "full":
            args.extend(["--acp_stage1_subset", name])
        if stage == 2:
            # Pin the release supervision instead of inheriting a shell override.
            body = body.replace('"${ACP_PLANNER_SUPERVISION:-reference}"', 'reference')
            if "goal_progress_weight" in exp:
                args.extend(["--acp_goal_progress_weight", str(exp["goal_progress_weight"])])
            if exp.get("flat_reference_reward"):
                args.append("--acp_flat_reference_reward")
            if "flat_teacher_weight" in exp:
                args.extend(["--acp_flat_teacher_weight", str(exp["flat_teacher_weight"])])
        if stage > 1 and exp.get("forward_view"):
            args.append("--acp_forward_view")
        if stage == 3:
            args.extend(["--acp_terrain_goal", cfg["terrain_goal"]])
        for key, value in (("GROUP", f"acp_xy_{group}_stage{stage}"),
                           ("export MOTION_DIR", data["path"]),
                           ("export MOTION_INDEX_SHA256", data["index_sha256"])):
            body, matches = re.subn(f"^{key}=.*$", f"{key}={shlex.quote(value)}", body, flags=re.M)
            assert matches == 1
        marker = "printf 'GROUP="
        assert body.count(marker) == 1
        body = body.replace(marker, f"cmd+=({shlex.join(args)})\n" + marker)
        stage_dir = job / f"stage{stage}"
        stage_dir.mkdir()
        (stage_dir / "train.sh").write_text(body)
    yaml = (ROOT / "configs/dlc/t3_4090.yaml").read_text()
    yaml = yaml.replace("__RUN_ID__", exp["run"]).replace("__REMOTE_ROOT__", REMOTE)
    (job / "job.yaml").write_text(yaml)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/dlc")
    parser.add_argument("--release-run", help="Build a fresh three-stage release using the current Goal XY library")
    parser.add_argument("groups", nargs="*")
    options = parser.parse_args()
    config = json.loads(options.config.read_text())
    if options.release_run:
        if options.groups or options.config != CONFIG or not re.fullmatch(r"[A-Za-z0-9_-]+", options.release_run):
            parser.error("--release-run needs a standalone run name and the default recipe")
        defaults = json.loads((ROOT / "configs/acp/goal_xy_defaults.json").read_text())
        config["post_library"] = "f60"
        config["libraries"]["f60"] = defaults
        release = defaults["release"]
        config["libraries"]["full"] = release["stage1_data"]
        config["groups"] = {"release": dict(run=options.release_run, latent_dim=release["latent_dim"],
                                            stage1_library="full")}
    for name in options.groups or config["groups"]:
        print(materialize(config, name, options.output / config["groups"][name]["run"]))
