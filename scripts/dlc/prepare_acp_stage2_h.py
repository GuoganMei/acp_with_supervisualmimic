"""Materialize a pinned standalone H job from the G3 Stage 2 recipe. Never submit."""

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/acp/goal_xy_stage2_h.json"
REMOTE = "/mnt/data/make/partymimic"


def materialize(cfg, group, job):
    exp = cfg["groups"][group]
    data = cfg["libraries"][exp["library"]]
    base = ROOT / cfg["base"]["script"]
    if hashlib.sha256(base.read_bytes()).hexdigest() != cfg["base"]["sha256"]:
        raise ValueError(f"Changed G3 Stage 2 recipe {base}")
    if not re.fullmatch("H[1-7]", group) or ("_stage2_" + group + "_") not in exp["run"]:
        raise ValueError("Unexpected H study name")
    if (group in ("H3", "H7")) != (exp["library"] == "starts"):
        raise ValueError("Unexpected H study library")
    body = base.read_text().replace('"${ACP_PLANNER_SUPERVISION:-reference}"', "reference")
    for key, value in (
        ("GROUP", "acp_xy_stage2_" + group),
        ("export MOTION_DIR", data["path"]),
        ("export MOTION_INDEX_SHA256", data["index_sha256"]),
        ("PARENT", cfg["parent"]["path"]),
    ):
        body, matches = re.subn(f"^{key}=.*$", f"{key}={shlex.quote(value)}", body, flags=re.MULTILINE)
        assert matches == 1
    body = body.replace("export RUN_DIR\n", f"export RUN_DIR\nexport ACP_INIT_SHA256={cfg['parent']['sha256']}\n")
    if "pi_lr_mult" in exp:
        assert group == "H7" and body.count("--pi_lr_mult 0.35") == 1
        body = body.replace("--pi_lr_mult 0.35", f"--pi_lr_mult {exp['pi_lr_mult']}")
    args = ["--acp_latent_dim", str(cfg["latent_dim"]), "--acp_h_study", group]
    for key in ("model_batch", "model_horizon", "ratio", "progress", "unlock"):
        if key in exp:
            args.extend(["--acp_h_" + key, str(exp[key])])
    marker = "printf 'GROUP="
    assert body.count(marker) == 1 and "--acp_stage 2 " in body and "--acp_stage 3" not in body
    body = body.replace(marker, f"cmd+=({shlex.join(args)})\n" + marker)
    yaml = (ROOT / "configs/dlc/t3_4090.yaml").read_text()
    yaml = yaml.replace("__RUN_ID__", exp["run"]).replace("__REMOTE_ROOT__", REMOTE)
    job.mkdir(parents=True, exist_ok=False)
    (job / "train.sh").write_text(body)
    (job / "job.yaml").write_text(yaml)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/dlc")
    parser.add_argument("groups", nargs="*")
    opts = parser.parse_args()
    cfg = json.loads(opts.config.read_text())
    for group in opts.groups or cfg["groups"]:
        print(materialize(cfg, group, opts.output / cfg["groups"][group]["run"]))
