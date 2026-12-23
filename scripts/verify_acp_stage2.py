"""Replay the archived Stage 2 cases locally with no GUI and no training."""
import argparse
import hashlib
import json
import os
import subprocess
from types import SimpleNamespace

import numpy as np

if __package__:
    from .compare_acp_stage2 import CONFIG, DEFAULT, REPORT, ROOT, read
else:
    from compare_acp_stage2 import CONFIG, DEFAULT, REPORT, ROOT, read


def checkpoint(group, n):
    run = read(CONFIG)["groups"][group]["run"]
    audit = read(REPORT / "audit" / f"{group}_{n}.json")
    path = ROOT / "logs/acp" / run / audit["checkpoint"]
    if audit["iteration"] != n or hashlib.sha256(path.read_bytes()).hexdigest() != audit["sha256"]:
        raise ValueError(f"Wrong checkpoint for {group} at {n}")
    return path, audit["sha256"]


def play(group, choice, n, terrain, row):
    _, digest = checkpoint(group, n)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ACP_PYTHON", "ACP_RUN", "ACP_CLIPS")}
    env.update(ACP_HOST="local-cache-only.invalid", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MUJOCO_GL="egl")
    cli = ["bash", "scripts/play_acp.sh", "--stage", "2", "--variant", group, "--iteration", choice,
           "--terrain", terrain, "--headless-steps", str(row["ticks"])]
    out = subprocess.check_output(cli, env=env, text=True, cwd=ROOT)
    if f"{n} planner {row['clip']} {row['ticks']} load N" not in out:
        raise ValueError(f"Unexpected Play scene or checkpoint for {cli}")
    end = np.fromstring(out.rsplit("base [", 1)[-1].split("]")[0], sep=" ")
    np.testing.assert_allclose(end, row["end"], rtol=0, atol=.000051)
    print(group, n, choice, terrain, end, flush=True)
    return dict(group=group, choice=choice, iteration=n, sha256=digest, command=" ".join(cli),
                end=end.tolist(), evaluation=row["end"], passed=row["passed"])


def verify_play():
    checks = []
    for group, result in read(REPORT / "comparison.json").items():
        for choice in ("8000", "best", "8500"):
            n = result["selected"] if choice == "best" else int(choice)
            course = read(REPORT / "raw" / f"{group}_{n}.json.gz")["course"]
            checks.append(play(group, choice, n, "course", course["trials"]["course"][0]))
    scenes = []
    for n in (8500, 8000):
        tasks = read(REPORT / "raw" / f"C_{n}.json.gz")["tasks"]
        for kind, i in DEFAULT.items():
            terrain = "box58" if kind == "box" else kind
            scenes.append(play("C", str(n), n, terrain, tasks["trials"]["free_"+kind][i]))
    for name, rows in (("play", checks), ("C_replay", scenes)):
        (REPORT / f"{name}.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


def verify_crossed_planners():
    import torch
    from eval_acp_tasks import KINDS, Player, cases, score

    torch.set_num_threads(1)
    with torch.inference_mode():
        for policy, planner in ((8500, 8000), (8000, 8500)):
            path, digest = checkpoint("C", policy)
            other, other_digest = checkpoint("C", planner)
            doc = read(REPORT / "raw" / f"C_{policy}_planner_{planner}.json.gz")
            if (doc["sha256"], doc["planner_sha256"]) != (digest, other_digest):
                raise ValueError("Mismatched policy and planner")
            p = Player(SimpleNamespace(ckpt=path, terrain="flat", start_frame=0, clips=None, clip=None,
                                       acp_free=True, acp_encoder="contact"))
            p.planner.load_state_dict(torch.load(other, weights_only=True, map_location="cpu")["planner"])
            trials = {"free_"+k: [] for k in KINDS}
            for name, start, length, speed in cases(p):
                p.box = min(2, len(p.mapping[name]))
                p.index = p.clips[p.box].index(name)
                p.speed = speed
                p.load(start)
                trials["free_"+KINDS[p.box]].append(score(p, length, gait=True))
            if trials != doc["trials"]:
                raise ValueError(f"Crossed rollout changed at {policy}, {planner}")
            print(policy, planner, doc["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-c", action="store_true", help="Check the two C planner swaps instead of Play")
    if parser.parse_args().cross_c:
        verify_crossed_planners()
    else:
        verify_play()
