"""Pinned PartyMimic ACP versions can be checked without access to GPU or DLC."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import unittest

from scripts.compare_acp_planners import compare

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/acp_post"


def scenarios(data):
    return {(t["terrain"], t["level"], t["seed"]): (t["boxes"], t["target"], t["yaw"])
            for t in data["trials"]}


class Versions(unittest.TestCase):
    def test_pins_and_parents(self):
        releases = json.loads((ROOT / "configs/acp/versions.json").read_text())
        self.assertEqual(sorted(releases), [str(i+1) for i in range(len(releases))])
        self.assertEqual(releases["1"]["dlc_id"], 47532)
        for stage, r in releases.items():
            with self.subTest(stage=stage):
                for key in ("script", "args"):
                    self.assertEqual(hashlib.sha256((ROOT / r[key]).read_bytes()).hexdigest(), r[key+"_sha256"])
                for key in ("source_sha256", "sha256", "transfer_sha256"):
                    self.assertRegex(r[key], "^[0-9a-f]{64}$")
                config = json.loads((ROOT / r["args"]).read_text())
                self.assertEqual(config["robot"], "t3_27dof")
                self.assertEqual(config.get("acp_stage", 1), int(stage))
                self.assertTrue(config["acp"])
                self.assertEqual(config["acp_dual_encoder"], stage == "1")
                evaluation = json.loads((ROOT / r["evaluation"]).read_text())
                self.assertNotIn("ablation", evaluation)
                self.assertEqual(evaluation["stage"], int(stage))
                self.assertEqual(evaluation["sha256"], r["sha256"])
                self.assertEqual(evaluation["fixtures_sha256"],
                                 hashlib.sha256((ROOT / "configs/acp/eval_cases.json").read_bytes()).hexdigest())
                self.assertFalse(evaluation["quick"])
                self.assertEqual(f"ckpt_{evaluation['iteration']:06d}.pt", r["checkpoint"])
                self.assertEqual(Path(evaluation["ckpt"]).parent.name, r["run"])
                self.assertGreaterEqual(config["iterations"], evaluation["iteration"])
                for group, trials in evaluation["trials"].items():
                    self.assertEqual(evaluation["summary"][group], [sum(x["passed"] for x in trials), len(trials)])
                command = subprocess.check_output(["bash", str(ROOT/r["script"]), "--dry-run"], text=True)
                if stage == "1":
                    self.assertIsNone(config["init"])
                    self.assertNotIn("--acp_stage ", command)
                    continue
                parent = releases[str(int(stage)-1)]
                self.assertTrue(config["init"].endswith(f"/{parent['run']}/train/{parent['transfer_checkpoint']}"))
                script = (ROOT / r["script"]).read_text()
                self.assertEqual(re.search("ACP_INIT_SHA256=([0-9a-f]{64})", script)[1], parent["transfer_sha256"])
                self.assertIn(f"--acp_stage {stage} ", command)
                self.assertIn(config["init"], command)
                for terrain, count, paired_count, default in (
                        ("flat", 5, 16, 2), ("box", 5, 32, 2), ("stairs", 7, 14, 3)):
                    free = evaluation["trials"]["free_"+terrain]
                    paired = evaluation["trials"]["paired_"+terrain]
                    self.assertEqual((len(free), len(paired)), (count, paired_count))
                    self.assertTrue(free[default]["passed"])
                    self.assertTrue(any(t["passed"] for t in paired))
                goals = json.loads((ROOT / r["goal_evaluation"]).read_text())
                self.assertNotIn("ablation", goals)
                self.assertEqual(goals["sha256"], r["sha256"])
                self.assertEqual(goals["stage"], int(stage))
                self.assertEqual(goals["seed"], 2719)
                self.assertEqual(goals["checkpoint"], r["checkpoint"])
                self.assertEqual(len(goals["trials"]), 30)
                for terrain in ("flat", "box", "stairs"):
                    trials = [t for t in goals["trials"] if t["terrain"] == terrain]
                    self.assertEqual(sorted(t["level"] for t in trials), list(range(10)))
                    self.assertEqual(goals["summary"][terrain]["passed"], sum(t["passed"] for t in trials))
                for extra in ("stick", "holdout", "course"):
                    report = json.loads((ROOT / r[extra+"_evaluation"]).read_text())
                    self.assertNotIn("ablation", report)
                    self.assertEqual(report["sha256"], r["sha256"])
                    self.assertEqual(report["iteration"], evaluation["iteration"])
                    self.assertEqual(report["stage"], int(stage))
                    if extra == "holdout":
                        self.assertEqual(report["seed"], 48391)
                        self.assertEqual(len(report["trials"]), 30)
                    if extra == "course":
                        self.assertEqual(len(report["trials"]["course"]), 3)
                    if extra == "stick":
                        self.assertEqual(len(report["trials"]), 8)

    def test_same_validation_worlds(self):
        releases = json.loads((ROOT / "configs/acp/versions.json").read_text())
        worlds = None
        for stage, r in releases.items():
            if stage == "1":
                continue
            data = json.loads((ROOT / r["validation_evaluation"]).read_text())
            self.assertNotIn("ablation", data)
            self.assertEqual(data["stage"], int(stage))
            self.assertEqual(data["sha256"], r["sha256"])
            self.assertEqual(data["checkpoint"], r["checkpoint"])
            self.assertEqual(data["seeds"], list(range(7100, 7110)))
            self.assertEqual(len(data["trials"]), 300)
            cases = scenarios(data)
            self.assertEqual(set(cases), {(kind, level, seed) for kind in ("flat", "box", "stairs")
                                          for level in range(10) for seed in data["seeds"]})
            if worlds is not None:
                self.assertEqual(worlds, cases)
            worlds = cases
            for kind, counts in data["summary"].items():
                trials = [t for t in data["trials"] if t["terrain"] == kind]
                self.assertEqual(counts["count"], 100)
                self.assertEqual(counts["passed"], sum(t["passed"] for t in trials))
                for t in trials:
                    self.assertEqual(t["passed"], not t["fell"] and t["settled_ticks"] >= 20
                                     and (kind != "box" or t["over_box"]))

    def test_play_matches_independent_rollouts(self):
        releases = json.loads((ROOT / "configs/acp/versions.json").read_text())
        play = json.loads((REPORTS / "play_free.json").read_text())
        self.assertEqual(len(play), 8)
        for stage in ("2", "3"):
            r = releases[stage]
            free = json.loads((ROOT / r["evaluation"]).read_text())["trials"]
            course = json.loads((ROOT / r["course_evaluation"]).read_text())["trials"]
            for scene, trial in (("flat", free["free_flat"][2]), ("box58", free["free_box"][2]),
                                 ("stairs", free["free_stairs"][3]), ("course", course["course"][0])):
                with self.subTest(stage=stage, scene=scene):
                    command = (f"bash scripts/play_acp.sh --stage {stage} --terrain {scene}"
                               f" --headless-steps {trial['ticks']}")
                    row, = (x for x in play if x["command"] == command)
                    self.assertEqual(row["stage"], int(stage))
                    self.assertEqual(row["sha256"], r["sha256"])
                    self.assertEqual(row["passed"], trial["passed"])
                    self.assertEqual(row["evaluation"], trial["end"])
                    for actual, expected in zip(row["end"], trial["end"], strict=True):
                        self.assertAlmostEqual(actual, expected, delta=1e-4)

    def test_planner_comparison(self):
        releases = json.loads((ROOT / "configs/acp/versions.json").read_text())
        data = {f"stage{s}": json.loads((ROOT / releases[s]["validation_evaluation"]).read_text())
                for s in ("2", "3")}
        prefix = f"{releases['3']['dlc_id']}_frozen_planner"
        for suffix in (".json", "_validation.json"):
            swapped = json.loads((REPORTS / "experiments" / (prefix + suffix)).read_text())
            self.assertEqual(swapped["ablation"], "stage3_tracker_stage2_planner")
            self.assertEqual(swapped["sha256"], releases["3"]["sha256"])
            self.assertEqual(swapped["planner_sha256"], releases["2"]["sha256"])
            if suffix == "_validation.json":
                self.assertEqual(scenarios(swapped), scenarios(data["stage3"]))
                data["frozen_stage2_planner"] = swapped
        results = json.loads((REPORTS / "goals_comparison.json").read_text())
        self.assertEqual(compare(), results)
        for s in ("2", "3"):
            self.assertEqual(results[f"stage_{s}_sha256"], releases[s]["sha256"])
        for terrain in ("flat", "box", "stairs"):
            summary = results["tasks"][terrain]
            times = {}
            for model, report in data.items():
                trials = [t for t in report["trials"] if t["terrain"] == terrain]
                times[model] = {(t["level"], t["seed"]): t["goal_tick"] for t in trials if t["passed"]}
                self.assertEqual(len(trials), 100)
                self.assertEqual(summary[model]["passed"], len(times[model]))
                self.assertEqual(summary[model]["passed_with_palm"],
                                 sum(t["passed"] and t["palm_ticks"] > 0 for t in trials))
            for prior, comparison in (("stage2", "stage2_to_stage3"),
                                      ("frozen_stage2_planner", "frozen_to_full_stage3")):
                both = times[prior].keys() & times["stage3"].keys()
                self.assertEqual(summary[comparison]["both"], len(both))
                delta = median((times["stage3"][k] - times[prior][k]) / 50 for k in both)
                self.assertAlmostEqual(summary[comparison]["median_seconds_delta_when_both_passed"], delta)

    def test_finished_jobs(self):
        releases = json.loads((ROOT / "configs/acp/versions.json").read_text())
        for stage in ("2", "3"):
            r = releases[stage]
            args = json.loads((ROOT / r["args"]).read_text())
            job = json.loads((REPORTS / "experiments" / f"{r['dlc_id']}.json").read_text())
            self.assertEqual(job["job_name"], r["run"])
            self.assertEqual(job["exit_code"], 0)
            self.assertEqual(job["iterations"], args["iterations"])
            self.assertEqual(job["start_from"], args["init"])
            self.assertEqual(job["parent_sha256"], releases[str(int(stage)-1)]["transfer_sha256"])
            self.assertEqual(job["train_sha256"], r["script_sha256"])
            for key in ("source_sha256", "args_sha256"):
                self.assertEqual(job[key], r[key])
            rows = job["by_checkpoint"]
            self.assertEqual([x["iteration"] for x in rows], list(range(500, job["iterations"]+1, 500)))
            for row in rows:
                self.assertEqual(sum(n for _, n in row["successes"].values()), 79)
                self.assertEqual(sum(t["count"] for t in row["goals"].values()), 30)
                self.assertEqual(row["course"][1], 3)
            chosen, = (x for x in rows if x["sha256"] == r["sha256"])
            self.assertEqual((chosen["eta_obs"], chosen["eta_rew"]), (1., 1.))
            self.assertTrue(all(chosen["default_cases"].values()))
            for key, field in (("evaluation", "successes"), ("goal_evaluation", "goals")):
                self.assertEqual(chosen[field], json.loads((ROOT / r[key]).read_text())["summary"])
            if stage == "3":
                self.assertFalse(job["goal_failed_windows"])
                self.assertGreater(job["goal_steps_min_per_log"], 0)
                self.assertEqual(job["goal_steps"] + job["skips"]["goal_critic"],
                                 job["iterations"] * args["critic_minibatches"] * args["critic_epochs"])
