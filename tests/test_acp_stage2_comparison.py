"""The release, frozen decoder, mixed and teacher runs use one immutable evaluation protocol."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from scripts.compare_acp_stage2 import (
    CONFIG, DEFAULT, REPORT, ROOT, archive, compare_score, compare_worlds, comparison, diagnostic, gait, read, select,
    summarize, supplemental, validate_goals, world_keys,
)

RAW = REPORT / "raw"


def normalized_command(script):
    out = subprocess.check_output(["bash", str(script), "--dry-run"], cwd=ROOT, text=True)
    return shlex.split(out.splitlines()[-1])[2:]


class Stage2Comparison(unittest.TestCase):
    def test_stopped_jobs_and_saved_checkpoints(self):
        cfg = read(CONFIG)
        groups = cfg["groups"]
        self.assertEqual(set(cfg["matched"]), set.intersection(*(set(m["available"]) for m in groups.values())))
        self.assertEqual(cfg["matched"], [8000, 8500])
        for group, meta in groups.items():
            run = read(RAW / f"{group}_training.json.gz")
            self.assertEqual(run["job"], meta["dlc_id"])
            self.assertEqual(run["run"], meta["run"])
            if group != "base":
                self.assertEqual(meta["status"], "Stopped")
                self.assertEqual(run["stopped_at"], meta["stopped_at"])
                self.assertTrue(run["user_stopped"])
            for key in ("args_sha256", "source_sha256", "script_sha256"):
                self.assertEqual(meta[key], run[key])
            self.assertEqual(set(run["skips"].values()), {0})
            logged = meta["last_logged_iteration"]
            self.assertEqual(meta["available"], [n for n in cfg["candidates"] if n <= logged])
            for name in ("train", "planner"):
                self.assertEqual([r["iteration"] for r in run[name]], list(range(50, logged+1, 50)))
            for n in meta["available"]:
                ck = read(REPORT / "audit" / f"{group}_{n}.json")
                p = run["planner"][n//50-1]
                self.assertEqual(ck["planner_updates"], p["planner_updates"])
                self.assertEqual(ck["accepted"], p["accepted"])
                self.assertEqual(ck["sim_steps"], run["train"][n//50-1]["sim_steps"])
                self.assertEqual(ck["parent_sha256"], cfg["preflight"]["init_sha256"])
                self.assertEqual(ck["eta_obs"], 1.)
                self.assertEqual(ck["eta_rew"], 1.)
                self.assertEqual(ck["decoder_delta"] == 0., group == "A")
                self.assertGreater(ck["planner_delta"], 0.)
                if group in ("B", "C"):
                    self.assertEqual(ck["reference_delta"] == 0., group == "C")
                    self.assertEqual(ck["alignment_samples"], ck["imagined_contact"] * 32)
                    self.assertEqual(ck["imagined_contact"], n * (1536 if group == "B" else 2048))
            self.assertEqual(ck["checkpoint"], meta["last_checkpoint"])
            self.assertEqual(ck["sha256"], meta["last_checkpoint_sha256"])

    def test_same_stage_and_launch_recipe(self):
        cfg = read(CONFIG)
        pins = read(ROOT / "configs/acp/versions.json")
        self.assertEqual(cfg["parent"], pins["1"]["run"])
        self.assertEqual(cfg["preflight"]["init_sha256"], pins["1"]["transfer_sha256"])
        self.assertEqual(cfg["groups"]["base"]["run"], pins["2"]["run"])
        self.assertEqual(cfg["common_args"], pins["2"]["args"])
        self.assertEqual(cfg["candidates"], list(range(8000, 10001, 500)))
        common = normalized_command(ROOT / pins["2"]["script"])
        source = set()
        for g, variant in zip(("base", "A", "B", "C"), (None, "freeze_decoder", "mixed", "teacher"), strict=True):
            info = cfg["groups"][g]
            self.assertEqual(info["variant"], variant)
            script = ROOT / info["script"]
            self.assertEqual(hashlib.sha256(script.read_bytes()).hexdigest(), info["script_sha256"])
            args = normalized_command(script)
            if variant:
                source.add(info["source_sha256"])
                idx = args.index("--acp_stage2_variant")
                self.assertEqual(args[idx+1], variant)
                del args[idx:idx+2]
            self.assertEqual(args, common)
            self.assertIn("jobName="+info["run"]+"&", info["url"])
            for audit in [read(REPORT / "audit" / f"{g}_500.json")] + ([info["local_check"]] if variant else []):
                self.assertEqual(audit["parent_sha256"], cfg["preflight"]["init_sha256"])
                self.assertGreater(audit["contact_delta"], 0)
                self.assertGreater(audit["planner_updates"], 0)
                self.assertEqual(audit["decoder_delta"] == 0, g == "A")
                if g in ("B", "C"):
                    self.assertEqual(audit["reference_delta"] == 0, g == "C")
                    counts = audit["physical_contact_reference"]
                    self.assertEqual(sum(sum(t) for t in counts), audit["sim_steps"])
                    self.assertTrue(all(3*r == (c if g == "B" else 0) for c, r in counts))
        self.assertEqual(len(source), 1)

    def test_score_selection_and_compression(self):
        good = [1., 1., 1.]
        self.assertAlmostEqual(compare_score(good, good, good, 1., 0.), 1.)
        self.assertAlmostEqual(compare_score([0., 0., 0.], good, good, 0., .5), .50)
        meta = read(CONFIG)["groups"]["base"]
        record = read(RAW / "base_8000.json.gz")
        row = summarize(record, meta, 8000)
        self.assertEqual(row["free"], [3, 5, 7])
        self.assertEqual(row["paired"], [15, 28, 14])
        self.assertAlmostEqual(row["flat"]["mean_speed_error"], .0513, places=4)
        self.assertEqual(row["courses"], [False]*3)
        self.assertEqual(select([dict(row, iteration=10000), row])["iteration"], 8000)
        failure = dict(row, score=1., defaults={"flat": False, "box": True, "stairs": True})
        self.assertIs(select([failure, row]), row)
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "scores.json.gz"
            archive(f, record)
            self.assertEqual(read(f), record)
            with self.assertRaises(ValueError):
                archive(f, {"score": float("nan")})
        record["tasks"]["trials"]["free_flat"][1]["stick_speed"] = .63
        with self.assertRaises(AssertionError):
            summarize(record, meta, 8000)

    def test_anchor_and_holdout_integrity(self):
        first = read(RAW / "L_16000_paired.json.gz")
        old = read(ROOT / "reports/acp_post/stage1_L_16000.json")
        self.assertEqual(old["sha256"], first["sha256"])
        for k, rows in old["trials"].items():
            for x, y in zip(rows, first["trials"][k], strict=True):
                self.assertEqual(x, {key: y[key] for key in x})
        prior = gait(first["trials"]["paired_flat"])
        self.assertAlmostEqual(prior["joint_rmse"], .07062, places=5)
        matched = diagnostic(read(RAW / "L_16000_reference-flat.json.gz"), first)
        self.assertEqual(matched["joint_rmse"], prior["joint_rmse"])
        self.assertEqual(matched["body_rmse_rad"], prior["body_rmse_rad"])
        raw = read(RAW / "base_8000.json.gz")
        oracle = read(RAW / "base_8000_reference-flat.json.gz")
        self.assertAlmostEqual(diagnostic(oracle, raw["tasks"])["joint_rmse"], .15782, places=5)
        with self.assertRaises(AssertionError):
            summarize(dict(raw, tasks=oracle), read(CONFIG)["groups"]["base"], 8000)
        doc = read(RAW / "base_8000_validation.json.gz")
        row = summarize(raw, read(CONFIG)["groups"]["base"], 8000)
        v = validate_goals(doc, row, world_keys(doc["trials"]))
        self.assertEqual(sum(r["passed"] for r in v.values()), 278)
        permuted = dict(doc, trials=doc["trials"][::-1])
        diff = compare_worlds(doc, permuted)
        self.assertTrue(all(r["gain"] == r["loss"] == 0 for r in diff.values()))
        with self.assertRaises(ValueError):
            world_keys(doc["trials"]+[doc["trials"][0]])
        permuted["trials"][0] = dict(permuted["trials"][0], yaw=.123)
        with self.assertRaises(AssertionError):
            compare_worlds(doc, permuted)
        sweep = read(RAW / "base_8000_sweep.json.gz")
        stick = read(RAW / "base_8000_stick.json.gz")
        result = supplemental(sweep, stick, row, raw["course"])
        self.assertEqual(result["sweep"]["speeds_passed"], [.75])
        self.assertEqual(result["stick"]["completed"], 8)
        self.assertEqual(stick, read(ROOT / "reports/acp_post/stage2_L_cmd_8000_stick.json"))

    def test_archived_selection_matches_audited_weights(self):
        cfg = read(CONFIG)
        results = comparison(RAW)
        self.assertEqual(read(REPORT / "comparison.json"), results)
        for group, result in results.items():
            meta = cfg["groups"][group]
            rows = result["checkpoints"]
            self.assertEqual(result["job"], meta["dlc_id"])
            self.assertEqual([r["iteration"] for r in rows], meta["available"])
            self.assertEqual(result["selected"], select(rows)["iteration"])
            shared = [r for r in rows if r["iteration"] in cfg["matched"]]
            self.assertEqual(result["selected_common"], select(shared)["iteration"])
            for row in rows:
                n = row["iteration"]
                audit = read(REPORT / "audit" / f"{group}_{n}.json")
                self.assertEqual(row["sha256"], audit["sha256"])
                if n in (*cfg["matched"], result["selected"]):
                    self.assertEqual(set(row["validation"]), set(DEFAULT))
                    self.assertEqual(row["paired_flat"]["trials"], 16)
                    self.assertEqual(row["reference_contacts_only_diagnostic"]["trials"], 16)
                    for terrain, pair in row["vs_release"].items():
                        stats = row["validation"][terrain]
                        self.assertEqual(sum(stats[k] for k in ("passed", "falls", "timed_out_before_goal",
                                                               "unstable_finish", "missed_box")), 100)
                        self.assertEqual(pair["both"] + pair["gain"], stats["passed"])
                        release = results["base"]["checkpoints"][0]["validation"][terrain]
                        self.assertEqual(pair["both"] + pair["loss"], release["passed"])

    def test_course_and_c_replays(self):
        results = read(REPORT / "comparison.json")
        courses = read(REPORT / "play.json")
        singles = read(REPORT / "C_replay.json")
        self.assertEqual(len(courses), 12)
        self.assertEqual(len(singles), 6)
        self.assertEqual({(r["group"], r["choice"]) for r in courses},
                         {(g, choice) for g in results for choice in ("8000", "8500", "best")})
        seen = set()
        for record in courses + singles:
            group, choice = record["group"], record["choice"]
            n = results[group]["selected"] if choice == "best" else int(choice)
            raw = read(RAW / f"{group}_{n}.json.gz")
            cli = shlex.split(record["command"])
            self.assertEqual(cli[:8], ["bash", "scripts/play_acp.sh", "--stage", "2",
                                       "--variant", group, "--iteration", choice])
            self.assertEqual(record["iteration"], n)
            self.assertEqual(record["sha256"], raw["tasks"]["sha256"])
            scene = cli[cli.index("--terrain")+1]
            if scene == "course":
                row = raw["course"]["trials"]["course"][0]
            else:
                self.assertEqual(group, "C")
                kind = "box" if scene == "box58" else scene
                seen.add((n, kind))
                row = raw["tasks"]["trials"]["free_"+kind][DEFAULT[kind]]
            self.assertEqual(int(cli[cli.index("--headless-steps")+1]), row["ticks"])
            self.assertEqual((record["passed"], record["evaluation"]), (row["passed"], row["end"]))
            for x, y in zip(record["end"], row["end"], strict=True):
                self.assertAlmostEqual(x, y, delta=.000051)
        self.assertEqual(seen, {(n, kind) for n in (8000, 8500) for kind in DEFAULT})

    def test_c_planner_cross_is_diagnostic_only(self):
        for policy, planner in ((8500, 8000), (8000, 8500)):
            crossed = read(RAW / f"C_{policy}_planner_{planner}.json.gz")
            original = read(RAW / f"C_{policy}.json.gz")
            other = read(RAW / f"C_{planner}.json.gz")
            self.assertEqual(crossed["ablation"], "group_C_crossed_planner")
            self.assertEqual(crossed["sha256"], original["tasks"]["sha256"])
            self.assertEqual(crossed["planner_sha256"], other["tasks"]["sha256"])
            for kind in DEFAULT:
                key = "free_"+kind
                trials = crossed["trials"][key]
                expected = original["tasks"]["trials"][key]
                for a, b in zip(trials, expected, strict=True):
                    for field in ("clip", "start", "stick_speed"):
                        self.assertEqual(a[field], b[field])
                self.assertEqual(crossed["summary"][key], [sum(t["passed"] for t in trials), len(expected)])
            self.assertEqual(crossed["summary"]["free_stairs"], [7, 7])
            with self.assertRaises(AssertionError):
                summarize(dict(original, tasks=crossed), read(CONFIG)["groups"]["C"], policy)
