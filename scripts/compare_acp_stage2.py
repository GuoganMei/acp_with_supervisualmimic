"""Recompute matched Stage 2 scores from archived or freshly generated rollout JSONs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

if __package__:
    from .compare_acp_planners import differences, contacts
else:
    from compare_acp_planners import differences, contacts

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/acp_stage2_variants"
CONFIG = ROOT / "configs/acp/stage2_variants.json"
FIXTURES = ROOT / "configs/acp/eval_cases.json"
TERRAINS = ("flat", "box", "stairs")
DEFAULT = {"flat": 2, "box": 2, "stairs": 3}
SPEEDS = {"flat": [.4, .65, .85, 1.1, 1.4], "box": [.35, .55, .7, .9, 1.1],
          "stairs": [.62] * 7}
RISES = [10, 12, 14, 15, 16, 18, 20]


def read(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())


def archive(path, doc):
    """Compressed JSON, with no local path or wall time in the gzip header."""
    path.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(data, mtime=0))


def gait(rows):
    """Equal weight per trajectory. Report missing cadence or stance samples explicitly."""
    def average(items):
        values = [x for x in items if x is not None]
        return mean(values) if values else None

    gait_rows = [r["gait"] for r in rows]
    result = dict(trials=len(rows),
                  mean_speed_error=mean(r["speed_error"] for r in rows),
                  mean_slip=average(r["slip_m_s"] for r in gait_rows),
                  mean_p95_slip=average(r["slip_p95_m_s"] for r in gait_rows),
                  no_stance=sum(r["slip_m_s"] is None for r in gait_rows),
                  cadence=average(r["cadence_spm"] for r in gait_rows),
                  no_cadence=sum(r["cadence_spm"] is None for r in gait_rows),
                  double_support=mean(r["double_support"] for r in gait_rows),
                  flight=mean(r["flight"] for r in gait_rows),
                  alternation=average(r["alternating"] / (r["footfalls"]-1)
                                      for r in gait_rows if r["footfalls"] >= 2))
    if "joint_rmse" in rows[0]:
        result.update(joint_rmse=mean(r["joint_rmse"] for r in rows),
                      pose_rmse=mean(r["mean_pose_rmse_rad"] for r in gait_rows),
                      amplitude_rmse=mean(r["joint_std_rmse_rad"] for r in gait_rows),
                      xy_error=mean(r["xy_error_m"] for r in rows))
        biases = {k: mean(r["joint_bias_rad"][k] for r in gait_rows) for k in gait_rows[0]["joint_bias_rad"]}
        assert len(biases) == 27
        result["largest_offsets_rad"] = dict(sorted(biases.items(), key=lambda item: -abs(item[1]))[:5])
        result["body_rmse_rad"] = {k: mean(r["body_rmse_rad"][k] for r in gait_rows)
                                   for k in ("legs", "waist", "arms")}
    else:
        result.update(mean_lateral=mean(r["lateral"] for r in rows),
                      worst_lateral=max(r["lateral"] for r in rows),
                      mean_heading_error=mean(r["heading_error"] for r in rows))
    return result


def compare_score(free, paired, goals, course, speed_error):
    """Protocol in docs/t3_acp_stage2_variants.md. Default scene count takes priority."""
    return (.35 * mean(free) + .30 * mean(paired) + .20 * mean(goals) + .10 * course
            + .05 * max(0., 1. - speed_error / .25))


def summarize(record, meta, iteration):
    tasks, goals, course = (record[k] for k in ("tasks", "goals", "course"))
    for d in (tasks, goals, course):
        assert "ablation" not in d and not d.get("quick")
        assert d["stage"] == 2 and d["iteration"] == iteration and d["sha256"] == tasks["sha256"]
    assert Path(tasks["ckpt"]).parent.name == meta["run"] and course["ckpt"] == tasks["ckpt"]
    assert Path(tasks["ckpt"]).name == goals["checkpoint"] == f"ckpt_{iteration:06}.pt"
    assert tasks["fixtures_sha256"] == hashlib.sha256(FIXTURES.read_bytes()).hexdigest()
    assert goals["seed"] == 2719 and len(goals["trials"]) == 30
    assert {(r["terrain"], r["level"]) for r in goals["trials"]} == {(k,l) for k in TERRAINS for l in range(10)}
    tr = tasks["trials"]
    fixture = read(FIXTURES)
    for kind in TERRAINS:
        expected = ([(t[0], t[1]) for t in fixture["flat"]] if kind == "flat" else
                    [(name, 0) for name in fixture[kind]])
        assert [(r["clip"], r["start"]) for r in tr["paired_"+kind]] == expected
        assert [r["stick_speed"] for r in tr["free_"+kind]] == SPEEDS[kind]
    assert [r["clip"] for r in tr["free_stairs"]] == [f"stairs_{cm}" for cm in RISES]
    defaults = {k: tr["free_"+k][i]["passed"] for k, i in DEFAULT.items()}
    free, paired = [], []
    for label, stats, counts in (("free", free, (5,5,7)), ("paired", paired, (16,32,14))):
        for k, n in zip(TERRAINS, counts, strict=True):
            key = f"{label}_{k}"
            count = sum(row["passed"] for row in tr[key])
            assert tasks["summary"][key] == [count, n] and len(tr[key]) == n
            stats.append(count)
    guided = [sum(t["passed"] for t in goals["trials"] if t["terrain"] == k) for k in TERRAINS]
    routes = course["trials"]["course"]
    assert [t["stick_speed"] for t in routes] == [.7, .85, .95]
    assert all(r["clip"] == "stairs_15" and r["start"] == 0 for r in routes)
    successes = [r["passed"] for r in routes]
    flat = gait(tr["free_flat"])
    score = compare_score([a/b for a,b in zip(free, [5,5,7])], [a/b for a,b in zip(paired, [16,32,14])],
                          [x/10 for x in guided], mean(successes), flat["mean_speed_error"])
    return dict(iteration=iteration, sha256=tasks["sha256"], defaults=defaults, score=score, free=free, paired=paired,
                goals=guided, courses=successes, flat=flat, paired_flat=gait(tr["paired_flat"]),
                box_side_m=mean(abs(r["end"][1]) for r in tr["free_box"]),
                box_palms=sum(r["palm_ticks"] > 0 for r in tr["free_box"]),
                planned_feet=contacts(tr["paired_flat"])["feet"],
                planned_hands=contacts(tr["paired_box"])["hands"])


def select(rows):
    return max(rows, key=lambda x: (sum(x["defaults"].values()), x["score"], -x["iteration"]))


def world_keys(rows):
    keys = {(r["seed"], r["level"], r["terrain"]): (r["boxes"], r["target"], r["yaw"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate seed, level or terrain")
    return keys


def validate_goals(doc, row, worlds):
    assert "ablation" not in doc and doc["stage"] == 2 and doc["sha256"] == row["sha256"]
    assert doc["iteration"] == row["iteration"] and doc["seeds"] == list(range(7100, 7110))
    assert world_keys(doc["trials"]) == worlds
    out = {}
    for k in TERRAINS:
        trials = [r for r in doc["trials"] if r["terrain"] == k]
        assert len(trials) == 100
        passes = [r for r in trials if r["passed"]]
        assert all(r["passed"] == (not r["fell"] and r["settled_ticks"] >= 20 and (k != "box" or r["over_box"]))
                   for r in trials)
        assert all(r["fell"] or r["ticks"] == 750 for r in trials)
        remaining = [r for r in trials if not r["fell"] and not r["passed"]]
        # Mutually exclusive. Reaching the goal once does not guarantee a stable finish.
        timeout = sum(r["goal_tick"] is None for r in remaining)
        unstable = sum(r["goal_tick"] is not None and r["settled_ticks"] < 20 for r in remaining)
        missed = sum(k == "box" and not r["over_box"] and r["settled_ticks"] >= 20 for r in remaining)
        assert timeout + unstable + missed == len(remaining)
        out[k] = dict(passed=len(passes), falls=sum(r["fell"] for r in trials),
                      timed_out_before_goal=timeout, unstable_finish=unstable, missed_box=missed,
                      median_seconds=median(r["goal_tick"] for r in passes)/50 if passes else None,
                      passed_with_palm=sum(r["palm_ticks"] > 0 for r in passes))
    return out


def supplemental(sweep, stick, row, course):
    """Report additional speeds and all three input axes without selecting on these results."""
    for d in (sweep, stick):
        assert "ablation" not in d and not d.get("quick")
        assert d["stage"] == 2 and d["iteration"] == row["iteration"] and d["sha256"] == row["sha256"]
    routes = sweep["trials"]["course"]
    speeds = [r["stick_speed"] for r in routes]
    assert speeds == [i/100 for i in range(50, 111, 5)]
    assert all(r["clip"] == "stairs_15" and r["start"] == 0 for r in routes)
    assert [routes[speeds.index(s)] for s in (.70, .85, .95)] == course["trials"]["course"]
    passes = [r["stick_speed"] for r in routes if r["passed"]]
    # A diagonal exit can trigger the landing detector without clearing the
    # entire box in bounds. Only count a successful landing after a valid crossing.
    assert all(not r["passed"] or (r["over_box"] and r["landed"]) for r in routes)
    landed = [r for r in routes if r["over_box"] and r["landed"]]
    valid = [r for r in stick["trials"] if r["ticks"] == 500]
    assert [r["cmd"] for r in stick["trials"]] == [
        [.85, 0., 0.], [.55, .28, 0.], [.55, -.28, 0.], [.60, 0., .5],
        [.60, 0., -.5], [0., .3, 0.], [0., -.3, 0.], [-.4, 0., 0.]]
    return dict(sweep=dict(speeds_passed=passes, crossed=sum(r["over_box"] for r in routes),
                           crossed_and_landed=len(landed), reached_top=sum(r["top_ticks"] > 0 for r in landed),
                           passed=len(passes)),
                stick=dict(completed=len(valid),
                           error=[mean(abs(r["response"][i]-r["cmd"][i]) for r in valid)
                                  for i in range(3)] if valid else None,
                           released=[mean(abs(r["release"][i]) for r in valid)
                                     for i in range(3)] if valid else None))


def diagnostic(reference, tasks):
    """Paired ground-truth contact plans are never valid deployment results."""
    assert reference["ablation"] == "privileged_flat_reference_contacts" and not reference["quick"]
    assert reference["force_sensor"] == "peak_net"
    assert all(reference[k] == tasks[k] for k in ("stage", "iteration", "sha256", "fixtures_sha256"))
    assert set(reference["trials"]) == {"paired_flat"}
    actual, oracle = (d["trials"]["paired_flat"] for d in (tasks, reference))
    assert len(actual) == len(oracle) == 16
    assert all((x["clip"], x["start"]) == (y["clip"], y["start"]) for x, y in zip(actual, oracle, strict=True))
    if tasks["stage"] == 1:
        assert all((x["end"], x["joint_rmse"]) == (y["end"], y["joint_rmse"])
                   for x, y in zip(actual, oracle, strict=True))
    return dict(gait(oracle), passed=sum(r["passed"] for r in oracle))


def compare_worlds(baseline, current):
    """Count paired gains and losses in each terrain. Never assume file order is identical."""
    def index(doc, kind):
        return {(r["seed"], r["level"]): r for r in doc["trials"] if r["terrain"] == kind}

    assert world_keys(baseline["trials"]) == world_keys(current["trials"])
    output = {}
    for kind in TERRAINS:
        ref, now = index(baseline, kind), index(current, kind)
        output[kind] = differences(ref.values(), (now[key] for key in ref))
    return output


def paired_flat_differences(baseline, current):
    """Count lower errors on identical complete clips, including failures."""
    a, b = (d["tasks"]["trials"]["paired_flat"] for d in (baseline, current))
    for rows in (a, b):
        assert [[r["clip"], r["start"], r["ticks"]] for r in rows] == read(FIXTURES)["flat"]
    fields = {
        "joint_rmse": lambda r: r["joint_rmse"],
        "arm_rmse": lambda r: r["gait"]["body_rmse_rad"]["arms"],
        "leg_rmse": lambda r: r["gait"]["body_rmse_rad"]["legs"],
        "pose_rmse": lambda r: r["gait"]["mean_pose_rmse_rad"],
        "slip": lambda r: r["gait"]["slip_m_s"],
    }
    return {name: sum(get(y) < get(x) for x, y in zip(a, b, strict=True)) for name, get in fields.items()}


def pack_group(directory, group, source, *, extra=False):
    """Pack one whole selection grid, then optionally pack its independent validation."""
    cfg = read(CONFIG)
    meta = cfg["groups"][group]
    candidates = []
    for n in meta["available"]:
        prefix = f"{group}_{n}"
        path = directory / f"{prefix}.json.gz"
        if not extra:
            record = {k: read(source / f"{prefix}_{k}.json") for k in ("tasks", "goals", "course")}
            candidates.append(summarize(record, meta, n))
            archive(path, record)
        else:
            candidates.append(summarize(read(path), meta, n))
    best = select(candidates)
    if extra:
        for n in sorted({*cfg["matched"], best["iteration"]}):
            for k in ("sweep", "stick", "validation", "reference-flat"):
                name = f"{group}_{n}_{k}.json"
                archive(directory / (name+".gz"), read(source / name))
    return best


def comparison(directory):
    cfg = read(CONFIG)
    results = {}
    anchor = read(directory / "base_8000_validation.json.gz")
    worlds = world_keys(anchor["trials"])
    assert len(worlds) == 300
    goals = read(directory / "base_8000.json.gz")["goals"]["trials"]
    targets = [(x["terrain"], x["level"], x["target"], x["boxes"], x["yaw"]) for x in goals]
    def validation(group, n):
        return read(directory / f"{group}_{n}_validation.json.gz")
    for group in ("base", "A", "B", "C"):
        meta = cfg["groups"][group]
        records = {n: read(directory / f"{group}_{n}.json.gz") for n in meta["available"]}
        rows = [summarize(record, meta, n) for n, record in records.items()]
        best = select(rows)
        common = select([r for r in rows if r["iteration"] in cfg["matched"]])
        for row in rows:
            n = row["iteration"]
            trials = records[n]["goals"]["trials"]
            assert [(x["terrain"], x["level"], x["target"], x["boxes"], x["yaw"]) for x in trials] == targets
            if n in (*cfg["matched"], best["iteration"]):
                data = validation(group, n)
                row["validation"] = validate_goals(data, row, worlds)
                row["reference_contacts_only_diagnostic"] = diagnostic(
                    read(directory / f"{group}_{n}_reference-flat.json.gz"), records[n]["tasks"])
                row.update(supplemental(read(directory / f"{group}_{n}_sweep.json.gz"),
                                        read(directory / f"{group}_{n}_stick.json.gz"), row, records[n]["course"]))
                row["vs_release"] = compare_worlds(anchor, data)
                if group != "base" and n in cfg["matched"]:
                    row["vs_same_iteration"] = compare_worlds(validation("base", n), data)
                    row["paired_flat_better_than_same_iteration"] = paired_flat_differences(
                        read(directory / f"base_{n}.json.gz"), records[n])
                if group != "base" and n == best["iteration"]:
                    row["vs_selected"] = compare_worlds(validation("base", results["base"]["selected"]), data)
        results[group] = dict(job=meta["dlc_id"], selected=best["iteration"],
                              selected_common=common["iteration"], checkpoints=rows)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=REPORT/"raw")
    parser.add_argument("--output", type=Path, default=REPORT/"comparison.json")
    parser.add_argument("--pack", choices=("base", "A", "B", "C"), help="Import fresh results from --source")
    parser.add_argument("--source", type=Path, default=ROOT/"tmp/acp/variants/eval")
    parser.add_argument("--extra", action="store_true", help="Pack the validation, sweep and stick results")
    args = parser.parse_args()
    if args.pack:
        chosen = pack_group(args.directory, args.pack, args.source, extra=args.extra)
        print(args.pack, chosen["iteration"], chosen["score"])
        raise SystemExit(0)
    if args.extra:
        parser.error("--extra requires --pack")
    results = comparison(args.directory)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    for name, outcome in results.items():
        print(name, outcome["job"], outcome["selected"])
