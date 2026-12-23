"""Compare the two pinned policies and the Stage 3 tracker with the Stage 2 planner."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/acp_post"
MODELS = ("stage2", "frozen_stage2_planner", "stage3")


def goals(rows):
    hits = [r for r in rows if r["passed"]]
    return dict(total=len(rows), passed=len(hits), reached=sum(r["goal_tick"] is not None for r in rows),
                fell=sum(r["fell"] for r in rows),
                median_seconds_when_passed=median(r["goal_tick"] / 50 for r in hits) if hits else None,
                end_error_xy_m_median=median(math.dist(r["target"][:2], r["end"][:2]) for r in rows),
                passed_with_palm=sum(r["palm_ticks"] > 0 for r in hits),
                over_box=sum(bool(r["over_box"]) for r in rows))


def differences(old, new):
    pairs = list(zip(old, new, strict=True))
    diffs = [(b["goal_tick"] - a["goal_tick"]) / 50 for a, b in pairs if a["passed"] and b["passed"]]
    return dict(both=len(diffs), gain=sum(not a["passed"] and b["passed"] for a, b in pairs),
                loss=sum(a["passed"] and not b["passed"] for a, b in pairs),
                median_seconds_delta_when_both_passed=median(diffs) if diffs else None)


def contacts(rows):
    """Pool body-frame counts, including failed rollouts. No invented distance for missed targets."""
    result = {}
    for body in ("feet", "knees", "hands"):
        counts = [r["next_contact"][body] for r in rows if body in r["next_contact"]]
        truth, pred, hit, error = (sum(row[key] for row in counts)
                                   for key in ("truth", "predicted", "matched", "sum_error_m"))
        result[body] = dict(truth=truth, predicted=pred, matched=hit, precision=hit/pred if pred else None,
                            recall=hit/truth if truth else None, mean_distance_m=error/hit if hit else None)
    return result


def read_inputs(pins, goal):
    field = "validation_evaluation" if goal else "evaluation"
    suffix = "_validation" if goal else ""
    swap = REPORTS / "experiments" / f"{pins['3']['dlc_id']}_frozen_planner{suffix}.json"
    docs = [json.loads(p.read_text()) for p in (ROOT / pins["2"][field], swap, ROOT / pins["3"][field])]
    for doc, stage in zip(docs, ("2", "3", "3"), strict=True):
        if doc["sha256"] != pins[stage]["sha256"] or doc["stage"] != int(stage):
            raise ValueError("Report does not match the pinned checkpoint")
    if (docs[1].get("planner_sha256") != pins["2"]["sha256"]
            or docs[1].get("ablation") != "stage3_tracker_stage2_planner"
            or any("ablation" in docs[i] for i in (0, 2))):
        raise ValueError("Unexpected test-time planner")
    if goal:
        fields = ("terrain", "level", "seed", "boxes", "yaw", "target")
        for a, b, c in zip(*(doc["trials"] for doc in docs), strict=True):
            if not all(a[k] == b[k] == c[k] for k in fields):
                raise ValueError("Mismatched goal scenes")
    else:
        def cases(doc):
            return {k: [(t["clip"], t["start"], t["stick_speed"]) for t in v] for k, v in doc["trials"].items()}
        if (len({d["fixtures_sha256"] for d in docs}) != 1 or not cases(docs[0]) == cases(docs[1]) == cases(docs[2])):
            raise ValueError("Mismatched rollout scenes")
    return docs


def compare():
    pins = json.loads((ROOT / "configs/acp/versions.json").read_text())
    validation = read_inputs(pins, True)
    physical = read_inputs(pins, False)
    tasks = {}
    for terrain in ("flat", "box", "stairs"):
        sets = [[t for t in d["trials"] if t["terrain"] == terrain] for d in validation]
        result = {name: goals(rows) for name, rows in zip(MODELS, sets, strict=True)}
        result["stage2_to_stage3"] = differences(sets[0], sets[2])
        result["frozen_to_full_stage3"] = differences(sets[1], sets[2])
        tasks[terrain] = result
    planning = {key: {name: contacts(doc["trials"][key]) for name, doc in zip(MODELS, physical, strict=True)}
                for key in physical[0]["trials"]}
    return dict(seeds=validation[0]["seeds"], stage_2_sha256=pins["2"]["sha256"],
                stage_3_sha256=pins["3"]["sha256"], tasks=tasks, contacts=planning)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORTS / "goals_comparison.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(), indent=2, allow_nan=False) + "\n")
