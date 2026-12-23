"""Check Stage 2 branch isolation, planner progress, and transfer back to contact-only Play."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from partymimic.acp.planner import ContactActor, Planner, schedules
from partymimic.networks import Critic


def max_delta(first, second, prefix):
    keys = [k for k in second if k.startswith(prefix)]
    if not keys:
        raise ValueError(f"No tensors for {prefix}")
    return max(float((second[k] - first[k]).abs().max()) for k in keys)


def audit(parent, checkpoint, progress_dir, previous=None, *, in_progress=False):
    anchor = torch.load(parent, map_location="cpu", weights_only=True)
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    base = anchor["pi"]
    pi = model["pi"]
    cfg = model["args"]
    variant = cfg.get("acp_stage2_variant", "base")
    assert variant in ("base", "freeze_decoder", "mixed", "teacher", "l_body")
    assert cfg["acp_stage"] == 2 and anchor["iteration"] == 16000 and anchor["args"]["acp_svm_goal"]
    assert model["args"]["robot"] == "t3_27dof" and not model["args"]["acp_dual_encoder"]
    assert not any(k.startswith(("enc.", "goal_norm.")) for k in pi)
    from partymimic.acp.commands import width
    dim = width(model["args"].get("acp_command", "velocity"))
    assert dim == width(anchor["args"].get("acp_command", "velocity"))
    forward = cfg.get("acp_forward_view", False)
    z = cfg.get("acp_latent_dim", 32)
    assert z == anchor["args"].get("acp_latent_dim", 32)
    ContactActor(dim, latent_dim=z, forward_view=forward).load_state_dict(pi, strict=True)
    Planner(dim, forward_view=forward).load_state_dict(model["planner"], strict=True)
    Critic(len(anchor["critic"]["norm.mean"])).load_state_dict(model["critic"], strict=True)
    for group in ("pi", "planner", "critic", "wm", "acp_reference", "acp_branch_critic"):
        assert all(t.isfinite().all() for t in model.get(group, {}).values()), group
    assert max_delta(base, pi, "obs_norm.") == 0
    report = dict(variant=variant, checkpoint=checkpoint.name, iteration=model["iteration"],
                  sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                  decoder_delta=max_delta(base, pi, "dec."), contact_delta=max_delta(base, pi, "contact_encoder."),
                  wm_delta=max_delta(anchor["wm"], model["wm"], "net."),
                  critic_delta=max_delta(anchor["critic"], model["critic"], "net."))
    assert report["contact_delta"] > 0 and report["wm_delta"] > 0 and report["critic_delta"] > 0
    assert (report["decoder_delta"] == 0) == (variant == "freeze_decoder")
    if variant in ("teacher", "mixed"):
        ref = model["acp_reference"]
        assert set(ref) == {k for k in base if k.startswith(("enc.", "goal_norm."))}
        report["reference_delta"] = max_delta(base, ref, "enc.")
        assert (report["reference_delta"] == 0) == (variant == "teacher")
        assert max_delta(base, ref, "goal_norm.") == 0
    else:
        assert "acp_reference" not in model
    if variant == "mixed":
        report["critic_indicator_norm"] = float(model["acp_branch_critic"]["net.0.weight"][:, -1].norm())
        assert report["critic_indicator_norm"] > 0
        dim = len(anchor["critic"]["norm.mean"])
        trained, exported = Critic(dim + 1), Critic(dim)
        trained.load_state_dict(model["acp_branch_critic"], strict=True)
        exported.load_state_dict(model["critic"], strict=True)
        with torch.no_grad():
            features = torch.randn(32, dim, generator=torch.Generator().manual_seed(0))
            features = features * exported.norm.std() + exported.norm.mean
            contact = torch.cat((features, torch.zeros(32, 1)), -1)
            torch.testing.assert_close(exported(features), trained(contact), rtol=1e-4, atol=1e-4)
    else:
        assert "acp_branch_critic" not in model
    if previous is not None:
        earlier = torch.load(previous, map_location="cpu", weights_only=True)
        assert earlier["args"] == cfg and earlier["iteration"] < model["iteration"]
        report["planner_since"] = earlier["iteration"]
        report["planner_delta"] = max_delta(earlier["planner"], model["planner"], "attention.")
        assert report["planner_delta"] > 0
    upto = model["iteration"]
    with (progress_dir/"train_log.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["iteration"]) <= upto]
    with (progress_dir/"planner.jsonl").open() as stream:
        events = [r for r in map(json.loads, stream) if r["iteration"] <= upto]
    assert int(rows[-1]["iteration"]) == events[-1]["iteration"] == upto
    assert [int(r["iteration"]) for r in rows] == [r["iteration"] for r in events]
    last = 0
    for event in events:
        n = event["iteration"]
        assert 0 < n-last <= cfg["log_every"]
        eta = schedules(n-1, cfg["acp_obs_start"], cfg["acp_rew_start"], cfg["acp_anneal"])
        assert all(math.isclose(event[name], val, abs_tol=1e-7)
                   for name, val in zip(("eta_obs", "eta_rew"), eta, strict=True))
        assert event.get("variant", "base") == variant
        if variant in ("mixed", "teacher"):
            assert event["imagined_ref"] + event["imagined_contact"] == cfg["pi_batch"] * (n-last)
            assert all(math.isfinite(event[k]) for k in ("latent_mse_flat","latent_mse_obstacle","contact_return"))
            if variant == "mixed":
                assert math.isfinite(event["reference_return"])
        last = n
    assert all(math.isfinite(float(r[k])) for r in rows for k in ("pi_loss", "pi_gradnorm", "wm_loss", "v_loss"))
    report["skips"] = {k: sum(int(float(r[k])) for r in rows) for k in ("wm_skip", "v_skip", "nonfinite")}
    report["skips"]["planner"] = sum(r["planner_skipped"] for r in events)
    assert not report["skips"]["nonfinite"] and not report["skips"]["planner"]
    report["sim_steps"] = int(rows[-1]["sim_steps"])
    assert report["sim_steps"] == model["sim_steps"]
    report.update({k: events[-1][k] for k in ("eta_obs", "eta_rew", "accepted", "planner_updates")})
    if not in_progress:
        assert report["eta_obs"] == report["eta_rew"] == 1. and report["planner_updates"] > 0
    assert all(report[k] == model["acp_state"][k] for k in ("eta_obs", "eta_rew", "accepted"))
    assert report["planner_updates"] == model["acp_state"]["updates"]
    if variant in ("mixed", "teacher"):
        for r in events:
            assert r["variant"] == variant and r["alignment_samples"] == cfg["horizon"] * r["imagined_contact"]
            assert r["imagined_ref"] * 3 == (r["imagined_contact"] if variant == "mixed" else 0.)
            assert math.isclose(r["latent_weight_obstacle"], .1 - .08 * r["eta_obs"])
            assert r["latent_weight_flat"] == .1
            for c, ref in r["physical_contact_reference"]:
                assert (3*ref == c if variant == "mixed" else ref == 0) and c > 0
        physical = torch.tensor([r["physical_contact_reference"] for r in events]).sum(0)
        assert physical.sum() == report["sim_steps"], (physical, report["sim_steps"])
        report["physical_contact_reference"] = physical.tolist()
        for key in ("imagined_contact", "imagined_ref", "alignment_samples"):
            report[key] = int(sum(r[key] for r in events))
        assert report["imagined_contact"] + report["imagined_ref"] == cfg["pi_batch"] * upto
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--progress-dir", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--in-progress", action="store_true",
                        help="Verify an early checkpoint against its scheduled handover fractions")
    args = parser.parse_args()
    torch.set_num_threads(1)
    doc = audit(args.parent, args.checkpoint, args.progress_dir or args.checkpoint.parent, args.previous,
                in_progress=args.in_progress)
    print(json.dumps(doc, allow_nan=False))
    if args.output:
        args.output.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
