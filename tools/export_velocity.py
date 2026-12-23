"""Extract the T3 velocity or D435 actor from a PartyMimic checkpoint, with optional verified ONNX."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from partymimic.env import CONTROL_DT
from partymimic.robot import get_robot
from partymimic.velocity import VelocityActor


def verify_onnx(actor, path, cases):
    import onnx
    from onnx.reference import ReferenceEvaluator

    names = ["proprio_history", "velocity_command"]
    if len(cases[0]) == 3:
        names.append("depth_m")
    torch.onnx.export(actor, cases[0], path, input_names=names, output_names=["action"], opset_version=17, dynamo=False)
    model = onnx.load(path)
    onnx.checker.check_model(model)
    if [v.name for v in model.graph.input] != names:
        raise ValueError(f"Expected only {names}")
    evaluator = ReferenceEvaluator(model)
    for inputs in cases:
        (result,) = evaluator.run(None, {k: v.numpy() for k, v in zip(names, inputs, strict=True)})
        np.testing.assert_allclose(result, actor(*inputs).numpy(), rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def export(checkpoint, out, onnx=False, depth=False):
    if out.suffix != ".pt" or checkpoint.resolve() == out.resolve():
        raise ValueError("Choose a new .pt path for the exported policy")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor_type = VelocityActor
    if depth:
        from partymimic import d435
        from partymimic.depth import DepthActor

        actor_type = DepthActor
    actor = actor_type.from_checkpoint(ck)
    if not all(torch.isfinite(v).all() for v in actor.state_dict().values()):
        raise ValueError("Non-finite actor weights")
    config = {k: ck["args"][k] for k in ("robot", "hist", "velocity", "dec_hidden")}
    if depth:
        config["depth"] = True
        if actor.depth_cnn:
            config.update(depth_cnn=True,enc_hidden=ck["args"]["enc_hidden"])
        if actor.depth_zero_terrain:
            config["depth_zero_terrain"] = True
        config["depth_resolution"] = actor.vision.resolution
        if actor.depth_terrain_cmd:
            config["depth_terrain_cmd"] = True
        h, w = d435.RESOLUTIONS[actor.vision.resolution]
    small = {"pi": actor.state_dict(), "args": config, "iteration": ck["iteration"]}
    robot = get_robot(config["robot"])
    spec = {
        "robot": robot.name,
        "iteration": ck["iteration"],
        "control_dt_s": CONTROL_DT,
        "dtype": "float32",
        "proprio_history": [1, actor.hist, 87],
        "order": "oldest_first",
        "reset": "repeat first observation",
        "proprio": [
            "q_minus_default_rad[27]",
            "qd_rad_s[27]",
            "body_angular_velocity_rad_s[3]",
            "body_gravity_unit[3]",
            "previous_clipped_action[27] (zero on reset)",
        ],
        "velocity_command": [1, 3],
        "command_axes": ["forward_m_s", "left_m_s", "left_yaw_rad_s"],
        "action": [1, 27],
        "target": "default_rad + scale_rad * clip(action, -20, 20)",
        "joints": robot.joint_names,
        "default_rad": robot.default_joint_pos_list(),
        "scale_rad": robot.action_scale_list(),
    }
    if depth:
        if actor.depth_terrain_cmd:
            spec["velocity_command"] = [1, 4]
            spec["command_axes"].append("stairs_mode")
            spec["stairs_mode"] = "0 flat, 1 ascent including approach and landing"
        spec["depth_m"] = [1, h, w]
        spec["camera"] = {
            "model": "D435 Hip50",
            "parent": "pelvis",
            "xyz_m": d435.OFFSET,
            "rpy_rad": [0.0, d435.PITCH, 0.0],
            "optical_axis": "+X",
            "columns": "-Y",
            "rows": "-Z",
            "depth": "optical Z in metres, clipped before inference",
            "fov_deg": [d435.HFOV, d435.VFOV],
            "range_m": [d435.NEAR, d435.FAR],
            "delay_steps": 1,
            "reset": "use first image on the first two ticks",
            "gravity": "capture-time unit vector from the penultimate proprioceptive sample",
        }
        if actor.depth_cnn:
            spec["camera"].pop("gravity")
            spec["camera"].update(range_m=[.3,3.],delay_steps=[3,4],
                reset="repeat first frame until the sampled delay is available",
                delay="age at inference, including hardware latency, do not delay twice",
                normalization="inside CNN: (depth_m - 0.3) / 2.7 - 0.5",
                self_occlusion="keep limbs in view; training uses non-pelvis T3 collision capsules")
        if actor.depth_zero_terrain:
            spec["camera"] = {"enabled": False, "depth": "Ignored. Supply zeros. CNN input is fixed to zero."}
    generator = torch.Generator().manual_seed(7)
    cases = []
    for cmd in [(0.0, 0.0, 0.0), (2.0, 0.0, 1.5), (-1.5, -0.3, -1.5), (0.0, 1.0, 0.0)]:
        hist = actor.obs_norm.mean + actor.obs_norm.std() * torch.randn(1, actor.hist, 87, generator=generator)
        if depth and actor.depth_terrain_cmd:
            cmd = (*cmd, float(len(cases) % 2))
        inputs = hist, torch.tensor([cmd])
        if depth:
            z = torch.rand(1, h, w, generator=generator)
            lo,hi = (0., 3.) if actor.depth_zero_terrain else spec["camera"]["range_m"]
            inputs += (lo + z * (hi-lo),)
        cases.append(inputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        torch.save(small, path)
        deployed = actor_type.load(path)
        for inputs in cases:
            torch.testing.assert_close(deployed(*inputs), actor(*inputs), rtol=0, atol=0)
        path.with_suffix(".json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
        if onnx:
            verify_onnx(deployed, path.with_suffix(".onnx"), cases)
        # Publish the default play checkpoint only after all requested checks pass.
        for suffix in ([".onnx"] if onnx else []) + [".json", ".pt"]:
            path.with_suffix(suffix).replace(out.with_suffix(suffix))
    print(f"T3 iteration {ck['iteration']} | {out} | {out.stat().st_size / 1e6:.1f} MB | ONNX verified: {onnx}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Output .pt path for play")
    parser.add_argument("--depth", action="store_true", help="Export the D435 actor with an additional metric depth image")
    parser.add_argument("--onnx", action="store_true", help="Also write and verify a standalone .onnx")
    export(**vars(parser.parse_args()))
