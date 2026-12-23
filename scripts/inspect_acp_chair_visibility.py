"""Check when the approved seat, backrest and pelvis target can appear along the chair motion."""
import json

import torch

from partymimic.acp import chair
from partymimic.acp.labels import Labels, WINDOW
from partymimic.acp.planner import reference_targets, scan, scan_grid
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib
from partymimic.robot import get_robot


def span(mask):
    """First and last true frame plus count. Visibility need not be continuous."""
    frames = mask.nonzero().flatten()
    return [int(frames[0]), int(frames[-1]), len(frames)] if len(frames) else []


@torch.inference_mode()
def inspect():
    robot = get_robot("t3_27dof")
    root, geometry = chair.builtin()
    lib = MotionLib([str(root / f"{chair.TURN}.npz")], Kinematics(robot, "cpu"), "cpu", robot.load_motion)
    lib.set_terrain(str(root))
    labels = Labels(robot, lib)
    frames = torch.arange(lib.num_frames)
    state = lib.ref_state(frames)
    _, valid = reference_targets(state, *labels.targets(frames))
    contact = span(labels.active[:, 8])
    boxes = lib.terrain_boxes[0][None].expand(len(frames), -1, -1)
    seat_z, back_z = [b[2] + b[5] for b in (geometry[0], geometry[-1])]
    turn = slice(chair.TURN_START, chair.SIT_START)

    def heights(grid):
        # Convert the actual scanner's relative height back into world z.
        return scan(state, boxes, grid) + state[0][:, 2:3]

    def coverage(z):
        seat = (z - seat_z).abs() < 1e-4
        back = (z - back_z).abs() < 1e-4
        return dict(first_last_count_seat=span(seat.any(-1)), first_last_count_back=span(back.any(-1)),
                    turn_seat_pixels=int(seat[turn.start].sum()), turn_back_pixels=int(back[turn.start].sum()),
                    back_frames_during_turn=int(back[turn].any(-1).sum()))

    grid = scan_grid()
    z = heights(grid)
    actor = z.view(len(frames), 17, 11)[:, 4:13, 2:9].flatten(1)
    info = dict(window=WINDOW, turn_start=turn.start, sit_start=turn.stop, pelvis=contact,
                pelvis_target=span(valid[:, 8]), hand_targets=span(valid[:, 4:6].any(-1)),
                planner=coverage(z), actor=coverage(actor))
    # Counterfactual timing for this single pelvic support, with the original XY visibility mask.
    landing = labels.xyz[contact[0], 8].reshape(1, 1, 3).expand(len(frames), 1, 3)
    horizon = {}
    for ticks in (75, 100, 125, 150, 175, 200):
        within = ((frames < contact[0]) & (frames + ticks >= contact[0])).view(-1, 1)
        _, visible = reference_targets(state, landing, within)
        horizon[str(ticks)] = span(visible[:, 0])
    info["visible_pelvis_if_window_frames"] = horizon
    for scale in (1, 2, 4):
        x, y = (torch.arange(-n * scale, n * scale + 1) for n in (8, 5))
        finer = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1) * (.1 / scale)
        result = coverage(heights(finer))
        info[f"grid_{100 // scale}mm"] = {k: v for k, v in result.items() if "back" in k}
    return info


if __name__ == "__main__":
    import contextlib
    import sys

    with contextlib.redirect_stdout(sys.stderr):
        record = inspect()
    print(json.dumps(record, indent=2))
