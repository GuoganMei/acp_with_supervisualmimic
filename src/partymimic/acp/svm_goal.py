"""SuperVisualMimic actor_goal_pos with T3 joints and 50 Hz reference."""
import torch
from ..rotations import mm3, mv3

def svm_goal(motion, f, state):
    idx = torch.minimum(f[:, None] + torch.arange(0, 50, 5, device=f.device),
                        motion.clip_end[motion.clip_id[f]][:, None])
    content = torch.cat((motion.q[idx], motion.qd[idx]), -1)
    rt = state[1][:, None].transpose(-1, -2)
    pos = mv3(rt, motion.root_p[idx] - state[0][:, None])
    ori = mm3(rt, motion.root_R[idx])[..., :2]
    return torch.cat((content.flatten(1), pos.flatten(1), ori.flatten(1)), -1)
