"""Stage 1 online action distillation with independent direct teacher and student policies."""
import torch
from torch import nn
from torch.nn import functional as F

from ..networks import RunningNorm, mlp, run_mlp
from .stage1 import Tracker

WIDTHS = (1024, 512, 256)
HISTORY = 5 * 87
CUES = 63 + 27 + 2


def lanes(x, teacher):
    """Every block of four is [teacher CSI, teacher, student CSI, student]."""
    grouped = x.unflatten(0, (-1, 4))
    return (grouped[:, :2] if teacher else grouped[:, 2:]).flatten(0, 1)


def branch_loss(returns, reference, student_rl):
    """Use the same PartyMimic return for both branches, with equal branch weights."""
    def mean(mask):
        return torch.where(mask, returns, 0.).sum() / mask.sum().clamp_min(1)
    loss = -.5 * mean(reference)
    return loss - .5 * mean(~reference) if student_rl else loss


def with_branch(features, reference):
    return torch.cat((features, reference[..., None].to(features.dtype)), -1)


class DaggerReplay:
    """Only real student observations and the online teacher's clean labels.

    A device cursor makes collection and sampling safe under CUDA graph replay.
    Keep raw sensor histories so current student normalization applies to old examples.
    """
    def __init__(self, envs, steps, device):
        if envs % 4 or steps < 1:
            raise ValueError("Expected complete four-lane groups and a positive replay window")
        self.rows = torch.empty(steps, envs // 2, HISTORY + CUES + 27, device=device)
        self.writes = torch.zeros((), device=device, dtype=torch.long)

    @torch.no_grad()
    def add(self, history, height, plan, cmd, actions):
        data = torch.cat((history.flatten(1), height, plan.flatten(1), cmd, actions), -1)
        self.rows.index_copy_(0, self.writes.remainder(len(self.rows)).view(1), data[None])
        self.writes.add_(1)

    def sample(self, batch):
        count = self.writes.clamp(1, len(self.rows)) * self.rows.shape[1]
        index = (torch.rand(batch, device=self.rows.device) * count).long().clamp_max(count - 1)
        return self.rows.flatten(0, 1)[index].split((HISTORY, CUES, 27), -1)


def branch_metrics(reward, reference):
    def mean(mask):
        return (reward * mask).sum() / mask.sum().clamp_min(1)
    return torch.stack((reward.new_zeros(()), reference.float().mean(), mean(reference), mean(~reference)))


class ReferencePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs_norm = RunningNorm(87)
        self.goal_norm = RunningNorm(630)
        self.net = mlp(HISTORY + 630 + 2, list(WIDTHS), 27)

    def forward(self, history, goal, cmd):
        features = torch.cat((self.obs_norm(history).flatten(1), self.goal_norm(goal), cmd), -1)
        return run_mlp(self.net, features)


class DaggerTracker(nn.Module):
    """Two direct policies. Only the teacher ever receives reference kinematics."""
    def __init__(self, *, student_rl):
        super().__init__()
        self.student_rl = student_rl
        self.student = Tracker(command_dim=2, hidden=WIDTHS)
        self.teacher = ReferencePolicy()

    @torch.no_grad()
    def collect(self, replay, history, state, box, xyz, valid, cmd, goal):
        self.student.obs_norm.update(lanes(history[:, -1], False))
        self.teacher.obs_norm.update(lanes(history[:, -1], True))
        self.teacher.goal_norm.update(lanes(goal, True))
        # Query the teacher also on the student's real pre-action pose/history.
        ref = self.teacher(history, goal, cmd).clamp(-20, 20)
        height, plan, _ = self.student.inputs(state, box, xyz, valid, cmd)
        hist_s, height_s, plan_s, cmd_s, targets = (lanes(v, False) for v in (history, height, plan, cmd, ref))
        replay.add(hist_s, height_s, plan_s, cmd_s, targets)
        cues = torch.cat((height_s, plan_s.flatten(1), cmd_s), -1)
        student = self.student_action(hist_s, cues)
        return torch.cat((lanes(ref, True).view(-1, 2, 27), student.view(-1, 2, 27)), 1).flatten(0, 1)

    def student_action(self, history, cues):
        obs = self.student.obs_norm(history).flatten(1)
        return run_mlp(self.student.net, torch.cat((obs, cues), -1))

    def mixed(self, history, state, box, xyz, valid, cmd, goal, use_reference):
        # The mask follows the original replay environment, even after shuffling.
        ref = self.teacher(history, goal, cmd)
        student = self.student(history, state, box, xyz, valid, cmd)
        return torch.where(use_reference[:, None], ref, student if self.student_rl else student.detach())

    def imitate(self, batch):
        history, cues, target = batch
        prediction = self.student_action(history.detach().view(-1, 5, 87), cues.detach())
        error = prediction.detach() - target.detach()
        return F.smooth_l1_loss(prediction, target.detach(), beta=.5), error.square().mean()


def export_policies(ck):
    """Give Play two standalone modules. Keep the complete live pair in last.pt for resume."""
    pair = ck["pi"]
    ck["pi"] = {k.removeprefix("student."): v for k, v in pair.items() if k.startswith("student.")}
    ck["acp_teacher"] = {k.removeprefix("teacher."): v for k, v in pair.items() if k.startswith("teacher.")}
