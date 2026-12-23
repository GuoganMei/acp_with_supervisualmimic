"""H tracker: V5's Policy encoder and decoder, with ACP in the command branch."""
import torch

from ..networks import Policy, mlp, run_mlp
from .stage1 import Tracker


class V5Tracker(Policy):
    # Reuse the ACP crop and visibility rules, including the Play overlay.
    inputs = Tracker.inputs

    def __init__(self, *, reference_contacts=False, svm=False, command_dim=3, latent_dim=32):
        super().__init__(87, 630 if svm else 690, 27, hist=10, z_dim=latent_dim, enc_hidden=(2048, 1024, 512, 256),
                         dec_hidden=(2048, 1024, 512, 256))
        self.contact_encoder = mlp(87 * self.hist + 63 + 27 + command_dim, [2048, 1024, 512, 256], latent_dim)
        self.reference_contacts = reference_contacts
        if reference_contacts:
            # Keep H's shared initialization and RNG sequence. The added inputs
            # start with zero weight and learn from the reference return.
            layer = self.enc[0]
            layer.weight = torch.nn.Parameter(torch.nn.functional.pad(layer.weight.detach(), (0, 27)))
            layer.in_features += 27
        grid = torch.stack(torch.meshgrid(torch.arange(-8, 9), torch.arange(-5, 6), indexing="ij"), -1)
        self.register_buffer("grid", grid.float() * .1)

    def encode_reference(self, goal, plan):
        features = torch.cat((self.goal_norm(goal), plan.flatten(1)), -1)
        return torch.tanh(run_mlp(self.enc, features))

    def reference_action(self, history, goal, cmd=None, *, plan=None):
        # Neither reference variant uses the velocity command.
        latent = self.encode_reference(goal, plan) if self.reference_contacts else None
        return super().forward(history, goal, z=latent)

    def features(self, history, state, box, xyz, valid, cmd):
        obs, _, features = self._features_with_plan(history, state, box, xyz, valid, cmd)
        return obs, features

    def _features_with_plan(self, history, state, box, xyz, valid, cmd):
        obs = self.obs_norm(history).flatten(1)
        height, plan, _ = self.inputs(state, box, xyz, valid, cmd)
        return obs, plan, torch.cat((obs, height, plan.flatten(1), cmd), -1)

    def encode_contact(self, features):
        return torch.tanh(run_mlp(self.contact_encoder, features))

    def forward(self, history, state, box, xyz, valid, cmd):
        obs, features = self.features(history, state, box, xyz, valid, cmd)
        return run_mlp(self.dec, torch.cat((self.encode_contact(features), obs), -1))

    def mixed(self, history, state, box, xyz, valid, cmd, ref_input, use_reference, *, align=False):
        obs, plan, features = self._features_with_plan(history, state, box, xyz, valid, cmd)
        ref_z = self.encode_reference(ref_input, plan) if self.reference_contacts else ref_input
        z = torch.where(use_reference[:, None], ref_z, self.encode_contact(features))
        action = run_mlp(self.dec, torch.cat((z, obs), -1))
        error = None
        if align:
            # Let the auxiliary loss update only the contact encoder.
            student = self.encode_contact(features.detach())
            error = torch.where(use_reference, 0., (student - ref_z.detach()).square().mean(-1))
        return action, error
