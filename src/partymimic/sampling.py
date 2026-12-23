"""Fixed flat/terrain environment pools and conditional bin distributions."""

from __future__ import annotations

import torch


class TerrainFlatPools:
    def __init__(self, bin_terrain: torch.Tensor, num_envs: int, bin_soma: torch.Tensor | None = None, soma_envs: int = 0,
                 *, bin_stairs: torch.Tensor | None = None):
        if num_envs < 2 or num_envs % 2:
            raise ValueError("--terrain_flat_split requires a positive even number of environments")
        self.bin_group = bin_terrain.long()
        ids = torch.arange(num_envs, device=bin_terrain.device)
        self.env_group = (ids >= num_envs // 2).long()
        groups = 2
        if bin_soma is not None:
            if not 0 < soma_envs <= num_envs // 2 or (bin_soma & bin_terrain).any():
                raise ValueError("SOMA must occupy a positive subset of the flat environments")
            if soma_envs == num_envs // 2:
                if not torch.equal(bin_soma, ~bin_terrain):
                    raise ValueError("SOMA-only flat pool must exclude MM flat bins")
            else:
                groups = 3
                self.bin_group[bin_soma] = 2
                self.env_group[ids < soma_envs] = 2
        elif soma_envs:
            raise ValueError("Missing SOMA bins")
        if bin_stairs is not None:
            if bin_soma is not None or num_envs % 8 or (bin_stairs & ~bin_terrain).any():
                raise ValueError("Stair split requires terrain-only stairs, no SOMA and a multiple of 8 environments")
            groups = 3
            self.bin_group[bin_stairs] = 2
            self.env_group[ids >= 3 * num_envs // 4] = 2
        self.indices = tuple(torch.where(self.bin_group == g)[0] for g in range(groups))
        if any(len(idx) == 0 for idx in self.indices):
            raise ValueError("--terrain_flat_split requires nonempty motion bins in each configured pool")

    def normalize(self, weights: torch.Tensor, fallback: torch.Tensor | None = None) -> torch.Tensor:
        """Each pool sums to one; an empty component falls back within that pool only."""
        out = torch.zeros_like(weights)
        for idx in self.indices:
            w = weights[idx]
            total = w.sum()
            base = torch.ones_like(w) / len(idx) if fallback is None else fallback[idx]
            out.index_copy_(0, idx, torch.where(total > 0, w / total.clamp(min=1e-30), base))
        return out

    def softmax(self, logits: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(logits)
        for idx in self.indices:
            out.index_copy_(0, idx, torch.softmax(logits[idx], 0))
        return out

    def sample(self, probs: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor:
        # All draws have fixed shape, including in reset_masked's captured CUDA graph.
        draws = [idx[torch.multinomial(probs[idx], len(env_ids), replacement=True)] for idx in self.indices]
        group = self.env_group[env_ids]
        result = draws[0]
        for i, draw in enumerate(draws[1:], 1):
            result = torch.where(group == i, draw, result)
        return result
