"""Fixed flat/terrain environment pools and conditional bin distributions."""

from __future__ import annotations

import torch


class TerrainFlatPools:
    def __init__(self, bin_terrain: torch.Tensor, num_envs: int):
        if num_envs < 2 or num_envs % 2:
            raise ValueError("--terrain_flat_split requires a positive even number of environments")
        self.bin_group = bin_terrain.long()
        self.indices = tuple(torch.where(self.bin_group == g)[0] for g in range(2))
        if any(len(idx) == 0 for idx in self.indices):
            raise ValueError("--terrain_flat_split requires both flat and terrain motion bins")
        self.env_group = (torch.arange(num_envs, device=bin_terrain.device) >= num_envs // 2).long()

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
        # Both draws have fixed shape, including in reset_masked's captured CUDA graph.
        draws = [idx[torch.multinomial(probs[idx], len(env_ids), replacement=True)] for idx in self.indices]
        return torch.where(self.env_group[env_ids].bool(), draws[1], draws[0])
