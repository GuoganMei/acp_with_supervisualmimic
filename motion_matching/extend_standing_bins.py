"""Expand reset statistics on a copy of a trusted checkpoint after appending standing clips."""
import json
import sys
from pathlib import Path
import torch


def extend(parent, dataset, target):
    ck = torch.load(parent, map_location="cpu", weights_only=False)
    bins = ck["ctrl"]["env_bins"]
    assert ck["args"]["terrain_flat_split"] and ck["args"]["motion_format"] == "motion_matching"
    old = Path(ck["args"]["motion_dir"]).parent
    base, new = [json.loads((p/"index.json").read_text()) for p in (old, dataset)]
    assert base["fps"] == new["fps"] == 50
    prev, rows = [sorted(d["clips"], key=lambda r: r["file"]) for d in (base, new)]
    assert rows[:len(prev)] == prev
    added = rows[len(prev):]
    assert added and all("standing" in row for row in added)
    terrain = json.loads((dataset/"clips/terrain.json").read_text())
    assert all(not terrain[Path(r["file"]).stem] for r in added)
    flat = torch.cat([torch.full(((r["frames"]+49)//50,), not terrain[Path(r["file"]).stem]) for r in prev])
    count = sum((r["frames"]+49)//50 for r in added)
    for k in ("bin_G", "bin_fail", "bin_w_avg"):
        x = bins[k]
        assert x.shape == flat.shape and torch.isfinite(x).all()
        # Initialize at flat-pool means to avoid treating all new bins as failures.
        y = torch.cat([x, x[flat].mean().expand(count)])
        if k == "bin_w_avg":
            scale = int(flat.sum())/(int(flat.sum())+count)
            y[:len(x)][flat] *= scale
            y[len(x):] *= scale
            torch.testing.assert_close(y.sum(), x.sum())
        bins[k] = y
    print(ck["iteration"], len(flat), int(flat.sum()), count, len(bins["bin_G"]))
    with target.open("xb") as f:
        torch.save(ck, f)


if __name__ == "__main__":
    extend(*map(Path, sys.argv[1:]))
