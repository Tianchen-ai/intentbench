"""The same Torch input stream for the host, RISC-V and MLU segment studies."""
import os
from pathlib import Path

import numpy as np


SHAPES = {
    "B1-H8-S1024-D64-f16-causal": (1, 8, 1024, 64),
    "B1-H8-S1024-D128-f16-causal": (1, 8, 1024, 128),
    "B1-H8-S512-D32-f16-causal": (1, 8, 512, 32),
}


def sample(shape, seed):
    import torch

    torch.manual_seed(seed)
    q = torch.randn(shape, dtype=torch.float16)
    return q, torch.randn_like(q), torch.randn_like(q)


def inputs(target, case, seed):
    shape = SHAPES[case.name]
    root = os.environ.get("INTENT_BENCH_FIXTURES")
    if target == "rvv" and root:
        with np.load(Path(root) / f"fold-{case.name}-{seed}.npz", allow_pickle=False) as archive:
            arrays = tuple(archive[k] for k in ("q", "k", "v"))
        if any(a.dtype != np.float16 or a.shape != shape for a in arrays):
            raise ValueError("incorrect segment input geometry or dtype")
    else:
        arrays = sample(shape, seed)
        if target == "rvv":
            arrays = tuple(a.numpy() for a in arrays)
    return (*arrays, shape[-1] ** -.5)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, shape in SHAPES.items():
        q, k, v = sample(shape, args.seed)
        np.savez(args.directory / f"fold-{name}-{args.seed}.npz", q=q.numpy(), k=k.numpy(), v=v.numpy())
