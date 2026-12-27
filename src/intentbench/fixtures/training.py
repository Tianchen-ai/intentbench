"""Stateful batch normalization inputs, also usable on a NumPy-only host."""
from pathlib import Path
import os

import numpy as np


def sample(seed, *, gpu=False, shape=(32, 64, 4096)):
    import torch

    torch.manual_seed(seed)
    device = "cuda" if gpu else "cpu"
    x = torch.randn(shape, dtype=torch.float16, device=device)
    channels = shape[1]
    scale = torch.randn(channels, device=device)
    bias = torch.randn_like(scale)
    mean = torch.randn_like(scale)
    var = torch.rand_like(scale)
    return x, scale, bias, mean if gpu else mean * .1, var + (1. if gpu else .5), 1.e-5, .1


def arrays(case, seed):
    # Generate the historical host sequence once in the original framework.
    # No test output is shipped as an input, and no pickle is needed.
    if case.name != "vector":
        return sample(seed, gpu=case.name == "cuda")
    root = os.environ.get("INTENT_BENCH_FIXTURES")
    if not root:
        return tuple(v.numpy() if hasattr(v, "numpy") else v for v in sample(seed))
    with np.load(Path(root) / f"training-{seed}.npz", allow_pickle=False) as data:
        values = tuple(data[f"arr_{i}"] for i in range(5))
    if values[0].shape != (32, 64, 4096) or values[0].dtype != np.float16 or any(
            v.dtype != np.float32 or v.shape != (64,) for v in values[1:]):
        raise ValueError("invalid training moment input format")
    return (*values, 1.e-5, .1)


def export(directory, seed):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"training-{seed}.npz").open("xb") as f:
        np.savez(f, *(x.numpy() for x in sample(seed)[:5]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    export(args.directory, args.seed)
