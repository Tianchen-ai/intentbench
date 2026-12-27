"""Shared-input FP16 matrices with the source benchmark's RNG and normalization."""
from pathlib import Path
import os

import numpy as np


GEOMETRIES = {
    "cuda": (4096, 4096, 512),
    "host": (4096, 4096, 32),
    "vector": (128, 4096, 4),
    "device": (4096, 4096, 64),
}

SERIES = {
    "vector": ((32, 512, 4), (64, 2048, 8), GEOMETRIES["vector"], (37, 517, 5)),
    "host": ((512, 512, 256), (1024, 2048, 1024), (2048, 4096, 4096), (129, 517, 257)),
}


def label(shape):
    m, k, n = shape
    return f"M{m}-K{k}-N{n}-f16"


def sample(seed, shape, *, gpu=False):
    import torch

    m, k, n = shape
    torch.manual_seed(seed)
    device = "cuda" if gpu else "cpu"
    x = torch.randn((m, k), device=device, dtype=torch.float16)
    x /= k ** .5
    a = torch.randn((k, n), device=device, dtype=torch.float16)
    return x, a, torch.randn_like(a)


def inputs(name, case, seed):
    shape = tuple(case.parameters[key] for key in ("rows", "depth", "columns"))
    if name != "vector":
        return sample(seed, shape, gpu=name == "cuda")
    root = os.environ.get("INTENT_BENCH_FIXTURES")
    if not root:
        return tuple(t.numpy() for t in sample(seed, shape))
    m, k, n = shape
    with np.load(Path(root) / f"projection-{label(shape)}-{seed}.npz", allow_pickle=False) as f:
        arrays = tuple(f[f"arr_{i}"] for i in range(3))
    if any(x.dtype != np.float16 or x.shape != expected for x, expected in
           zip(arrays, [(m, k), (k, n), (k, n)])):
        raise ValueError("invalid shared-input matrix fixture")
    return arrays


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--series", action="store_true", help="All row and depth levels for RVV")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    shapes = SERIES["vector"] if args.series else (GEOMETRIES["vector"],)
    for shape in shapes:
        with (args.directory / f"projection-{label(shape)}-{args.seed}.npz").open("xb") as fd:
            np.savez(fd, *(x.numpy() for x in sample(args.seed, shape)))
