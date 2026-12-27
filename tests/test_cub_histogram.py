"""Exercise the CUB iterator conversion and the full output reset on a CUDA stream."""
import os
from pathlib import Path
import shutil

import pytest

from intentbench.implementations.cub import histogram
from intentbench.model import Environment


def test_histogram_from_fractional_samples(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    compiler = shutil.which("nvcc") or shutil.which(
        str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"))
    if not compiler:
        pytest.skip("requires the CUDA toolkit")
    samples = torch.tensor([0., 0.9, 1., 1.75, 127.25, 254.99, 255., 255.5], device="cuda").repeat(1025)
    env = Environment(device=str(samples.device), options={"nvcc": compiler}, output_root=tmp_path)
    call = histogram(samples, env)
    for value in (None, 7.25):
        if value is not None:
            samples.fill_(value)
        expected = torch.bincount(samples.cpu().long(), minlength=256).int()
        call.launch()
        torch.testing.assert_close(call.result().cpu(), expected, atol=0, rtol=0)
