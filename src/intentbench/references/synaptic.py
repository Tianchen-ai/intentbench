"""Fused comparison kernels. All imports and builds precede timing."""
import ctypes as ct
import os
from math import prod
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..harness.devices import attach_device_call
from ..implementations.native_libraries import _compile_shared_library
from ..model import PreparedCall


GPU_CHOICES = ((64, 1), (128, 2), (256, 4), (512, 4), (1024, 4), (2048, 8))
CPU_CHOICES = (128, 256, 512, 1024, 2048, 4096)
MLU_CHOICES = (256, 512, 1024, 2048, 4096, 8192)


def buffers(values, device):
    if device == "cpu":
        return tuple(np.full_like(x, np.nan) for x in values)
    import torch
    return tuple(torch.full_like(x, float("nan")) for x in values)


def _native(values, device, width, function, queue=None):
    results = buffers(values, device)
    cpu = device == "cpu"
    owner = (*values, *results)
    pointers = [ct.c_void_p(x.ctypes.data if cpu else x.data_ptr()) for x in owner]
    dims = [ct.c_int32(n) for n in (*values[0].shape, width)]
    last = ct.c_int32(8) if cpu else ct.c_void_p(queue.mlu_stream)
    argv = (*pointers, *dims, last)
    types = tuple(type(x) for x in argv)
    function.argtypes = types
    function.restype = None if cpu else ct.c_int32

    def launch():
        status = function(*argv)
        if status:
            raise RuntimeError(f"native synaptic launch failed with code {status}")

    binding = SimpleNamespace(function=function, arguments=argv, argument_types=types, owners=owner)
    source = SimpleNamespace(native_call=lambda: binding) if cpu else None
    call = PreparedCall(launch, lambda: results, device=device, owners=owner)
    return attach_device_call(call, native_source=source)


def _gpu(values, block, warps):
    from .synaptic_triton import step_sequence

    results = buffers(values, "cuda:0")
    batch, steps, features = values[0].shape
    grid = ((features + block - 1) // block, batch)

    def launch():
        step_sequence[grid](*values, *results, steps, features, block, num_warps=warps,
                            num_stages=2, enable_fp_fusion=False)

    return PreparedCall(launch, lambda: results, device="cuda:0", replayable=True)


def _check_layout(values, device):
    # Native controls receive only shapes and raw pointers. Reject a view
    # that would need hidden packing or a conversion inside the timer.
    x, current, voltage = values
    if x.ndim != 3 or any(d < 1 for d in x.shape) or prod(x.shape) >= 2**31:
        raise ValueError("expected a nonempty 3-D stream with 32-bit offsets")
    if current.shape != x.shape[::2] or voltage.shape != current.shape:
        raise ValueError("initial states must span exactly batch and features")
    if device == "cpu":
        ok = all(isinstance(t, np.ndarray) and t.dtype == np.float32 and t.flags.c_contiguous
                 for t in values)
    else:
        import torch
        selected = torch.device(device)
        ok = all(isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.is_contiguous() and
                 t.device.type == selected.type and
                 (selected.index is None or selected.index == t.device.index)
                 for t in values)
        ok = ok and current.device == voltage.device == x.device
    if not ok:
        raise ValueError("the fused control requires contiguous FP32 buffers on the target")


def variants(values, device):
    _check_layout(values, device)
    if device == "cuda:0":
        for block, warps in GPU_CHOICES:
            yield {"block": block, "warps": warps}, _gpu(values, block, warps)
        return
    if device == "cpu":
        source = Path(__file__).with_suffix(".cpp")
        command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-march=native",
                   "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", str(source)]
        widths, queue = CPU_CHOICES, None
    elif device == "mlu":
        import torch
        source = Path(__file__).with_suffix(".mlu")
        cc = Path(os.environ["NEUWARE_HOME"]) / "bin" / "cncc"
        command = [str(cc), "--bang-mlu-arch=mtp_372", "-O2", "-shared", "-fPIC",
                   str(source), "-lcnrt"]
        widths, queue = MLU_CHOICES, torch.mlu.current_stream(device)
    else:
        raise ValueError(device)
    library, _ = _compile_shared_library(source, command, "synaptic")
    for width in widths:
        yield {"block": width}, _native(values, device, width, library.synaptic, queue)
