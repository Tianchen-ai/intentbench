"""Bindings for the registered CNNL and CNNL Extra comparisons."""
import ctypes as C
from pathlib import Path
import os

from ..model import PreparedCall, UnsupportedSignature
from ..harness import attach_device_call, transfer_to_device
from .native_libraries import _compile_shared_library


def prepare(operation, arguments, env):
    import torch
    import torch_mlu  # noqa: F401

    kind = {"relu": 0, "softmax": 1, "gemm": 2, "online_attention_f32": 3, "state_passing": 4}[operation]
    inputs = [transfer_to_device(t, env.device) for t in arguments if isinstance(t, torch.Tensor)]
    x = inputs[0]
    dtype = torch.float16 if kind < 3 else torch.float32
    if any(t.dtype != dtype or not t.is_contiguous() for t in inputs):
        raise UnsupportedSignature("CNNL inputs must share the registered storage and contiguous layout")
    batch, k, scale = 1, 0, 1.
    if kind == 4:
        batch, k, m, n = x.shape
        if inputs[1].shape != (batch, m, k) or inputs[2].shape != (batch, m, n):
            raise UnsupportedSignature("inconsistent state transition shapes")
    elif kind == 3:
        batch, m, n = x.shape
        if any(t.shape != x.shape for t in inputs):
            raise UnsupportedSignature("CNNL Extra requires equal Q, K and V extents")
        scale = float(arguments[3])
    elif kind == 2:
        m, k = x.shape
        if inputs[1].shape[0] != k:
            raise UnsupportedSignature("GEMM reduction extent mismatch")
        n = inputs[1].shape[1]
    else:
        m, n = x.shape
    out = x.new_empty((m, n)) if kind == 2 else torch.empty_like(x)
    final = torch.empty_like(inputs[2]) if kind == 4 else None
    source = Path(__file__).resolve().parents[1] / "native" / "cnnl_operators.cpp"
    sdk = Path(env.options.get("neuware") or os.environ.get("NEUWARE_HOME") or "/usr/local/neuware")
    cmd = [env.options.get("cxx", "g++"), "-std=c++17", "-O3", "-shared", "-fPIC", str(source),
           "-I" + str(sdk / "include"), "-L" + str(sdk / "lib64"), "-Wl,-rpath," + str(sdk / "lib64"),
           "-lcnnl_extra", "-lcnnl", "-lcnrt"]
    api, seconds = _compile_shared_library(source, cmd, "cnnl_operators")
    api.intent_cnnl_error.restype = C.c_char_p
    api.intent_cnnl_create.argtypes = [C.c_int, C.c_void_p, C.c_int, *([C.c_int64] * 4),
                                       C.c_float, C.POINTER(C.c_void_p)]
    api.intent_cnnl_create.restype = C.c_int
    api.intent_cnnl_launch.argtypes = [C.c_void_p] * 6
    api.intent_cnnl_launch.restype = C.c_int
    api.intent_cnnl_destroy.argtypes = [C.c_void_p]
    api.intent_cnnl_destroy.restype = None

    def check(rc):
        if rc:
            raise RuntimeError(api.intent_cnnl_error().decode())

    stream = torch.mlu.current_stream(env.device)
    queue = getattr(stream, "mlu_stream", getattr(stream, "handle", None))
    if queue is None:
        raise RuntimeError("CNNL launch needs the same queue as the CNRT interval")
    handle = C.c_void_p()
    check(api.intent_cnnl_create(kind, queue, x.element_size() * 8, m, n, k, batch, scale, C.byref(handle)))
    pointers = [t.data_ptr() for t in inputs] + [None] * (3 - len(inputs))
    pointers.extend([out.data_ptr(), final.data_ptr() if final is not None else None])

    def close():
        stream.synchronize()
        api.intent_cnnl_destroy(handle)

    return attach_device_call(PreparedCall(
        lambda: check(api.intent_cnnl_launch(handle, *pointers)),
        lambda: out if final is None else (out, final), device=env.device,
        owners=(api, stream, inputs, out, final), close=close,
        metadata={"library": "CNNL Extra" if kind == 3 else "CNNL",
                  "reference_source": "native/cnnl_operators.cpp", "native_compile_seconds": seconds},
    ))
