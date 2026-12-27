"""One-thread GGML primitives with the original typed input and output layouts."""

import ctypes as ct
from pathlib import Path
import platform

import numpy as np

from ..harness.devices.cpu import sample_native_call
from ..model import EnvironmentUnavailable, PreparedCall
from .native_libraries import _compile_shared_library


def compile_reference(env):
    if platform.machine() != "riscv64" or env.threads != 1 or env.device != "cpu":
        raise EnvironmentUnavailable("the GGML vector row study requires a single RISC-V CPU worker")
    try:
        include = Path(env.options["ggml_source"])
        lib = Path(env.options["ggml_libraries"])
    except KeyError as error:
        raise EnvironmentUnavailable("set ggml_source and ggml_libraries for the GGML vector study") from error
    if (include / "ggml/include/ggml.h").is_file():
        include /= "ggml"
    source = Path(__file__).resolve().parents[1] / "native" / "ggml_rows.cpp"
    cxx = env.options.get("cxx", "clang++")
    cmd = [cxx, "-std=c++17", "-O3", "-ffp-contract=fast", "-fPIC", "-shared",
           "-march=rv64gcv_zfh_zvfh_zba_zbb_zbs", "-mabi=lp64d"]
    if "clang" in Path(cxx).name:
        cmd.append("-fno-integrated-as")
    cmd += [f"-I{include}/include", f"-I{include}/src", f"-I{include}/src/ggml-cpu",
            str(source), f"-L{lib}", f"-Wl,-rpath,{lib}", "-Wl,-z,defs",
            "-lggml", "-lggml-cpu", "-lggml-base", "-lm"]
    library, seconds = _compile_shared_library(source, cmd, "ggml_rows")
    ptr, integer = ct.c_void_p, ct.c_int
    library.projection.argtypes = [integer, integer, integer, ptr, ptr]
    library.projection.restype = ptr
    library.finish.argtypes = [ptr]
    library.finish.restype = None
    library.make_record.argtypes = [ptr, integer]
    library.make_record.restype = integer
    library.reference_time.argtypes = [ptr, integer, integer, integer, ptr, ptr, ptr]
    library.reference_time.restype = ct.c_double
    return library, seconds


def make_records(env, rows, groups, seeds):
    library, _ = compile_reference(env)
    fields = np.empty((len(seeds), 144), np.uint8)
    for target, seed in zip(fields, seeds):
        if library.make_record(target.ctypes.data, seed):
            raise ValueError("GGML could not encode a finite Q4_K record")
    return fields[(np.arange(rows * groups) % len(fields)).reshape(rows, groups)]


def prepare(op, case, inputs, env):
    from ..workloads.vector_rows import metadata

    p = case.parameters
    rows, k = p["rows"], p["k"]
    graph = None
    library, seconds = compile_reference(env)
    mass = None
    x = inputs[0]
    if op == 0:
        out, mass = np.empty_like(x), np.empty(rows, np.float32)
    elif op == 1:
        out = np.empty_like(x)
    elif op == 2:
        out = np.zeros((rows * (k // 256), 292), np.uint8)
    elif op == 3:
        out = np.empty((rows, k // 256, 256), np.float32)
    else:
        weights, x = inputs
        n = p["n"]
        out = np.empty((rows, n), np.float32)
        graph = library.projection(rows, n, k, weights.ctypes.data, x.ctypes.data)
        if not graph:
            raise RuntimeError("GGML rejected the Q4_K projection")
    details = dict(metadata(op, case), native_compile_seconds=seconds,
                   library="GGML CPU", source="native/ggml_rows.cpp")

    def invoke():
        ms = library.reference_time(graph, op, rows, k, x.ctypes.data, out.ctypes.data,
                                    None if mass is None else mass.ctypes.data)
        if ms <= 0:
            raise RuntimeError("GGML operation failed or timer returned a non-positive duration")
        return ms

    return PreparedCall(
        invoke, lambda: out if mass is None else (out, mass),
        close=(lambda: library.finish(graph)) if graph else None,
        native_measure=lambda settings: sample_native_call(invoke, settings, metadata=details),
        device="cpu", timing="cpu_native_monotonic", metadata=details, owners=inputs,
    )
