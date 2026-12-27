"""Run the independently authored comparison C, keeping it out of IntentDSL."""

import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
import platform

import numpy as np

from ..harness.devices.cpu import sample_native_call
from ..model import EnvironmentUnavailable, PreparedCall
from .native_libraries import _compile_shared_library

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def sources():
    return json.loads((ROOT / "references/vector_sources.json").read_text())


def external(name, directory):
    path = directory / (name + ".c")
    if not path.is_file():
        raise EnvironmentUnavailable(f"missing independent C for {name}")
    return path


def command(name, source):
    flags = [
        "clang-18",
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c11",
        "-D_POSIX_C_SOURCE=200809L",
        "-march=rv64gcv_zfh_zvfh",
        "-mabi=lp64d",
        "-fno-fast-math",
        "-ffp-contract=off",
    ]
    if "--matrix-extension=spacemit-ime1" in sources()[name]["options"]:
        flags.append("-fno-integrated-as")
    mode = {
        "i8_gemv_bias": "ROWS=1",
        "i8_gemm_bias": "ROWS=128",
        "causal_attention_f32": "CAUSAL",
        "causal_linear_attention_f32": "LINEAR",
        "q4_k_projection": "Q4",
        "q4_k_projection_ime": "Q4",
    }[name]
    return [
        *flags,
        "-DREFERENCE_" + mode,
        str(ROOT / "native/independent_vector.c"),
        str(source),
        "-Wl,-z,defs",
        "-lm",
    ]


def check_processor(ime):
    affinity = os.sched_getaffinity(0)
    if len(affinity) != 1:
        raise EnvironmentUnavailable("pin both participants to the same single RISC-V core")
    (cpu,) = affinity
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        info = {
            k.strip(): v.strip()
            for line in block.splitlines()
            if ":" in line
            for k, v in [line.split(":", 1)]
        }
        if info.get("processor") == str(cpu):
            isa = set(info.get("isa", "").split("_"))
            if not {"zfh", "zvfh"}.issubset(isa):
                break
            if ime and (
                "ime" not in isa
                or int(info.get("mvendorid", "0"), 0) != 0x710
                or int(info.get("marchid", "0"), 0) != 0x8000000058000001
            ):
                break
            return cpu
    raise EnvironmentUnavailable("missing required RVV or SpacemiT IME1 capabilities")


def prepare(name, case, data, env):
    if platform.machine() != "riscv64" or env.threads != 1 or env.device != "cpu":
        raise EnvironmentUnavailable("independent vector comparisons require one RISC-V worker")
    root = os.environ.get("INTENT_BENCH_VECTOR_REFERENCES")
    if not root:
        raise EnvironmentUnavailable("set INTENT_BENCH_VECTOR_REFERENCES to the exported source directory")
    source = external(name, Path(root).resolve())
    record = sources()[name]
    ime = "--matrix-extension=spacemit-ime1" in record["options"]
    cpu = check_processor(ime)
    wrapper = ROOT / "native/independent_vector.c"
    lib, seconds = _compile_shared_library(
        wrapper, command(name, source), name, dependencies=(source,)
    )
    lib.reference_vlen.restype = ct.c_size_t
    width = lib.reference_vlen()
    if f"--vlen-bits={width}" not in record["options"]:
        raise EnvironmentUnavailable(f"VLEN {width} differs from the submitted {name} profile")
    if name.startswith("i8_"):
        y = np.empty((len(data[0]), 4096), np.int32)
        buffers, result = (*data, y), y
    elif name.startswith("q4_"):
        y = np.empty((1, 4096), np.float32)
        buffers, result = (*data, y), y
    else:
        y = np.empty_like(data[0])
        linear = name == "causal_linear_attention_f32"
        extra = np.empty((8, 32, 32), np.float32) if linear else np.array([data[3]], np.float32)
        buffers, result = (*data[:3], y, extra), (y, extra) if linear else y
    ptrs = [v.ctypes.data for v in buffers] + [None] * (5 - len(buffers))
    lib.reference_time.argtypes = [ct.c_void_p] * 5
    lib.reference_time.restype = ct.c_double
    details = dict(
        library="Independent RVV / matrix implementation",
        cpu=cpu,
        vlen_bits=width,
        matrix_profile=ime,
        native_compile_seconds=seconds,
        source_identity=record,
    )

    def invoke():
        elapsed = lib.reference_time(*ptrs)
        if elapsed <= 0:
            raise RuntimeError("external vector reference failed")
        return elapsed

    return PreparedCall(
        invoke,
        lambda: result,
        device="cpu",
        timing="cpu_native_monotonic",
        native_measure=lambda settings: sample_native_call(invoke, settings, metadata=details),
        metadata=details,
        owners=buffers,
    )
