"""Export the six submitted independent RISC-V references as external C.

Only the authored comparison sources and the standalone Weft frontend and
compiler are inputs. Neither IntentDSL compiler is invoked here.
"""

import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.frontend.resolve()))
    import weft

    args.output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, source, entry, matrix, mr in (
        ("i8_gemv_bias", "intentdsl/contraction/i8/i8.py", "gemm_bias", True, 1),
        ("i8_gemm_bias", "intentdsl/contraction/i8/i8.py", "gemm_bias", True, 4),
        ("causal_attention_f32", "intentdsl/attention/causal/causal.py", "causal_attention", False, None),
        (
            "causal_linear_attention_f32",
            "intentdsl/attention/linear/linear.py",
            "causal_linear_attention",
            False,
            None,
        ),
        (
            "q4_k_projection",
            "rvv-reference/contraction/q4_k_projection/q4_k_projection.py",
            "production_mul_mat_q4_k",
            False,
            None,
        ),
        (
            "q4_k_projection_ime",
            "rvv-reference/contraction/q4_k_projection/q4_k_projection.py",
            "production_mul_mat_q4_k",
            True,
            None,
        ),
    ):
        path = args.sources / source
        definition = runpy.run_path(str(path))[entry]
        canonical = weft.lower_to_mlir(definition)
        width = 256 if matrix else 128
        options = [
            "--emit=artifact",
            "--march=rv64gcv_zfh_zvfh",
            "--abi=lp64d",
            f"--vlen-bits={width}",
            "--private-stack-bytes=65536",
        ]
        if matrix:
            options.append("--matrix-extension=spacemit-ime1")
        if mr is not None:
            options.append(f"--meta=MR={mr}")
        proc = subprocess.run(
            [args.compiler, *options], input=canonical, text=True, stdout=subprocess.PIPE, check=True
        )
        result = json.loads(proc.stdout)
        (kernel,) = result["kernels"]
        if (
            result["kind"] != "weft-riscv-artifact"
            or kernel["symbol"] != entry
            or kernel["vlen_bits"] != width
            or kernel["abi"] != "lp64d"
        ):
            raise ValueError(f"unexpected external ABI for {name}")
        c = args.output / (name + ".c")
        c.write_text(result["intrinsic_c"])
        rows[name] = dict(
            source=source,
            definition=entry,
            options=options,
            parameters=kernel["shape_parameters"],
            arguments=[arg["c_type"] for arg in kernel["arguments"]],
        )
        print(name, entry, *options)
    (args.output / "vector_sources.json").write_text(json.dumps(rows, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
