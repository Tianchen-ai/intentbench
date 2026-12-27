"""Bind the installed kernel to the existing author's exact input buffers."""
from functools import partial
import os
from pathlib import Path
import re

from intentbench.harness import (
    SentinelGuard,
    attach_device_call,
    find_device_adapter,
    git_checkout_provenance,
    seed_sentinel,
    transfer_to_device,
    transfer_to_host,
)

from ..exits import resolve_backend_device, intent_exit_names
from ..model import Implementation, PreparedCall, UnsupportedSignature


CATALOG = {"rotary_embedding_equivalent_index", "qkv_projection", "selective_state_scan"}
CONTRACTIONS = {"gemm", "batched_gemm", "ragged_gemm", "int8_gemm", "fp8_gemm", "q4_projection", "mamba_chunk_state"}
RECURRENCES = {"cholesky", "causal_convolution", "gated_delta", "causal_linear_attention"}
MIXED = {"attention", "paged_decode"}


def registrations(name):
    if (
        name not in CONTRACTIONS
        and name not in CATALOG
        and name not in RECURRENCES
        and name not in MIXED
        and name
        not in {
            "relu",
            "transpose",
            "swiglu",
            "dropout",
            "adamw",
            "rope",
            "softmax",
            "layer_norm",
            "batch_norm",
            "group_norm_backward",
            "cumsum",
            "embedding",
            "csr_spmv",
            "jagged_mean",
            "histogram",
            "nonzero",
            "moe_alignment",
        }
    ):
        return {}
    programs = {
        "intent:" + backend: Implementation(
            "intent:" + backend, partial(prepare, name, backend)
        )
        for backend in intent_exit_names()
    }
    if name == "softmax":
        for backend in ("mojo", "cutile", "bangc"):
            label = f"intent:{backend}@row-scale"
            programs[label] = Implementation(label, partial(prepare, "softmax_row_scale", backend))
    return programs


def prepare(name, backend, case, values, env):
    device = resolve_backend_device(env, backend, is_intent_exit=True)
    args = author_arguments(values, device)
    if name == "q4_projection" and backend in ("rvv", "mojo"):
        # The single-row benchmark is the M=1 instance of the product's
        # two-stage projection. Both the encoding and the contract are timed.
        weights, x = args
        call = bind("project_rows", backend, (weights, x.reshape(1, *x.shape)), env, device)
        raw = call.result
        call.result = lambda: raw().reshape(-1)
        return call
    if name == "moe_alignment":
        import numpy as np

        from ..workloads.author_inputs import MOE_BLOCK_SIZE as BLOCK_SIZE, MOE_EXPERTS
        capacity = int(np.prod(args[0].shape)) + MOE_EXPERTS * (BLOCK_SIZE - 1)
        expert_blocks = (capacity + BLOCK_SIZE - 1) // BLOCK_SIZE

        if device == "cpu":
            blocks = np.full(expert_blocks, -1, dtype=np.int32)
        else:
            import torch

            blocks = torch.full((expert_blocks,), -1, device=device, dtype=torch.int32)
        call = bind("moe_alignment_into", backend, (*args, blocks), env, device)
        # The caller's blocks buffer is only written. The program initializes
        # its counters and routes on each launch before reading them.
        call.replayable = True
        raw_result = call.result

        def _check_moe_tail():
            out = raw_result()
            if isinstance(out, dict):
                experts, total = out["expert_blocks"], out["total_padded"]
            else:
                _, experts, total = out
            active = int(total.reshape(-1)[0]) // BLOCK_SIZE
            tail_len = int(experts.shape[0]) - active
            mask = np.zeros(int(experts.shape[0]), dtype=bool)
            if tail_len > 0:
                mask[active:] = True
            return experts, mask

        guard = call.sentinel_guard or SentinelGuard()
        call.sentinel_guard = guard
        orig_verify = guard.verify

        def _verify_with_tail():
            checked, err = orig_verify()
            if err is not None:
                return checked, err
            experts, mask = _check_moe_tail()
            temp = SentinelGuard()
            temp.expect_unwritten(experts, mask, np.int32(-1), label="expert_blocks[active:]")
            n, tail_err = temp.verify()
            return checked + n, tail_err

        guard.verify = _verify_with_tail
        result = call.result

        def output():
            routes, experts, total = result()
            return {"route_ids": routes, "expert_blocks": experts, "total_padded": total, "block_size": BLOCK_SIZE}

        call.result = output
        call.metadata["caller_output"] = "expert_blocks"
        return call
    symbol = resolve_variant_symbol("program/" + name, name, case=case, env=env, device=device)
    call = bind(symbol, backend, args, env, device)
    if name == "nonzero":
        result = call.result
        call.result = lambda: dict(zip(("indices", "counts"), result(), strict=True))
    return call


def resolve_variant_symbol(tag: str, default_symbol: str, *, case=None, env=None, device: str = "cpu") -> str:
    from ..providers import providers

    options = (env.options.get("compiler", {}) if env is not None else {}) or {}
    tier_name = options.get("semantic_tier")
    ref_num = options.get("reference_numerics")
    case_name = getattr(case, "primary_case", None) or getattr(case, "name", None)
    dev_kind = device.rsplit("/", 1)[-1].split(":", 1)[0]
    st = providers().resolve_semantic_tier(
        tag,
        tier=tier_name,
        reference_numerics=ref_num,
        case_name=case_name,
        device_kind=dev_kind,
    )
    if (tier_name is not None or ref_num is not None) and st is None:
        raise ValueError(
            f"semantic comparison tier {tier_name or ref_num!r} is not registered for {tag} on {device}"
        )
    if st is not None and "variant" in st.compiler_options:
        return str(st.compiler_options["variant"])
    return default_symbol


def author_arguments(values, device):
    from ..workloads.author_inputs import ProgramInput

    args_in = values["arguments"]
    if device == "cpu":
        needs_ext_dtype = any(
            isinstance(x, ProgramInput) and x.dtype in ("bf16", "f8e4m3fn", "f8e5m2")
            for x in args_in
        )
        if not needs_ext_dtype:
            return [x.to_numpy() if isinstance(x, ProgramInput) else x for x in args_in]
        try:
            import ml_dtypes  # noqa: F401

            return [x.to_numpy() if isinstance(x, ProgramInput) else x for x in args_in]
        except ImportError:
            pass
    import torch

    attr_map = {
        "f16": "float16",
        "bf16": "bfloat16",
        "f32": "float32",
        "f64": "float64",
        "f8e4m3fn": "float8_e4m3fn",
        "f8e5m2": "float8_e5m2",
        "i32": "int32",
        "i64": "int64",
        "i16": "int16",
        "i8": "int8",
        "u8": "uint8",
        "u16": "uint16",
        "u32": "uint32",
        "u64": "uint64",
    }

    def resolve_torch_dtype(name: str):
        attr = attr_map.get(name)
        dt = getattr(torch, attr, None) if attr is not None else None
        if not isinstance(dt, torch.dtype):
            raise TypeError(
                f"ProgramInput dtype {name!r} is not supported by torch {torch.__version__} on {device}"
            )
        return dt

    def transfer(x):
        if not isinstance(x, ProgramInput):
            return x
        dt = resolve_torch_dtype(x.dtype)
        if x.dtype in {"f8e4m3fn", "f8e5m2"}:
            raw = torch.from_numpy(x.data.copy()).reshape(x.shape)
            raw = raw if device == "cpu" else transfer_to_device(raw, device)
            return raw.view(dt)
        cpu_tensor = x.to_torch_cpu(dt)
        return cpu_tensor if device == "cpu" else transfer_to_device(cpu_tensor, device)

    return [transfer(x) for x in args_in]


def _parse_ir_permissions(ir_text: str) -> list[str]:
    found: list[str] = []
    if "kir.author_fastmath" in ir_text:
        found.append("kir.author_fastmath")
    for m in re.finditer(r'"denormal-fp-math"\s*=\s*"([^"]+)"', ir_text):
        val = m.group(1)
        if val not in ("ieee", "ieee,ieee") and f"denormal-fp-math={val}" not in found:
            found.append(f"denormal-fp-math={val}")
    for m in re.finditer(r'kir\.normalization\s*=\s*"([^"]+)"', ir_text):
        val = m.group(1)
        if val != "source" and f"kir.normalization={val}" not in found:
            found.append(f"kir.normalization={val}")
    if "allow_subnormal_ftz" in ir_text:
        found.append("allow_subnormal_ftz")
    for m in re.finditer(r"fastmath<([^>]+)>", ir_text):
        flags = m.group(1)
        if flags != "none" and f"fastmath<{flags}>" not in found:
            found.append(f"fastmath<{flags}>")
    return found


def extract_intent_permissions(kernel, call, args, backend: str, *, outputs=None) -> dict:
    """Read active numerical permissions and citations from artifact receipt or parsed IR."""
    receipt = getattr(call, "receipt", None) or getattr(getattr(call, "artifact", None), "receipt", None)
    if isinstance(receipt, dict):
        for key in ("numerical_permissions", "permissions", "effective_permissions"):
            if isinstance(receipt.get(key), dict):
                return dict(receipt[key])
    cached = getattr(kernel, "_bench_permissions_cache", None)
    if cached is not None:
        return dict(cached)

    members = []
    if hasattr(kernel, "args"):
        members.append((kernel, args, outputs))
    elif hasattr(kernel, "bind"):
        steps, _ = kernel.bind(*args)
        for _, member in steps:
            if hasattr(member, "kernel"):
                members.append((member.kernel, member.inputs, member.outputs))

    fastmath = "none"
    denormal_mode = "ieee,ieee"
    deviations = []
    seen_devs = set()
    ir_perms: list[str] = []
    for mk, m_in, m_out in members:
        with mk.compilation_target(*m_in, outputs=m_out) as target:
            ex = target.describe().get("exits", {}).get(backend, {})
            num = ex.get("numerical", {})
            if num.get("fastmath", "none") != "none":
                fastmath = num["fastmath"]
            if num.get("denormal_mode", "ieee,ieee") not in ("ieee", "ieee,ieee"):
                denormal_mode = num["denormal_mode"]
            for ref in ex.get("semantic_references", ()):
                if ref.get("reference_default") and ref.get("effective") != ref.get("reference_default"):
                    if ref["id"] not in seen_devs:
                        seen_devs.add(ref["id"])
                        deviations.append(
                            {
                                "id": ref["id"],
                                "effective": ref["effective"],
                                "reference_default": ref["reference_default"],
                                "citation": ref.get("citation", ""),
                                "reason": ref.get("reason", ""),
                                "source": ref.get("source", ""),
                            }
                        )
            raw_ir = mk.root if mk.root is not None else mk.compiler.root_ir(mk.source)
            for item in _parse_ir_permissions(raw_ir.decode("utf-8", errors="replace")):
                if item not in ir_perms:
                    ir_perms.append(item)

    result = {
        "backend": backend,
        "fastmath": fastmath,
        "denormal_mode": denormal_mode,
        "ir_permissions": ir_perms,
        "deviations": deviations,
    }
    try:
        kernel._bench_permissions_cache = result
    except Exception:
        pass
    return result


def _kernel_compiler_and_target(kernel):
    if hasattr(kernel, "compiler"):
        return kernel.compiler, getattr(kernel, "target", None)
    members = getattr(kernel, "kernels", None)
    if isinstance(members, dict) and members:
        first = next(iter(members.values()))
        return getattr(first, "compiler", None), getattr(first, "target", None)
    return None, None


def _receipt(call):
    return getattr(call, "receipt", None) or getattr(getattr(call, "artifact", None), "receipt", None)


def extract_intent_provenance(kernel, call, env, backend: str, *, artifact_file=None):
    """Record the exit, compiler version, decisions and downstream toolchains."""
    import intentdsl
    from intentdsl.native import unpack

    _, target = _kernel_compiler_and_target(kernel)
    receipt = _receipt(call) or {}
    if artifact_file:
        saved, _ = unpack(Path(artifact_file).read_bytes())
        receipt = {**saved, **receipt}
    product = {"name": "intentdsl", "version": intentdsl.__version__}
    artifact = {key: receipt[key] for key in (
        "decisions",
        "exit", "calibration", "reuse") if key in receipt}
    artifact.setdefault("exit", backend)
    tc = receipt.get("downstream_toolchains")
    if tc is None and target is not None and hasattr(target, "toolchain_provenance"):
        tc = target.toolchain_provenance()
    return {"product": product, "artifact": artifact, "downstream_toolchains": tc or {}}


def _try_allocate_sentinel_outputs(kernel, args, device: str, guard: SentinelGuard):
    if not hasattr(kernel, "args"):
        return None
    signature = kernel.args
    if getattr(kernel, "generic", False):
        _, signature = kernel.bound_signature(args)
    outs = [a for a in signature if a["direction"] == "Out"]
    if not outs:
        return None
    adapter = find_device_adapter(device)
    if adapter is not None and any(not adapter.supports_prebound_dtype(o["dtype"]) for o in outs):
        return None
    non_outs = [a for a in signature if a["direction"] != "Out"]
    # The bound signature can include trailing defaulted scalar arguments.
    # These add no dimensions and must not suppress the output sentinels.
    if len(non_outs) < len(args) or any(
        spec["direction"] != "Scalar" for spec in non_outs[len(args):]
    ):
        return None
    dim_map = {}
    sample = None
    for spec, val in zip(non_outs, args):
        if spec["direction"] == "Scalar":
            continue
        if sample is None:
            sample = val
        for axis, extent in zip(spec["dims"], val.shape):
            if not isinstance(axis, int):
                dim_map[axis] = int(extent)
    if sample is None:
        return None
    shapes = []
    for out_spec in outs:
        resolved = []
        for d in out_spec["dims"]:
            if isinstance(d, int):
                resolved.append(d)
            elif d in dim_map:
                resolved.append(dim_map[d])
            else:
                return None
        shapes.append((resolved, out_spec["dtype"], out_spec["name"]))
    import numpy as np

    if isinstance(sample, np.ndarray):
        bufs = [guard.allocate_numpy(sh, dt, label=nm) for sh, dt, nm in shapes]
    else:
        bufs = [guard.allocate_torch(sh, dt, sample.device, label=nm) for sh, dt, nm in shapes]
    return bufs[0] if len(bufs) == 1 else tuple(bufs)


def bind(name, backend, args, env, device):
    from ..intent_examples import load_intent_examples

    examples = load_intent_examples(env)
    mutable = {
        "adamw": (1, 2, 3),
        "rope": (0, 1),
        "batch_norm": (3, 4),
        "cholesky": (0,),
        "moe_alignment_into": (1,),
    }.get(name, ())
    return bind_definition(
        getattr(examples, name),
        backend,
        args,
        env,
        device,
        author_program=name,
        mutable_indices=mutable,
    )


def _view_rejection(kernel, definition, args, error):
    try:
        from intentdsl.signature import SignatureMismatch
    except ImportError:
        SignatureMismatch = ()
    rejection = error
    while rejection is not None:
        if isinstance(rejection, SignatureMismatch):
            return str(error)
        rejection = rejection.__cause__
    message = str(error).splitlines()[0] if str(error) else ""
    binder_rejected = isinstance(error, ValueError) and message.startswith(
        ("invalid view for ", "inconsistent dimension "))
    rank_error = isinstance(error.__cause__, IndexError)
    if not binder_rejected and not rank_error:
        return None
    signatures = []
    if hasattr(kernel, "args"):
        formals = (a for a in kernel.args if a["direction"] != "Out")
        signatures.append([(a["name"], v, a) for a, v in zip(formals, args)])
    elif hasattr(definition, "steps"):
        # A program may query an input dimension to allocate workspace before
        # its member kernel gets to bind that same input. Read the declared
        # member signature for directly forwarded arguments.
        actual = definition.signature.bind_partial(*args).arguments
        for step in definition.steps:
            if step[0] != "call":
                continue
            signatures.append([(slot, actual[slot], spec)
                               for slot, spec in zip(step[2], kernel.kernels[step[1]].args)
                               if isinstance(slot, str) and slot in actual])
    inspect = kernel.compiler.runtime("kir", "binding.views").inspect
    for inputs in signatures:
        dimensions = {}
        for name, value, spec in inputs:
            if spec["direction"] in {"Out", "Scalar"} or not hasattr(value, "shape"):
                continue
            view = inspect(value)
            axes = tuple(spec["dims"])
            wrong_rank = len(view.shape) != len(axes)
            wrong_shape = any(size != (axis if isinstance(axis, int) else dimensions.setdefault(axis, size))
                              for axis, size in zip(axes, view.shape))
            dtype = "i64" if spec["dtype"] == "index" else spec["dtype"]
            if wrong_rank or (binder_rejected and (view.dtype != dtype or wrong_shape)):
                return f"{name}: expected {spec['dtype']}{axes}, got {value.dtype}{tuple(value.shape)}; {error}"
    return None


def native_launch(call, requested):
    """Bind a unique downstream schedule by its public knobs, not a row position."""
    if not isinstance(requested, dict) or not requested:
        raise ValueError("expected a nonempty set of native launch parameters")
    def resolve(rows):
        matching = [row for row in rows if all(
            k in row.get("native", {}) and row["native"][k] == v for k, v in requested.items())]
        if len(matching) != 1:
            raise ValueError(f"expected one native launch for {requested}, found {len(matching)}")
        return matching[0]["id"]

    if hasattr(call, "launch_rows"):
        ids = tuple(resolve(rows) for rows in call.launch_rows())
        return call.bind_rows(ids)
    return call.bind_row(resolve(call.artifact.data["rows"]))


def matrix_issue_sites(data):
    """Count emitted BANG C sites once per carry/no-carry pair outside timing."""
    from collections import Counter

    source = data["source"]
    shapes = Counter()
    for line in source.splitlines():
        if "__bang_conv(" not in line:
            continue
        # A dynamic carry selects one of the two mutually exclusive calls.
        if line.count("__bang_conv_partial(") != 1 or line.count("__bang_conv(") != 1:
            raise ValueError("unpaired matrix issue site")
        dims = re.findall(r", (\d+), (\d+), 1, 1, 1, 1, 1, (\d+)\);", line)
        if len(dims) != 2 or dims[0] != dims[1]:
            raise ValueError("inconsistent matrix issue branches")
        k, m, n = map(int, dims[0])
        shapes[m, n, k] += 1
    row, = data["rows"]
    return dict(launch_tiles=data["grid"][0], participants=row["tasks"], private_bytes=row["bytes"],
                issues=[[*shape, count] for shape, count in sorted(shapes.items())],
                filter_sites=source.count("__MLU_WRAM_SIZE__"),
                async_inputs=sum("__memcpy_async(" in l and "GDRAM2NRAM" in l
                                 for l in source.splitlines()),
                barrier_sites=source.count("__sync_cluster("))


def bind_definition(
    definition,
    backend: str,
    args,
    env,
    device: str,
    *,
    author_program: str | None = None,
    mutable_indices: tuple[int, ...] = (),
    configuration=None,
    extra_metadata: dict | None = None,
):
    import intentdsl

    options = env.options.get("compiler", {})
    jit_kwargs = {k: options[k] for k in ("fpmath_mode", "fast_math", "denormal_fp_math", "numerics") if k in options}
    if "program_fusion" in options:
        jit_kwargs["program_fusion"] = options["program_fusion"]
    cfg = options.get("configuration") if configuration is None else configuration
    # A fixed intervention or a replay of an archived program must not
    # silently introduce a new structural search in another decision.
    tuning = options.get("tuning", "launch" if cfg is not None else env.options.get("schedule_search"))
    kernel = intentdsl.jit(
        definition,
        backend=backend,
        library=options.get("library") or env.compiler,
        configuration=cfg,
        tuning=tuning,
        **jit_kwargs,
    )
    if not mutable_indices and hasattr(kernel, "args"):
        non_outs = [a for a in kernel.args if a["direction"] != "Out"]
        mutable_indices = tuple(i for i, a in enumerate(non_outs) if a["direction"] == "InOut")
    original = [(args[i], args[i].clone() if hasattr(args[i], "clone") else args[i].copy()) for i in mutable_indices]
    guard = SentinelGuard()

    measured = {"artifact_file": options["artifact_file"]} if options.get("artifact_file") else {}
    try:
        prebound_outputs = _try_allocate_sentinel_outputs(kernel, args, device, guard)
        if prebound_outputs is not None:
            call = kernel.prepare(*args, outputs=prebound_outputs, **measured)
        else:
            call = kernel.prepare(*args, **measured)
    except (FileNotFoundError, ImportError, ModuleNotFoundError):
        raise
    except Exception as exc:
        # Only translate a rejection from Intent's view binder. Native
        # legalization failures and numerical mismatches keep their own status.
        reason = _view_rejection(kernel, definition, args, exc)
        if reason is not None:
            raise UnsupportedSignature(f"{author_program or definition.name}: {reason}") from exc
        if not getattr(exc, "stage", None) and not getattr(exc, "status", None):
            try:
                exc.stage = "compile"
            except Exception:
                pass
        try:
            exc.provenance = extract_intent_provenance(
                kernel, None, env, backend, artifact_file=options.get("artifact_file")
            )
        except Exception:
            pass
        raise
    if "native" in options:
        if "row_id" in options:
            raise ValueError("choose a native launch or a row, not both")
        call = native_launch(call, options["native"])
    elif "row_id" in options:
        call = call.bind_row(options["row_id"])

    input_ids = {
        id(v)
        for v in args
        if not isinstance(v, (int, float, bool))
    }

    def _seed_program_outputs():
        out = call.result()
        leaves = out if isinstance(out, (tuple, list)) else (out,)
        for leaf in leaves:
            if id(leaf) not in input_ids:
                seed_sentinel(leaf)

    def reset():
        for dest, value in original:
            if device == "cpu" and not hasattr(dest, "copy_"):
                dest[...] = value
            else:
                dest.copy_(value)
        if prebound_outputs is not None:
            guard.reset()
        else:
            _seed_program_outputs()

    metadata = {}
    if cfg is not None:
        metadata["compiler_configuration"] = cfg
    if tuning is not None:
        metadata["tuning_policy"] = tuning
    if "program_fusion" in options:
        metadata["program_fusion"] = options["program_fusion"]
    if "native" in options:
        metadata["native_launch"] = options["native"]
    if author_program is not None:
        metadata["author_program"] = author_program
    if extra_metadata:
        metadata.update(extra_metadata)

    def compile_fn():
        call.compile()
        metadata["cold_compile"] = call.compilation_report()
        if (os.environ.get("GPU_WINDOW_SOCKET") and str(device).startswith("cuda")
                and getattr(call, "tune", None) and call.winning is None):
            from ..harness.timing import tuning_window
            with tuning_window(device, metadata):
                call.tune()

    def selection():
        report = call.tuning_report()
        if backend == "rvv" and env.options.get("record_product_work"):
            from ..studies.records import record_sites
            report = dict(report, record_sites=record_sites(call))
        if backend in ("triton", "cutile") and env.options.get("record_segment_work"):
            from .segment_work import segment_sites
            from ..harness.devices.cubin import selected_sites
            report = dict(report, segment_sites=segment_sites(call.artifact.data),
                          instruction_sites=selected_sites(call, report))
        if backend == "bangc" and env.options.get("record_matrix_issues"):
            report = dict(report, matrix_issues=matrix_issue_sites(call.artifact.data))
        if backend == "cutile" and os.environ.get("INTENT_BENCH_CUTILE_RESOURCES") == "1":
            from ..harness.devices.cubin import collect_images
            collect_images(call, report)
        if env.options.get("record_candidates"):
            # Explain after first return, outside all timed invocations. Use
            # the original bound strides, aliases and physical target.
            with kernel.compilation_target(*args, outputs=prebound_outputs) as target:
                _, trace = target.compile(kernel.root, exit=backend, explain=True,
                                          after="kir@canonical" if call.batch_shapes else None)
            receipt = getattr(call, "model_receipt", None) or _receipt(call)
            if not receipt or receipt["decisions"] != trace["decisions"]:
                raise ValueError("explanation disagrees with the actual executable")
            report = dict(report, model_decisions=trace["decisions"], decisions=_receipt(call)["decisions"], candidates=[
                dict(family=event["family"], **event["details"])
                for event in trace["events"] if event["action"] == "candidate"
            ])
        return report

    execute = getattr(call, "execute", call.launch)
    prepared = PreparedCall(
        execute,
        call.result,
        device=device,
        compile=compile_fn,
        tuning_report=selection,
        reset=reset,
        metadata=metadata,
        sentinel_guard=guard,
        replayable=not original,
        permissions=lambda: extract_intent_permissions(kernel, call, args, backend, outputs=prebound_outputs),
        provenance=lambda: extract_intent_provenance(
            kernel, call, env, backend, artifact_file=options.get("artifact_file")
        ),
    )
    return attach_device_call(prepared, native_source=call, reset=reset if original else None)
