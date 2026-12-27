"""Adapter calls for the individual CUDA sources in the comparison tables."""

from functools import cache
from importlib import import_module
from pathlib import PurePosixPath

from ..model import PreparedCall
from ..source_support import cutile_compiler_timeout
from ..source_support import functional_launch, initial_launch, official_source, runtime_module, tilegym_source
from ..studies.archive import catalog


@cache
def adapter(source, name):
    paths = {row.adapter for row in catalog() if row.source == "gpu" and
             row.corpus == source and row.kernel == name}
    if len(paths) != 1:
        raise ValueError((source, name, paths))
    path = PurePosixPath(paths.pop()).relative_to("gpu/baselines", source)
    return str(PurePosixPath("references") / path)


def triton(name, path, data):
    import torch
    if name == "fp8_groupwise_quantize":
        import os
        from pathlib import Path
        os.environ["TRITON_ALLOW_NON_CONSTEXPR_GLOBALS"] = "1"
        loader = runtime_module(None, "references/meta-applied-ai/support/runtime.py", "reference_meta_quant")
        source = Path(__file__).parents[1] / (path.removesuffix("_runtime.py") + ".py")
        module = loader.load_source(source, "reference_groupwise_quant")
        return functional_launch(lambda: module.float8_groupwise_quantize(data[0], 128))
    if name == "scaled_fp8_splitk_gemm":
        import triton
        module = runtime_module(None, path.removesuffix("_runtime.py") + ".py", "reference_splitk")
        left, right, out, sa, sb = data
        m, _, splits, block = left.shape
        n = right.size(-1)
        a, b = left.view(m, -1), right.view(-1, n)
        grid = (triton.cdiv(m, 64) * triton.cdiv(n, 64), splits)
        def launch():
            module.scaled_gemm_splitk[grid](
                a, b, out, *a.stride(), *b.stride(), *out.stride(), sa, sb, m, n, a.size(1),
                64, 64, block, splits, 8, num_stages=3, num_warps=8)
        initial_launch(launch, side="source")
        return PreparedCall(launch, lambda: out, reset=out.zero_)

    if name in ("moe_expert_projection", "moe_splitk_expert_projection"):
        return routed_product("triton", name, path, data)

    if name == "causal_conv1d":
        module = runtime_module(None, path.removesuffix("_runtime.py") + ".py", "source_causal_conv1d")
        x, w, bias = data
        return functional_launch(lambda: module.causal_conv1d_fwd(x, w, bias=bias, activation="silu"))
    runtime = runtime_module(None, path, "reference_triton_" + name)
    if name == "padded_rope_cache_update":
        return padded_cache(runtime.load_source(), data)
    if name == "varlen_causal_conv1d":
        from pathlib import Path
        x, offsets, _, weight, bias = data
        chunks = runtime.RUNTIME._prepare_chunk_indices(offsets, 64)
        module = runtime.RUNTIME.load_causal_conv(Path(runtime.__file__).with_name("ops.py"))
        call = functional_launch(lambda: module.causal_conv1d_fwd(
            x.unsqueeze(0), weight, bias, None, output_final_state=True, activation="silu",
            cu_seqlens=offsets, chunk_indices=chunks, BT=64))
        original = call.result
        def result():
            output, state = original()[:2]
            return output.squeeze(0), state.transpose(1, 2)
        call.result = result
        return call
    if name == "grouped_gemm":
        return _grouped_gemm(runtime, data)
    if name == "qkv_projection_pipeline":
        return _qkv(runtime.load_source(), data)
    if name == "scaled_index_add":
        module = runtime.load_source()
        return PreparedCall(lambda: module.scaled_index_add_fwd(*data), lambda: data[0])
    if name in ("flaggems_conv1d", "flaggems_group_norm_backward"):
        return functional_launch(lambda: runtime.upstream(data))
    if name == "index_select":
        x, ids = data
        out = x.new_empty((ids.numel(), x.size(1)))
        module = runtime.load_source()
        return PreparedCall(lambda: module.index_select_cat_fwd(out, x, ids), lambda: out)
    if name == "flaggems_histogram":
        x, = data
        bins = torch.zeros(256, device=x.device, dtype=torch.int32)
        kernel = runtime.MODULE.histc_kernel_simple[(runtime.MODULE.triton.cdiv(x.numel(), 1024),)]
        return PreparedCall(lambda: kernel(x, bins, x.numel(), 256, 0., 256., BLOCK_SIZE=1024),
                            lambda: bins, reset=bins.zero_)
    if name == "rotary_embedding":
        return functional_launch(lambda: runtime.source.apply_rotary(*data))
    if name == "rope_qk":
        return rotary_pair(data, runtime.load_rope_forward())
    if name == "flaggems_embedding_lookup":
        table, indices = data
        return functional_launch(lambda: runtime.upstream((indices, table)))
    if name == "flaggems_triangular_solve":
        lower, initial = data
        out = initial.clone()
        return PreparedCall(lambda: runtime.upstream((lower, out)), lambda: out,
                            reset=lambda: out.copy_(initial))
    if name == "xformers_rms_norm":
        module = runtime.load_source()
        return functional_launch(lambda: module._rms_norm_forward(data[0], data[1], data[3]))
    if name == "flash_attention_forward":
        fn = runtime.load_attention()
        specialized = torch.cuda.get_device_capability()[0] == 10
        q, k, v, scale = data
        return functional_launch(lambda: fn(q, k, v, True, scale, specialized))
    if name == "mamba_chunk_state":
        fn = import_module("mamba_ssm.ops.triton.ssd_chunk_state")._chunk_state_fwd
        return functional_launch(lambda: fn(*data, states_in_fp32=True))
    if name == "mamba_chunk_scan":
        fn = import_module("mamba_ssm.ops.triton.ssd_chunk_scan")._chunk_scan_fwd
        return functional_launch(lambda: fn(*data[:6], D=data[6])[0])
    if name == "splitk_paged_attention":
        return functional_launch(lambda: runtime.upstream((*data[:6], data[7])))
    if name == "paged_gqa_decode":
        module = runtime.RUNTIME.load_source(
            runtime.ROOT / "attention/paged_decode/triton_decode_attention.py",
            "reference_triton_paged_gqa_source")
        q, keys, values, _, table, lengths, cuts, scale = data
        batch, heads, width = q.shape
        splits = (cuts.size(0) - 1) // batch
        page_table = table.view(batch, -1)
        output = torch.empty_like(q)
        lse = torch.empty((batch, heads), device=q.device, dtype=torch.float32)
        partial = torch.empty((batch, heads, splits, width + 1), device=q.device, dtype=torch.float32)

        def launch():
            module.decode_attention_fwd(q, keys, values, output, lse, page_table, lengths, partial,
                                        splits, scale, page_size=keys.size(1))
        return PreparedCall(launch, lambda: output)
    if name == "mamba_state_passing":
        fn = import_module("mamba_ssm.ops.triton.ssd_state_passing")._state_passing_fwd
        return functional_launch(lambda: fn(*data))
    return functional_launch(lambda: runtime.upstream(data))


def padded_cache(module, data):
    import torch
    packed, lengths, theta, scale = data
    batch, heads, d = packed.shape
    q, k, v = (x.contiguous().unsqueeze(0) for x in packed.split((32, 8, 8), dim=1))
    query = torch.empty_like(q)
    keys = q.new_empty((1, batch * 8193, 8, d))
    values = torch.empty_like(keys)
    offsets = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    bases = offsets * 8193
    def strides(x):
        return x.stride(1), 0, x.stride(-2)
    def launch():
        module._rope_padded_kernel[(1, batch, heads)](
            q, k, v, query, keys, values, offsets, bases, lengths, theta, scale,
            False, 0, 0, 0, 0, None, None, 32, 40, 1, d,
            *strides(q), *strides(k), *strides(v), *strides(keys), *strides(values),
            offsets.stride(0), bases.stride(0), lengths.stride(0), *strides(query), 0, "f32",
            const_batch_strides=False, cache_padding_length=0, seqlenk_shift=0,
            BLOCK_SIZE=128, adjacents=False, num_warps=1)
    initial_launch(launch, side="source")
    result = (query.squeeze(0), keys.view(batch, 8193, 8, d)[:, -1],
              values.view(batch, 8193, 8, d)[:, -1])
    return PreparedCall(launch, lambda: result)


def rotary_pair(data, function):
    x, y, c, s = data
    q, k = x.clone(), y.clone()
    def reset():
        q.copy_(x)
        k.copy_(y)
    def launch():
        nonlocal result
        result = function(q, k, c, s)
    result = None
    return PreparedCall(launch, lambda: result[:2] if result is not None else (q, k), reset=reset)


def routed_product(source, name, path, data):
    import torch
    from pathlib import Path

    x, offsets, routes, weights = data
    experts, columns, _ = weights.shape
    top = routes.numel() // len(x)
    # Both source programs consume precomputed routing metadata. Preparation
    # is outside the operator, identical to the comparison's CSR input scope.
    ids = torch.empty_like(routes)
    ids[routes.long()] = torch.arange(experts, device=x.device, dtype=torch.int32).repeat_interleave(
        offsets.diff().long())
    ids = ids.view(len(x), top)
    out = x.new_zeros((len(x), top, columns))
    if source == "cutile":
        runtime = runtime_module(None, path, "cutile_moe_runtime")
        ids = ids.long()
        ordered, blocks, padded, _, _ = runtime.align.moe_align_block_size(ids, 128, experts)
        factors = x.new_full(ids.shape, 1 / top)
        config = dict(TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=64,
                      GROUP_SIZE_M=32, num_warps=8, num_stages=4)
        def launch():
            runtime.source.invoke_fused_moe_kernel(
                x, weights, out, None, None, factors, ids, ordered, blocks, padded,
                False, top, config, torch.bfloat16, False)
        return PreparedCall(launch, lambda: out)
    split = name == "moe_splitk_expert_projection"
    setup = runtime_module(None, "references/meta-applied-ai/moe/support/projection_runtime.py",
                           "triton_moe_setup")
    module = setup._runtime_module().load_source(
        Path(__file__).parent.parent / (path.removesuffix("_runtime.py") + ".py"),
        "triton_" + name, stub_vllm=True)
    config = (dict(block_m=32, block_n=64, block_k=64, group_m=8, split_k=2) if split else
              dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, GROUP_SIZE_M=8))
    ordered, blocks, padded = setup._balanced_metadata(ids, 32 if split else 64, experts)
    factors = torch.full(ids.shape, 1 / top, dtype=torch.float32, device=x.device)
    def launch():
        module.invoke_fused_moe_kernel(
            x, weights, out, factors, ids, ordered, blocks, padded, False, top, config)
    return PreparedCall(launch, lambda: out, reset=out.zero_ if split else None)


def tile_context(name, path, data):
    import torch

    split = name in ("attention_sink_decode", "gemma_decode", "splitk_mla_decode")
    module = tilegym_source(None, path.removesuffix("_runtime.py") + ".py", name,
                            needs_utils=split, needs_splitk=split)
    if name == "absorbed_mla_decode":
        return functional_launch(lambda: module.mla_decoding(*data)[0])
    if name == "mla_prefill":
        q, qr, k, kr, v, scale = data
        return functional_launch(lambda: module.tile_mla(q, k, v, qr, kr, is_causal=True, scaling=scale))
    if name == "attention_sink_prefill":
        q, k, v, sinks, scale = data
        b, h, n, d = q.shape
        query = q.transpose(1, 2).contiguous().view(b, n, k.size(1), h // k.size(1), d)
        key, value = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
        start = torch.zeros(1, dtype=torch.int32, device=q.device)
        def prefill():
            y = module.attention_sink(query, key, value, sinks, scale, None, start)
            return y.view(b, n, h, d).transpose(1, 2)
        return functional_launch(prefill)
    if name == "attention_sink_decode":
        q, k, v, sinks, start, scale = data
        query = q.view(len(q), 1, k.size(2), q.size(1) // k.size(2), q.size(2))
        return functional_launch(lambda: module.attention_sink_decode(
            query, k, v, sinks, scale, start_q=start, kv_len_per_split=256))
    if name == "gemma_decode":
        q, k, v, scale, window, cap = data
        return functional_launch(lambda: module.gemma_fmha_decode(
            q, k, v, sm_scale=scale, window_size=window, soft_cap=cap, kv_len_per_split=256))
    metadata = {}
    if name == "splitk_attention_reduce":
        from types import SimpleNamespace
        part, lse = data
        b, h, splits, d = part.shape
        out = part.new_empty((b, h, d))
        configs = tuple(SimpleNamespace(NUM_KV_SPLITS_POW2=1 << (splits-1).bit_length(),
                                        TILE_D=tile, ACCESS_FORM=form, occupancy=occ, num_ctas=ctas)
                        for tile in (32, 64, 128, 256) for form in (1, 2, 3)
                        for occ in (1, 2) for ctas in (1, 2))
        timeout = cutile_compiler_timeout(torch.cuda.get_device_capability(part.device))
        metadata.update(compiler_timeout_s=timeout, candidate_count=len(configs))
        def launch():
            module.splitk_reduce(part, lse, out, 8192, tuning_configs=configs, compiler_timeout=timeout)
    elif name == "splitk_mla_decode":
        import cuda.tile as ct
        q, qr, k, kr, scale = data
        b, h, d = q.shape
        n, span = k.size(1), 512
        splits = n // span
        part = q.new_empty((b, h, splits, d))
        lse = q.new_empty((b, h, splits), dtype=torch.float32)
        out = torch.empty_like(q)
        def launch():
            ct.launch(torch.cuda.current_stream(), ((h+15)//16, b, splits),
                      module._naive_absorb_mla_transpose_kernel,
                      (q, qr, k, k, kr, part, lse, scale, b, h, n, splits, span, d, 16, 128, qr.size(2), True))
            module.splitk_reduce(part, lse, out, n)
    else:
        raise KeyError(name)
    initial_launch(launch, side="source")
    return PreparedCall(launch, lambda: out, metadata=metadata)


def tile_mixing(name, data):
    import cuda.tile as ct
    import torch

    module = tilegym_source(None, "references/tilegym/mhc/fused/mhc.py", "mhc")
    streams = 4
    if name == "mhc_sinkhorn":
        values, = data
        packed = values.new_zeros((len(values), streams * (streams + 2)))
        view = packed[:, 2 * streams:].view_as(values)
        def reset():
            view.copy_(values)
        def balance():
            module.mhc_sinkhorn(packed, streams)
        reset()
        initial_launch(balance, side="source")
        return PreparedCall(balance, lambda: view, reset=reset)
    if name == "mhc_apply_residual":
        residual, layer, post, matrix = data
        packed = residual.new_zeros((len(residual), streams * (streams + 2)))
        packed[:, streams:2*streams] = post
        packed[:, 2*streams:] = matrix.flatten(1)
        return functional_launch(lambda: module.mhc_apply_residual(
            residual.flatten(1), layer, packed, streams).view_as(residual))
    x, w, bias = data
    m, k = x.shape
    n = w.size(1)
    parts, squares, config = initial_launch(lambda: module._cutile_autotune_mhc_split_gemm_rms(
        torch.cuda.current_stream(), x, w, m, n, k), side="source")
    tm, tn, tk = config.TILE_SIZE_M, config.TILE_SIZE_N, config.TILE_SIZE_K
    rows, cols, splits = (m + tm - 1) // tm, (n + tn - 1) // tn, config.SPLIT_K
    output = x.new_empty((m, n))
    rms = x.new_empty((m, 1), dtype=torch.float32)
    def launch():
        stream = torch.cuda.current_stream()
        ct.launch(stream, (rows*cols, splits, 1), module._mhc_split_gemm_rms_kernel,
                  (x, w, parts, squares, m, n, k, tm, tn, tk, splits, config.GROUP_SIZE_M))
        ct.launch(stream, (rows, cols, 1), module._mhc_finalize_scale_bias_sigmoid_kernel,
                  (parts, squares, output, rms, streams, 1., 1., 1., bias, m, n, k, tm, tn, splits))
    initial_launch(launch, side="source")
    return PreparedCall(launch, lambda: (output, rms))


def cutile(name, path, data):
    if name == "sparse_mla_prefill":
        module = tilegym_source(None, path.removesuffix("_runtime.py") + ".py", name)
        q, qr, k, v, kr, ids, scale = data
        query = q.transpose(0, 1).contiguous().unsqueeze(0)
        rotation = qr.transpose(0, 1).contiguous().unsqueeze(0)
        slots = ids[None, :, None, :]
        def launch():
            y = module.tile_sparse_mla(query, k[None, None], v[None, None], slots, rotation,
                                       kr[None, None], is_causal=True, scaling=scale)
            return y[0].transpose(0, 1)
        return functional_launch(launch)
    if name == "attention_backward":
        runtime = runtime_module(None, path, "cutile_attention_backward_runtime")
        return functional_launch(lambda: runtime.upstream((*data, True)))
    if name in ("mhc_apply_residual", "mhc_sinkhorn", "mhc_gemm_rms_scale"):
        return tile_mixing(name, data)
    if name in ("attention_sink_prefill", "attention_sink_decode", "gemma_decode", "mla_prefill",
                "absorbed_mla_decode", "splitk_mla_decode", "splitk_attention_reduce"):
        return tile_context(name, path, data)
    if name == "grouped_gemm":
        import torch
        module = tilegym_source(None, path.removesuffix("_runtime.py") + ".py", name)
        x, offsets, weights = data
        groups = list(x.split(offsets.diff().tolist()))
        banks = list(weights.unbind())
        call = functional_launch(lambda: module.group_gemm(groups, banks, static_persistent=True,
                                                            transpose_b=False))
        result = call.result
        call.result = lambda: torch.cat(tuple(result()))
        return call
    if name == "moe_expert_projection":
        return routed_product("cutile", name, path, data)
    if name in ("dropout", "sliding_window_attention", "grouped_flash_decode"):
        split = name == "grouped_flash_decode"
        module = tilegym_source(None, path.removesuffix("_runtime.py") + ".py", name,
                                needs_utils=split, needs_splitk=split)
        if name == "dropout":
            import torch
            from types import SimpleNamespace
            x, mixed, prob, _ = data
            if mixed != module._mix_seed(12345):
                raise ValueError("the original counter seed does not match")
            configs = tuple(SimpleNamespace(TILE_SIZE=1 << n, ACCESS_FORM=form)
                            for n in range(5, 15) for form in (1, 2, 3))
            timeout = cutile_compiler_timeout(torch.cuda.get_device_capability(x.device))
            call = functional_launch(lambda: module.dropout(
                x, 12345, p=prob, training=True, inplace=False, tuning_configs=configs,
                compiler_timeout=timeout))
            call.metadata.update(compiler_timeout_s=timeout, candidate_count=len(configs))
            return call
        if split:
            return functional_launch(lambda: module.fmha_decode(*data, kv_len_per_split=256))
        q, k, v, _, window = data
        return functional_launch(lambda: module.tile_swa_attention(q, k, v, window_size=window,
                                                                  is_causal=True))
    if name in ("dense_gemm", "batched_gemm", "tilegym_dense_gemm"):
        from . import cutile_contractions

        module = (official_source(None, path, name) if name == "dense_gemm" else
                  tilegym_source(None, path.removesuffix("_runtime.py") + ".py", name))
        return cutile_contractions.prepare(name, module, data)
    if name in ("geglu", "rope_qk"):
        file = "activation/fused/geglu.py" if name == "geglu" else "position/rope/rope.py"
        module = tilegym_source(None, "references/tilegym/" + file, name, needs_gelu=name == "geglu")
        if name == "rope_qk":
            return rotary_pair(data, module.apply_rope_base)
        return functional_launch(lambda: module.geglu(data[0], dim=-1, approximate="tanh"))
    if name == "official_fmha":
        module = official_source(None, path, name)
        q, k, v, scale = data
        group = q.size(1) // k.size(1)
        config = initial_launch(
            lambda: module["tune_cutile_fmha"](q, k, v, scale, query_group_size=group, causal=True),
            side="source",
        )
        kernel = module["fmha_kernel"].replace_hints(num_ctas=config.num_ctas, occupancy=config.occupancy)
        return functional_launch(lambda: module["cutile_fmha"](
            q, k, v, qk_scale=scale, query_group_size=group, causal=True,
            tile_m=config.TILE_M, tile_n=config.TILE_N, kernel=kernel))
    if name == "gelu":
        module = tilegym_source(None, "references/tilegym/activation/fused/gelu.py", name)
        return functional_launch(lambda: module.gelu(data[0], approximate="tanh"))
    source = path.removesuffix("_runtime.py") + ".py"
    module = tilegym_source(None, source, name, needs_utils=name in ("rms_norm", "recurrent_gated_delta", "chunk_gated_delta"))
    if name == "rms_norm":
        x, w, _, eps = data
        return functional_launch(lambda: module.rms_norm(x, (x.size(-1),), w, eps, mode="multi_wave_reload"))
    if name == "silu_and_mul":
        return functional_launch(lambda: module.silu_and_mul(data[0]))
    if name == "dense_attention_forward":
        return functional_launch(lambda: module.tile_fmha(*data[:3], is_causal=True))
    if name == "chunk_gated_delta":
        return functional_launch(lambda: module.chunk_gated_delta_rule(
            *data[:5], chunk_size=64, initial_state=None, output_final_state=True,
            use_qk_l2norm_in_kernel=False))
    if name == "recurrent_gated_delta":
        import torch
        timeout = cutile_compiler_timeout(torch.cuda.get_device_capability(data[0].device))
        # The archived adapter used the provider's own recurrent search,
        # with the suite timeout and no explicit matrix search space.
        call = functional_launch(lambda: module.recurrent_gated_delta_rule(
            *data[:5], initial_state=None, output_final_state=True, compiler_timeout=timeout))
        call.metadata.update(compiler_timeout_s=timeout)
        return call
    raise ValueError(name)


def _restrict(autotuner, allowed, signature):
    configs = [c for c in autotuner.configs if signature(c) in allowed]
    if len(configs) != len(allowed) or {signature(c) for c in configs} != allowed:
        raise ValueError("source does not provide the registered candidate set")
    autotuner.configs = configs
    autotuner.early_config_prune = None
    autotuner.perf_model = None
    autotuner.configs_top_k = 1.


def _qkv(module, data):
    import torch
    x, packed = data
    m, k = x.shape
    n = packed.shape[2]
    weights = list(packed.unbind())
    outputs = [torch.empty((m, n), device=x.device, dtype=x.dtype) for _ in weights]
    configs = {(32, n_tile, depth, warps, stages) for n_tile, warps in ((64, 2), (128, 4))
               for depth in (32, 64) for stages in range(2, 7)}
    configs.update((64, 128, depth, 4, 4) for depth in (32, 64))

    def signature(c):
        kw = c.kwargs
        if kw["SPLIT_K"] == 1 and kw["GROUP_M"] == 8 and c.num_ctas == 1:
            return kw["BLOCK_M"], kw["BLOCK_N"], kw["BLOCK_K"], c.num_warps, c.num_stages

    _restrict(module._xformers_tiled_matmul_kernel, configs, signature)
    def launch():
        module._launch_triton_matmul([[x]], [weights], [outputs], [m], [n] * len(weights), [k])
    initial_launch(launch, side="source")
    return PreparedCall(launch, lambda: tuple(outputs))


def _grouped_gemm(runtime, data):
    import torch
    x, offsets, banks = data
    workers = torch.cuda.get_device_properties(x.device).multi_processor_count
    kernel = runtime.load_grouped_gemm().__globals__["grouped_matmul_kernel"]

    def signature(c):
        kw = c.kwargs
        if kw["NUM_SM"] == workers and (c.num_warps, c.num_stages, c.num_ctas) == (4, 3, 1):
            return kw["BLOCK_SIZE_M"], kw["BLOCK_SIZE_N"], kw["BLOCK_SIZE_K"]

    _restrict(kernel, {(128, 128, 64), (64, 128, 64)}, signature)
    lengths = offsets.diff().tolist()
    groups = x.split(lengths)
    count, k, n = banks.shape
    out = x.new_empty((len(x), n))
    def pointers(parts):
        return torch.tensor([part.data_ptr() for part in parts], device=x.device)
    ptrs = pointers(groups), pointers(banks), pointers(out.split(lengths))
    shapes = torch.tensor([[m, n, k] for m in lengths], device=x.device, dtype=torch.int32)
    strides = torch.tensor([[k, n, n]] * count, device=x.device, dtype=torch.int32)
    def launch():
        kernel[(workers,)](*ptrs, shapes, strides, count)
    initial_launch(launch, side="source")
    return PreparedCall(launch, lambda: out, owners=(x, banks, out))


def prepare(source, name, data, env):
    path = adapter(source, name)
    call = {"triton": triton, "cutile": cutile}[source](name, path, data)
    call.device = env.device
    call.metadata.update(library=source, reference_source=path, reference_function=name)
    return call
