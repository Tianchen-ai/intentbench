"""Launch candidates for the archived cuTile reference GEMMs.

These are the ordered, distinct bindings exported by the comparison
provider for each device family. Do not use the current candidate kernel's
tuning space to choose the reference's budget or launch geometry.
"""

from types import SimpleNamespace

from ..source_support import cutile_compiler_timeout, functional_launch


# M, N, K after the provider's alignment and layout constraints.
_TILES = (
    (128, 128, 32),
    (64, 128, 32),
    (128, 256, 64),
    (64, 64, 64),
    (64, 64, 256),
    (64, 32, 64),
    (64, 128, 64),
    (64, 128, 128),
    (32, 128, 128),
)


def candidates(name, capability):
    """Project the archived SM90 or default profile onto the source kernel's arguments."""
    tiles = _TILES
    if capability[0] == 9:
        choices = ((1, 2), (1, 1), (2, 2), (3, 2))
    else:
        # The batched author keeps its batch axis fixed at one. The two
        # unbatched programs use the legal 32x256 projection of the wide tile.
        tiles += ((16, 512, 64) if name == "batched_gemm" else (32, 256, 64),)
        choices = ((1, 1), (1, 2), (2, 1), (3, 1))
    rows = []
    for m, n, k in tiles:
        for access, occupancy in choices:
            config = dict(GROUP_SIZE_M=8, ACCESS_FORM=access, num_ctas=1, occupancy=occupancy)
            if name == "tilegym_dense_gemm":
                config.update(TILE_SIZE_M=m, TILE_SIZE_N=n, TILE_SIZE_K=k, LOAD_LATENCY=-1)
            else:
                config.update(TILE_M=m, TILE_N=n, TILE_K=k)
            rows.append(SimpleNamespace(**config))
    return tuple(rows)


def prepare(name, module, data):
    import torch

    a, b = data
    capability = torch.cuda.get_device_capability(a.device)
    configs = candidates(name, capability)
    timeout = cutile_compiler_timeout(capability)
    if name == "dense_gemm":
        launch = module.cutile_matmul
        options = {}
        cache = module._tune_cache
    elif name == "tilegym_dense_gemm":
        launch = module.matmul
        options = dict(trans_a=False, trans_b=False, static_persistent=True)
        cache = module._static_persistent_matmul_tune_cache
    elif name == "batched_gemm":
        launch = module.bmm
        options = dict(transpose_a=False, transpose_b=False, static_persistent=True)
        cache = module._bmm_tune_cache
    else:
        raise ValueError(f"Unknown cuTile reference contraction {name}")

    # The unmodified source searches on its first invocation, then reuses
    # the winning kernel. Keep allocation and launch inside every call.
    call = functional_launch(lambda: launch(
        a, b, **options, tuning_configs=configs, compiler_timeout=timeout,
    ))

    def selection():
        # Each loaded source module owns one cache. Read the source's choice
        # after validation, outside the graph and all measured rounds.
        key = tuple(tuple(sorted(vars(row).items())) for row in configs)
        matches = [winner for signature, (winner, _) in cache.items()
                   if signature[-2:] == (key, timeout)]
        if len(matches) != 1 or matches[0] not in configs:
            raise ValueError("missing or ambiguous cuTile reference tuning result")
        return dict(
            profile="sm90" if capability[0] == 9 else "default",
            compiler_timeout_s=timeout,
            candidates=[vars(row).copy() for row in configs],
            winner_row_id=configs.index(matches[0]),
            selected=vars(matches[0]).copy(),
            launch_options=options,
        )

    call.tuning_report = selection
    return call
