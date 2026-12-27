"""Regression coverage for the external cuTile source profiles, with no CUDA runtime."""

import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from intentbench.references import cuda_corpus


def archived_rows(major, name):
    # Frozen exports of the original provider's contraction_configs. The
    # two unbatched programs had identical geometry before field renaming.
    path = Path(__file__).parent / "data/cutile_contraction_bindings.csv"
    rows = []
    with path.open(newline="") as stream:
        for raw in csv.DictReader(stream):
            r = {k: int(v) for k, v in raw.items()}
            if r["capability"] != major * 10:
                continue
            shape = "batched" if name == "batched_gemm" else "dense"
            field = "TILE_SIZE_" if name == "tilegym_dense_gemm" else "TILE_"
            candidate = {field + axis.upper(): r[shape + "_" + axis] for axis in "mnk"}
            if name == "tilegym_dense_gemm":
                candidate["LOAD_LATENCY"] = -1
            candidate.update(GROUP_SIZE_M=r["group_m"], ACCESS_FORM=r["access"],
                             num_ctas=r["num_ctas"], occupancy=r["occupancy"])
            rows.append(candidate)
    return rows


@pytest.mark.parametrize("major, count, timeout", [(9, 36, 60), (12, 40, 120)])
@pytest.mark.parametrize("name, entry, cache_name, options", [
    ("dense_gemm", "cutile_matmul", "_tune_cache", {}),
    ("batched_gemm", "bmm", "_bmm_tune_cache",
     dict(transpose_a=False, transpose_b=False, static_persistent=True)),
    ("tilegym_dense_gemm", "matmul", "_static_persistent_matmul_tune_cache",
     dict(trans_a=False, trans_b=False, static_persistent=True)),
])
def test_original_source_receives_every_candidate_in_order(
    monkeypatch, major, count, timeout, name, entry, cache_name, options
):
    a, b = (SimpleNamespace(device="cuda:1") for _ in range(2))
    expected = archived_rows(major, name)
    assert len(expected) == count
    assert len({tuple(sorted(row.items())) for row in expected}) == count
    cache = {}
    launches = []

    def device_capability(device):
        assert device == a.device
        return major, 0

    def launch(left, right, *, tuning_configs, compiler_timeout, **settings):
        assert (left is a and right is b) and settings == options
        assert compiler_timeout == timeout
        assert list(map(vars, tuning_configs)) == expected
        key = tuple(tuple(sorted(row.items())) for row in expected)
        cache.setdefault((name, key, compiler_timeout), (tuning_configs[-1], object()))
        value = object()
        launches.append((tuning_configs, value))
        return value

    def load(context, path, selected):
        assert selected == name and context is None
        assert path.endswith({"dense_gemm": "MatMul_runtime.py", "batched_gemm": "bmm.py",
                              "tilegym_dense_gemm": "matmul.py"}[name])
        return SimpleNamespace(**{entry: launch, cache_name: cache})

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(get_device_capability=device_capability)))
    loader = "official_source" if name == "dense_gemm" else "tilegym_source"
    monkeypatch.setattr(cuda_corpus, loader, load)
    call = cuda_corpus.prepare("cutile", name, (a, b), SimpleNamespace(device=a.device))
    assert not launches
    assert call.metadata["reference_function"] == name
    assert call.device == a.device
    with pytest.raises(ValueError, match="tuning result"):
        call.tuning_report()
    call.launch()
    assert call.result() is launches[0][1]
    report = call.tuning_report()
    assert report["compiler_timeout_s"] == timeout and report["candidates"] == expected
    assert report["winner_row_id"] == count - 1 and report["selected"] == expected[-1]
    assert report["launch_options"] == options
    call.launch()
    assert call.result() is launches[1][1] and call.result() is not launches[0][1]
    assert launches[0][0] is launches[1][0] and len(cache) == 1
    signature, = cache
    cache[("other",) + signature[1:]] = cache[signature]
    with pytest.raises(ValueError, match="ambiguous"):
        call.tuning_report()
