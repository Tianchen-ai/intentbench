"""CPU-only checks of explicit searches in non-contraction cuTile references."""

from itertools import product
import sys
from types import SimpleNamespace

import pytest

from intentbench.references import cuda_corpus


@pytest.fixture(params=((9, 60), (12, 120)))
def device(monkeypatch, request):
    major, timeout = request.param
    env = SimpleNamespace(device="cuda:1")

    def capability(device):
        assert device == env.device
        return major, 0

    cuda = SimpleNamespace(get_device_capability=capability, synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return env, timeout


def test_dropout_search_uses_the_original_counter_seed(monkeypatch, device):
    env, timeout = device
    x, output = SimpleNamespace(device=env.device), object()
    calls = []

    def dropout(data, seed, *, p, training, inplace, tuning_configs, compiler_timeout):
        assert data is x and seed == 12345 and p == 0.1
        assert training and not inplace and compiler_timeout == timeout
        assert [vars(c) for c in tuning_configs] == [
            dict(TILE_SIZE=2**i, ACCESS_FORM=form)
            for i, form in product(range(5, 15), (1, 2, 3))
        ]
        calls.append(tuning_configs)
        return output

    module = SimpleNamespace(dropout=dropout, _mix_seed=lambda seed: -seed)
    monkeypatch.setattr(cuda_corpus, "tilegym_source", lambda *args, **kwargs: module)
    call = cuda_corpus.prepare("cutile", "dropout", (x, -12345, 0.1, 1 / 0.9), env)
    assert not calls
    call.launch()
    assert call.result() is output
    call.launch()
    assert len(calls) == 2 and calls[1] is calls[0]
    assert call.metadata["compiler_timeout_s"] == timeout and call.metadata["candidate_count"] == 30


def test_splitk_reuses_its_output_and_ordered_configs(monkeypatch, device):
    env, timeout = device
    out, lse = object(), object()
    calls = []

    def allocate(shape):
        assert shape == (8, 32, 128)
        return out

    part = SimpleNamespace(device=env.device, shape=(8, 32, 16, 128), new_empty=allocate)

    def reduce(data, logits, output, sequence, *, tuning_configs, compiler_timeout):
        assert data is part and logits is lse and output is out and sequence == 8192
        assert compiler_timeout == timeout
        assert [vars(c) for c in tuning_configs] == [
            dict(NUM_KV_SPLITS_POW2=16, TILE_D=tile, ACCESS_FORM=form, occupancy=occ, num_ctas=ctas)
            for tile, form, occ, ctas in product((32, 64, 128, 256), (1, 2, 3), (1, 2), (1, 2))
        ]
        calls.append(tuning_configs)

    module = SimpleNamespace(splitk_reduce=reduce)
    monkeypatch.setattr(cuda_corpus, "tilegym_source", lambda *args, **kwargs: module)
    call = cuda_corpus.prepare("cutile", "splitk_attention_reduce", (part, lse), env)
    assert len(calls) == 1 and call.result() is out
    call.launch()
    assert len(calls) == 2 and calls[1] is calls[0] and call.result() is out
    assert call.metadata["compiler_timeout_s"] == timeout and call.metadata["candidate_count"] == 48


def test_recurrent_budget_preserves_source_selected_schedule(monkeypatch, device):
    env, timeout = device
    inputs = (SimpleNamespace(device=env.device), *[object() for _ in range(4)])
    result = object(), object()
    calls = []

    def recurrent(*args, **options):
        assert args == inputs
        calls.append(options)
        return result

    fake = SimpleNamespace(recurrent_gated_delta_rule=recurrent)
    monkeypatch.setattr(cuda_corpus, "tilegym_source", lambda *a, **kw: fake)
    call = cuda_corpus.prepare("cutile", "recurrent_gated_delta", inputs, env)
    call.launch()
    assert call.result() is result
    assert calls == [dict(initial_state=None, output_final_state=True, compiler_timeout=timeout)]
    assert call.metadata["compiler_timeout_s"] == timeout
