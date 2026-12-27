import pytest

from intentbench.loading import load_workload
from intentbench.studies.historical import trials
from intentbench.workloads.classification import TASKS, reference


def test_liger_ignored_rows_start_at_zero(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from intentbench.references.cuda_corpus import adapter
    from intentbench.source_support import runtime_module

    mod = runtime_module(None, adapter("triton", "cross_entropy"), "liger_ignored_rows")

    class WriteValidRows:
        def __getitem__(self, grid):
            def execute(**kw):
                # The native implementation never stores a loss for ignored rows.
                kw["loss_ptr"][kw["Y_ptr"] != kw["ignore_index"]] = 1.
            return execute

    monkeypatch.setattr(mod.source, "liger_cross_entropy_kernel", WriteValidRows())
    args = (torch.zeros(3, 4, dtype=torch.bfloat16), torch.tensor([-100, 1, -100]))
    for _ in range(2):
        loss, _, _ = mod.upstream(args)
        assert loss.tolist() == [0., 1., 0.]


def test_original_loss_signatures():
    comparisons = [t for t in trials() if t.workload.startswith("classification/")]
    assert len(comparisons) == 11
    for trial in comparisons:
        w = load_workload(trial.workload)
        assert w.default_baseline == trial.baseline
        assert trial.measurement["method"] == ("host" if trial.target == "mojo" else "cuda_event")
        assert w.cases[0].name == trial.case


@pytest.mark.parametrize("author", sorted({spec[0] for spec in TASKS.values()}))
def test_ignored_and_tied_classes(author):
    torch = pytest.importorskip("torch")
    full = author.endswith("f32")
    logits = torch.zeros((3, 131), dtype=torch.float32 if full else torch.bfloat16)
    logits[0, 3] = logits[0, -1] = 11.
    labels = torch.tensor([130, -100, 0], dtype=torch.int32 if full else torch.int64)
    actual = reference(author, None, (logits, labels))
    loss = torch.nn.functional.cross_entropy(logits.double(), labels.long(), reduction="none")
    if len(actual) == 2:
        torch.testing.assert_close(actual[0] - actual[1], loss.float())
    else:
        torch.testing.assert_close(actual[1], loss.float())
        assert actual[2].tolist() == [3, -1, 0]
        assert actual[0][1].count_nonzero() == 0
        assert actual[0][0, 130] < 0
    assert all(v[1].count_nonzero() == 0 for v in actual if v.is_floating_point())
