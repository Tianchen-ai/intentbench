import pytest


def probe():
    pytest.importorskip("triton")
    return pytest.importorskip("intentbench.calibration.byte_panels")


def test_differential_cancels_fixed_cost_and_traffic_without_clipping():
    m = probe()
    times = {}
    for mode, ns in (("pointer", 50), ("descriptor", -3)):
        for step in (32, 64):
            for k in (1024, 4096):
                times[f"{mode}_{k}_{step}"] = [
                    fixed + 9*step + 3*k + ns*(k//step) for fixed in (5000, 3000)]
    costs = m.panel_slopes(times)
    assert costs["byte_panel_pointer"] == [50, 50]
    assert costs["byte_panel_descriptor"] == [-3, -3]
    for mode in ("pointer", "descriptor"):
        assert costs[f"byte_product_{mode}"] == [3 / (2*64*64)] * 2
        for step in (32, 64):
            expected = times[f"{mode}_4096_{step}"][1] - times[f"{mode}_1024_{step}"][1]
            assert expected == (4096 - 1024) * (
                costs[f"byte_panel_{mode}"][1] / step +
                costs[f"byte_product_{mode}"][1] * 2*64*64)
    times["descriptor_1024_32"].pop()
    with pytest.raises(ValueError):
        m.panel_slopes(times)
    times["descriptor_1024_32"].append(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        m.panel_slopes(times)


def test_every_chain_matches_an_independent_integer_product():
    m = probe()
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires CUDA descriptors")
    pytest.importorskip("triton.tools.tensor_descriptor")
    probes = dict(m.jobs("cuda:0", 3))
    assert len(probes) == 8
    for launch in probes.values():
        launch()
    torch.cuda.synchronize()
