"""Calibrate repeated requests independently from footprint and cold launch."""
from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest


def calibration():
    pytest.importorskip("triton")
    return pytest.importorskip("intentbench.calibration.triton")


def test_device_and_buffer_bounds():
    mod = calibration()
    for cache in (0, 8 << 20, 1 << 30):
        with pytest.raises(ValueError, match="cache"):
            mod.reuse_cases(cache)
    short = SimpleNamespace(element_size=lambda: 4, numel=lambda: 1 << 21,
                            is_contiguous=lambda: True)
    with pytest.raises(ValueError, match="buffer"):
        mod.measure_reuse(short, 50 << 20, "cuda:0", None)


def test_reuse_changes_footprint_at_identical_request_count(monkeypatch, tmp_path):
    mod = calibration()
    launches = []
    active = False
    reserved = False

    class Probe:
        def __getitem__(self, grid):
            def invoke(x, blocks, width):
                launches.append((active, grid[0], blocks, width))
            return invoke

    @contextmanager
    def window(device):
        nonlocal active
        assert device == "cuda:3" and len(launches) == 3
        active = True
        try:
            yield
        finally:
            active = False

    @contextmanager
    def reservation(device, calls):
        nonlocal reserved
        assert active and device == "cuda:3" and calls == ()
        report = {"paused": [23]}
        reserved = True
        try:
            yield report
        finally:
            reserved = False
            report["resumed"] = [23]

    def elapsed(launch):
        assert active and reserved
        launch()
        return [2., 4.]

    buf = SimpleNamespace(element_size=lambda: 4, numel=lambda: 1 << 28,
                          is_contiguous=lambda: True)
    monkeypatch.setattr(mod, "device_window", window)
    monkeypatch.setattr(mod, "_measurement_window", reservation)
    monkeypatch.setattr(mod, "reused_read", Probe())
    vals = mod.measure_reuse(buf, 50 << 20, "cuda:3", elapsed, output=tmp_path)
    assert json.loads((tmp_path / "window.json").read_text()) == {"paused": [23], "resumed": [23]}
    assert not active and len(launches) == 6
    assert launches[3:] == [(True, 2048, 2048, 1024), (True, 262144, 2048, 1024),
                            (True, 262144, 262144, 1024)]
    assert vals["read_1_reused_bw"] == vals["read_1_stream_bw"] == [2**29, 2**28]
    assert vals["read_1_single_pass_bw"] == [2**22, 2**21]
