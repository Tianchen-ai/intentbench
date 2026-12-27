"""Only actual CUDA timing may request a device window."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest
from intentbench.harness import timing
from intentbench import Measurement


def test_paired_cuda_timing_has_one_window(monkeypatch):
    events = []

    @contextmanager
    def request(uuid):
        assert uuid == "GPU-0"
        events.append("acquire")
        record = {"paused": [23]}
        try:
            yield record
        finally:
            record["resumed"] = [23]
            events.append("release")

    def measure(call, settings):
        events.append(call.name)
        return [2.0], "cuda_event"

    from intentbench.harness import devices

    # The fake CUDA UUID is isolated from telemetry on the execution host.
    monkeypatch.delenv("INTENT_BENCH_CUDA_CLOCKS", raising=False)
    monkeypatch.setenv("GPU_WINDOW_SOCKET", "test")
    monkeypatch.setitem(sys.modules, "gpu_window_client", SimpleNamespace(timing_window=request))
    cuda = SimpleNamespace(get_device_properties=lambda d: SimpleNamespace(uuid="GPU-0"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(devices, "find_device_adapter", lambda device: None)
    monkeypatch.setattr(timing, "measure_call", measure)
    calls = [SimpleNamespace(name=n, device="cuda:0", metadata={}) for n in ["a", "b"]]
    timing.interleave_calls(calls, Measurement(paired_rounds=2))
    assert events == ["acquire", "a", "b", "b", "a", "release"]
    for call in calls:
        assert call.metadata["gpu_window"] == {"paused": [23], "resumed": [23]}

    events.clear()

    def fail(*args):
        raise ValueError("measurement aborted")

    monkeypatch.setattr(timing, "measure_call", fail)
    with pytest.raises(ValueError, match="measurement aborted"):
        timing.interleave_calls(calls, Measurement(paired_rounds=2))
    assert events == ["acquire", "release"]


def test_window_is_opt_in_and_cuda_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "gpu_window_client", None)
    monkeypatch.setenv("GPU_WINDOW_SOCKET", "test")
    for device in ("cpu", "mlu:0"):
        with timing._measurement_window(device, ()):
            pass
    monkeypatch.delenv("GPU_WINDOW_SOCKET")
    with timing._measurement_window("cuda:0", ()):
        pass


def test_clock_observation_brackets_each_participant_and_closes_on_error(monkeypatch):
    from intentbench.harness import devices
    from intentbench.harness.devices import nvml

    events = []

    @contextmanager
    def reader(device):
        assert device == "cuda:3"
        def read():
            events.append("read")
            return {"sm_mhz": 1500, "elapsed_ns": len(events)}
        try:
            yield read
        finally:
            events.append("close")

    def measure(call, settings):
        events.append(call.name)
        return [1., 2., 3.], "cuda_event"

    monkeypatch.delenv("GPU_WINDOW_SOCKET", raising=False)
    monkeypatch.setenv("INTENT_BENCH_CUDA_CLOCKS", "1")
    monkeypatch.setattr(nvml, "clock_reader", reader)
    monkeypatch.setattr(devices, "find_device_adapter", lambda device: None)
    monkeypatch.setattr(timing, "measure_call", measure)
    calls = [SimpleNamespace(name=n, device="cuda:3", metadata={}) for n in ("a", "b")]
    rounds = timing.interleave_calls(calls, Measurement(paired_rounds=2))
    assert events == [e for n in "abba" for e in ("read", n, "read")] + ["close"]
    for arm in rounds:
        for row in arm:
            pair = row["cuda_clocks"]
            assert pair["before"]["elapsed_ns"] + 2 == pair["after"]["elapsed_ns"]
            assert row["samples_ms"] == [1., 2., 3.] and row["median_ms"] == 2.
    events.clear()
    monkeypatch.setattr(timing, "measure_call", lambda *_: (_ for _ in ()).throw(ValueError("stop")))
    with pytest.raises(ValueError, match="stop"):
        timing.interleave_calls(calls, Measurement(paired_rounds=2))
    assert events == ["read", "close"]
