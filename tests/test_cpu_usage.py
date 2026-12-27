"""Optional worker accounting brackets the original measurements."""
import json
from types import SimpleNamespace

import pytest

from intentbench.harness import devices, timing
from intentbench.harness.devices import cpu
from intentbench.model import Measurement


@pytest.mark.parametrize("enabled", [True, False])
def test_worker_observations_preserve_round_order_and_raw_intervals(monkeypatch, enabled):
    events = []

    def observe():
        events.append("snapshot")
        return {"minor_faults": len(events)} if len(events) > 1 else None

    def run(call, settings):
        events.append(call.name)
        return [2.5, 3., 2.], "host"

    monkeypatch.setenv("INTENT_BENCH_CPU_USAGE", str(int(enabled)))
    monkeypatch.setenv("INTENT_BENCH_CUDA_CLOCKS", "1")
    monkeypatch.setattr(cpu, "process_usage", observe)
    monkeypatch.setattr(devices, "find_device_adapter", lambda device: None)
    monkeypatch.setattr(timing, "measure_call", run)
    calls = [SimpleNamespace(name=k, device="cpu", metadata={}) for k in "ab"]
    rounds = timing.interleave_calls(calls, Measurement(paired_rounds=2))
    assert events == ([e for k in "abba" for e in ("snapshot", k, "snapshot")]
                      if enabled else list("abba"))
    for i, arm in enumerate(rounds):
        assert not calls[i].metadata["contention"]["warn"]
        for row in arm:
            assert row["samples_ms"] == [2.5, 3., 2.] and row["median_ms"] == 2.5
            assert "cuda_clocks" not in row
            if enabled:
                start = 6 * row["round"] + 3 * row["position"] + 1
                assert row["cpu_usage"] == {
                    "before": {"minor_faults": start} if start > 1 else None,
                    "after": {"minor_faults": start + 2},
                }
            else:
                assert "cpu_usage" not in row


def test_usage_fields_and_unavailable_counter(monkeypatch):
    resource = pytest.importorskip("resource")
    usage = json.loads(json.dumps(cpu.process_usage()))
    assert set(usage) == {"user_s", "system_s", "minor_faults", "major_faults",
                          "voluntary_switches", "involuntary_switches"}
    assert all(v >= 0 for v in usage.values())

    def unavailable(_):
        raise OSError("unavailable")

    monkeypatch.setattr(resource, "getrusage", unavailable)
    assert cpu.process_usage() is None


def test_eviction_is_per_comparison_but_each_sample_is_still_cold(monkeypatch):
    buffers, visits = [], []
    monkeypatch.setattr(devices, "find_device_adapter", lambda device: None)

    def run(call, settings):
        buf = cpu.eviction_buffer()
        buffers.append(buf)
        assert buf.nbytes == 64 * 1024 * 1024
        def restore():
            buf[0] = buf[-1] = 19
        def measure():
            assert buf[0] == buf[-1] == 0
            visits.append(call.name)
            return 0.002
        return cpu.sample_native_call(measure, settings, restore), "cpu_native_monotonic"

    monkeypatch.setattr(timing, "measure_call", run)
    calls = [SimpleNamespace(name=k, device="cpu", metadata={}) for k in "ab"]
    rounds = timing.interleave_calls(calls, Measurement(
        cache="flush", samples=2, warmup=0, paired_rounds=2))
    assert visits == list("aabbbbaa")
    assert all(b is buffers[0] for b in buffers)
    assert all(r["samples_ms"] == [0.002, 0.002] for arm in rounds for r in arm)
    assert cpu.eviction_buffer() is not buffers[0]


def test_nested_eviction_storage_is_restored_after_failure():
    with cpu.eviction_window():
        outer = cpu.eviction_buffer()
        with pytest.raises(RuntimeError):
            with cpu.eviction_window():
                assert cpu.eviction_buffer() is not outer
                raise RuntimeError("stop")
        assert cpu.eviction_buffer() is outer
    assert cpu.eviction_buffer() is not outer


@pytest.mark.parametrize("pilot,repeat", [(0.002, 50), (1.6, 6), (12., 1)])
def test_archived_native_pilot_is_repeated_for_every_round(pilot, repeat):
    events = []
    timer = SimpleNamespace(run=lambda n: events.append(n) or pilot, supports_repeat=True)
    settings = Measurement(protocol="mojo_native", method="native", cache="warm",
                           samples=7, warmup=0)
    metadata = {}
    for _ in range(2):
        assert cpu.sample_timer(timer, settings, metadata=metadata) == [pilot] * 7
        assert metadata == {"timer_repeat": repeat, "pilot_ms": pilot, "cache_policy": "warm"}
    assert events == ([1] + [repeat] * 7) * 2
    with pytest.raises(ValueError, match="stateless"):
        cpu.sample_timer(timer, settings, restore=lambda: None)
    for invalid in (0., -1., float("nan"), float("inf")):
        timer.run = lambda n: invalid
        with pytest.raises(ValueError, match="pilot"):
            cpu.sample_timer(timer, settings)


def test_archived_cpu_wait_environment_is_worker_local(monkeypatch):
    import os
    from intentbench.worker import bootstrap_worker_process
    expected = dict(OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0", GOMP_SPINCOUNT="0")
    for k in (*expected, "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "INTENT_CPU_THREADS"):
        monkeypatch.setenv(k, "8")
    environment = dict(device="cpu", threads=8)
    bootstrap_worker_process({"environment": environment})
    assert all(os.environ[k] == "8" for k in expected)
    bootstrap_worker_process({"environment": dict(environment, options={"historical_cpu_wait": True})})
    assert all(os.environ[k] == v for k, v in expected.items())


@pytest.mark.parametrize("conflict", [True, False])
def test_bound_worker_teams_restore_even_when_an_arm_fails(monkeypatch, conflict):
    cpus = {8, 9}
    masks = {0: cpus, 20: cpus, 21: cpus, 31: {8} if conflict else cpus}
    saved = masks.copy()
    monkeypatch.setattr(cpu, "_mojo_workers", lambda cores: [(20, 8), (21, 9)])
    monkeypatch.setattr(cpu, "_gomp_workers", lambda cores: [(31, 9)])
    monkeypatch.setattr(cpu.threading, "get_native_id", lambda: 0)
    monkeypatch.setattr(cpu.Path, "is_dir", lambda self: True)
    monkeypatch.setattr(cpu.os, "sched_getaffinity", masks.__getitem__, raising=False)
    monkeypatch.setattr(cpu.os, "sched_setaffinity", masks.__setitem__, raising=False)
    calls = [SimpleNamespace(metadata={}) for _ in range(2)]
    with pytest.raises(RuntimeError, match="conflicts" if conflict else "test failure"):
        with cpu.worker_placement(calls):
            assert masks == {0: cpus, 20: {8}, 21: {9}, 31: {9}}
            assert all(call.metadata["cpu_worker_placement"]["cpus"] == [8, 9] for call in calls)
            raise RuntimeError("test failure")
    assert saved == masks


def test_only_requested_heap_options_are_reported(monkeypatch):
    for name in ("MMAP_THRESHOLD", "TRIM_THRESHOLD", "TOP_PAD", "ARENA_MAX"):
        monkeypatch.delenv("MALLOC_" + name + "_", raising=False)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    assert cpu.allocator_settings() == {}
    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.mmap_threshold=33554432:"
                       "other=unrelated:glibc.malloc.trim_threshold=134217728")
    monkeypatch.setenv("MALLOC_TOP_PAD_", "unrecognized")
    assert cpu.allocator_settings() == {
        "glibc.malloc.mmap_threshold": "33554432",
        "glibc.malloc.trim_threshold": "134217728",
        "MALLOC_TOP_PAD_": "nondecimal",
    }
