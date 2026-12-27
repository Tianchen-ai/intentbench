"""Sibling activity is observable without changing the affinity warning."""

import io

import pytest

from intentbench.harness.devices import cpu


def test_affinity_excludes_both_occupied_logical_cpus(tmp_path):
    for index in (1, 5, 9):
        p = tmp_path / f"cpu{index}" / "topology"
        p.mkdir(parents=True)
        (p / "thread_siblings_list").write_text("1,5,8-9\n")
    assert cpu._smt_siblings({1, 5, 9}, tmp_path) == {8}
    assert cpu._smt_siblings({1, 5, 8}, tmp_path) is None
    (p / "thread_siblings_list").write_text("0-3\n")
    assert cpu._smt_siblings({9}, tmp_path) is None


def test_one_stat_read_accounts_for_siblings_but_not_guests(monkeypatch):
    sample = ("cpu 0 0 0 0 0\n"
              "cpu1 1 2 3 4 5 6 7 8 9 10\n"
              "cpu5 4 5 6 0 0 0 1 2 3 4\n")
    monkeypatch.setattr(cpu.os.path, "isfile", lambda name: True)
    monkeypatch.setattr(cpu, "open", lambda *a: io.BytesIO(sample.encode()), raising=False)
    monkeypatch.setattr(cpu, "_pid_tree_ticks", lambda pid: 7)
    assert cpu._read_linux_cpu_ticks({1}, {5}) == (27, 9, 7, 18)
    assert cpu._read_linux_cpu_ticks({1}, {5, 8}) == (27, 9, 7, None)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("last", [60, 9, None])
def test_sibling_data_cannot_change_warning(enabled, last, monkeypatch):
    monkeypatch.setenv("INTENT_BENCH_CPU_SMT", "1" if enabled else "0")
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda pid: {1}, raising=False)
    monkeypatch.setattr(cpu.os, "sysconf", lambda key: 100, raising=False)
    monkeypatch.setattr(cpu, "_smt_siblings", lambda cpus: {5} if enabled else pytest.fail())
    times = iter((0., 1.))
    monkeypatch.setattr(cpu.time, "perf_counter", lambda: next(times))
    samples = iter(((40, 60, 30, 10), (120, 80, 110, last)))
    monkeypatch.setattr(cpu, "_read_linux_cpu_ticks", lambda cpus, siblings: next(samples))
    probe = cpu.ADAPTER.begin_occupancy_probe("cpu")
    result = cpu.ADAPTER.end_occupancy_probe("cpu", probe)
    assert not result["warn"] and result["external_ticks"] == 0
    if not enabled:
        assert "smt" not in result
    elif last == 60:
        assert result["smt"] == {"cpus": [5], "busy_ticks": 50, "busy_core_equiv": .5}
    else:
        assert result["smt"]["busy_core_equiv"] is None
