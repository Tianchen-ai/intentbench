"""Bound binaries only. Missing tools and ambiguous symbols cannot supply numbers."""
from types import SimpleNamespace

from intentbench.harness.devices import cubin


def test_exact_symbol_and_static_shared_memory():
    out = """Resource usage:
 Common:
  GLOBAL:1232
 Function kernel_one:
  REG:78 STACK:0 SHARED:32 LOCAL:0 CONSTANT[0]:888
 Function kernel_one_more:
  REG:51 STACK:24 SHARED:16 LOCAL:0
"""
    assert cubin.resource_usage(out, "kernel_one") == dict(
        registers_per_thread=78, static_shared_bytes=32, stack_bytes=0, local_bytes=0)
    assert cubin.resource_usage(out, "kernel_one_more")["stack_bytes"] == 24
    assert not cubin.resource_usage(out, "kernel")
    assert not cubin.resource_usage(out + out, "kernel_one")


def test_optional_visitor_keeps_step_order_and_marks_missing_tools(monkeypatch):
    monkeypatch.setattr(cubin.shutil, "which", lambda program: None)
    monkeypatch.setattr(cubin, "find_spec", lambda name: None)
    call = SimpleNamespace(native_images=lambda: iter([
        ("pre_stage", {}, "bounds", b"a"), (3, {"num_worker_warps": 8}, "main", b"b")]))
    steps = [{"op": "fill"}, {"op": "call", "winner_row_id": 3}]
    cubin.collect_images(SimpleNamespace(steps=[None, call]), {"steps": steps})
    assert steps[0] == {"op": "fill"}
    rows = steps[1]["native_resources"]
    assert [v["row_id"] for v in rows] == ["pre_stage", 3]
    assert all(v["observed"] == {} and v["unavailable"] == "cuobjdump unavailable" for v in rows)
    assert rows[1]["requested"] == {"num_worker_warps": 8}


def test_older_toolkit_does_not_hide_the_usable_inspector(monkeypatch):
    call = SimpleNamespace(native_images=lambda: iter([(0, {}, "main", b"binary")]))
    seen = []

    def inspect(exe, symbol, data):
        seen.append((exe, symbol, data))
        return ({}, "cuobjdump failed") if exe == "old" else ({"registers_per_thread": 123}, None)

    monkeypatch.setattr(cubin, "_tools", lambda: [("path", "old"), ("triton_toolkit", "new")])
    monkeypatch.setattr(cubin, "_inspect", inspect)
    report = {}
    cubin.collect_images(call, report)
    assert seen == [("old", "main", b"binary"), ("new", "main", b"binary")]
    row, = report["native_resources"]
    assert row["inspector"] == "triton_toolkit" and row["unavailable"] is None
    assert row["observed"] == {"registers_per_thread": 123}
