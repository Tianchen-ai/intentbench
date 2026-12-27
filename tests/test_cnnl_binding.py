"""The CNNL provider must report the device observed on every native buffer."""

from dataclasses import dataclass
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pytest

from intentbench.implementations import cnnl_rows
from intentbench.model import Environment
from intentbench.providers import cnnl


@dataclass(frozen=True)
class Device:
    type: str
    index: int | None

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


@pytest.fixture
def bindings(monkeypatch):
    device = Device("mlu", 0)
    stream = SimpleNamespace(device=device, synchronize=Mock())
    mlu = SimpleNamespace(current_device=Mock(return_value=0), current_stream=Mock(return_value=stream))
    torch = SimpleNamespace(mlu=mlu, Tensor=type("Tensor", (), {}))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_mlu", SimpleNamespace())
    operation = SimpleNamespace(
        api="cnnl",
        compile_seconds=0.,
        owners=[SimpleNamespace(device=device), 0.25, SimpleNamespace(device=device)],
        out=SimpleNamespace(device=device),
        launch=Mock(),
        close=Mock(),
        result_cpu=Mock(),
    )
    monkeypatch.setattr(cnnl_rows, "RowOperator", lambda *args: operation)
    monkeypatch.setattr(cnnl_rows, "MoeExpertProjectionOperator", lambda *args: operation)
    monkeypatch.setattr(cnnl, "attach_device_call", lambda call: call)
    return mlu, stream, operation


@pytest.mark.parametrize("requested", ["mlu", "mlu:0"])
@pytest.mark.parametrize("kind", ["weighted_rms_norm", "softmax", "moe_expert_projection"])
def test_cnnl_records_the_actual_device_for_both_spellings(bindings, requested, kind):
    mlu, _, operation = bindings
    env = Environment(device=requested)
    if kind == "moe_expert_projection":
        call = cnnl._prepare_moe_expert_projection_cnnl(None, (), env)
    else:
        call = cnnl._prepare_row_cnnl(kind, None, (), env)
    assert call.device == "mlu:0"
    mlu.current_stream.assert_called_once_with(requested)
    operation.launch.assert_not_called()
    operation.close.assert_not_called()
    call.close()
    operation.close.assert_called_once_with()


@pytest.mark.parametrize("requested", ["mlu", "mlu:1"])
def test_bound_ordinal_is_not_fixed_to_zero(bindings, requested):
    mlu, stream, operation = bindings
    mlu.current_device.return_value = 1
    stream.device = operation.out.device = Device("mlu", 1)
    operation.owners[0].device = operation.owners[2].device = stream.device
    call = cnnl._prepare_row_cnnl("weighted_rms_norm", None, (), Environment(device=requested))
    assert call.device == "mlu:1"
    call.close()


@pytest.mark.parametrize("mismatch", ["input", "output", "workspace", "stream", "current", "request", "missing", "cpu"])
def test_cnnl_rejects_mixed_bindings_before_launch(bindings, mismatch):
    mlu, stream, operation = bindings
    other = Device("mlu", 1)
    if mismatch == "input":
        operation.owners[0].device = other
    elif mismatch == "output":
        operation.out.device = other
    elif mismatch == "workspace":
        operation.owners[2].device = other
    elif mismatch == "stream":
        stream.device = other
    elif mismatch == "current":
        mlu.current_device.return_value = 1
    elif mismatch == "missing":
        operation.out.device = Device("mlu", None)
    elif mismatch == "cpu":
        operation.out.device = Device("cpu", 0)
    env = Environment(device="mlu:1" if mismatch == "request" else "mlu")
    with pytest.raises(ValueError, match="CNNL"):
        cnnl._prepare_row_cnnl("weighted_rms_norm", None, (), env)
    operation.launch.assert_not_called()
    operation.close.assert_called_once_with()
