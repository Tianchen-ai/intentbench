"""The BANG C probes use the same installed package as both local kernels."""

from types import SimpleNamespace

import pytest

from intentbench.calibration import bangc


def test_calibration_requires_matching_compiler(monkeypatch):
    monkeypatch.setattr(bangc, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="intentdsl"):
        bangc._calibration_files()


@pytest.mark.parametrize("missing", ["calibrate_mlu.mlu", "certified_div.mlu", "guarded_reciprocal.mlu"])
def test_calibration_does_not_drop_missing_probes(monkeypatch, tmp_path, missing):
    root = tmp_path / "intentdsl"
    runtime = root / "runtime" / "bangc"
    src = runtime / "calibration" / "calibrate_mlu.mlu"
    local = runtime / "kernels"
    paths = (src, local / "certified_div.mlu", local / "guarded_reciprocal.mlu")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    spec = SimpleNamespace(origin=str(root / "__init__.py"))
    monkeypatch.setattr(bangc, "find_spec", lambda name: spec if name == "intentdsl" else None)
    monkeypatch.setenv("INTENTDSL_LIBRARY", str(tmp_path / "unrelated" / "libintentdsl.so"))
    assert bangc._calibration_files() == (src, local)
    next(path for path in paths if path.name == missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        bangc._calibration_files()
