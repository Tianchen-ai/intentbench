"""An explicit profile must use the same compiler and example library."""
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest

from intentbench.checkout import example_source, python_source
from intentbench.intent_examples import resolve_intent_root
from intentbench.loading import intent_environment
from intentbench.model import EnvironmentUnavailable


def distribution(root, nested):
    tree = root / "compiler" if nested else root
    package = tree / "python/intentdsl"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (root / "examples").mkdir()
    (root / "examples/__init__.py").touch()
    return SimpleNamespace(__file__=str(package / "__init__.py"))


@pytest.mark.parametrize("nested", [True, False])
def test_checkout_and_installed_examples(tmp_path, monkeypatch, nested):
    module = distribution(tmp_path, nested)
    monkeypatch.setitem(sys.modules, "intentdsl", module)
    monkeypatch.delenv("INTENT_ROOT", raising=False)
    assert resolve_intent_root() == tmp_path
    for folder in ([tmp_path, tmp_path / "compiler"] if nested else [tmp_path]):
        env = SimpleNamespace(intent_root=folder)
        assert resolve_intent_root(env) == tmp_path == example_source(folder)
        assert python_source(folder) / "intentdsl/__init__.py" == Path(module.__file__)
        assert intent_environment(env) is module


def test_explicit_root_does_not_use_unrelated_examples(tmp_path, monkeypatch):
    a, b = tmp_path / "one", tmp_path / "two"
    monkeypatch.setitem(sys.modules, "intentdsl", distribution(a, False))
    distribution(b, True)
    monkeypatch.setenv("INTENT_ROOT", str(a))
    target = SimpleNamespace(intent_root=b)
    assert resolve_intent_root(target) == b
    with pytest.raises(EnvironmentUnavailable, match="selected"):
        intent_environment(target)
    with pytest.raises(FileNotFoundError, match="examples"):
        resolve_intent_root(SimpleNamespace(intent_root=tmp_path / "empty"))


def test_transfer_uses_selected_programs(tmp_path, monkeypatch):
    from intentbench.studies.transfer import definition

    distribution(tmp_path, True)
    modules = tmp_path / "examples" / "linalg"
    modules.mkdir()
    (modules / "__init__.py").touch()
    (modules / "projections.py").write_text("row_energy = 'project'\n")
    (modules / "elimination.py").write_text("lu_factor = 'factor'\n")
    monkeypatch.setenv("INTENT_ROOT", str(tmp_path))
    monkeypatch.setitem(sys.modules, "examples", SimpleNamespace())
    assert definition("row_energy") == "project"
    assert definition("lu_factor") == "factor"
