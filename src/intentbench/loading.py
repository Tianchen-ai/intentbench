import importlib
import importlib.util
from pathlib import Path
import sys
import uuid

from .checkout import python_source
from .model import EnvironmentUnavailable


def load(reference):
    module, separator, symbol = reference.rpartition(":")
    if not separator:
        module, symbol = reference, "bench"
    path = Path(module)
    if path.is_file():
        name = "_intentbench_user_" + uuid.uuid4().hex
        spec = importlib.util.spec_from_file_location(name, path.resolve())
        obj = importlib.util.module_from_spec(spec)
        sys.modules[name] = obj
        spec.loader.exec_module(obj)
    else:
        obj = importlib.import_module(module)
    return getattr(obj, symbol)


def intent_environment(environment):
    if environment.intent_root is not None:
        source = python_source(environment.intent_root)
        if source is None:
            raise EnvironmentUnavailable(f"IntentDSL checkout not found: {environment.intent_root}")
    try:
        module = importlib.import_module("intentdsl")
        if environment.intent_root is not None:
            expected = source / "intentdsl"
            if Path(module.__file__).resolve().parent != expected:
                raise EnvironmentUnavailable("Use pip install -e for the selected IntentDSL checkout. "
                                             "--intent-root does not modify sys.path.")
        return module
    except ImportError as error:
        raise EnvironmentUnavailable("Install intentdsl in the selected environment or select a checkout.") from error


def load_workload(name):
    from .registry import workloads
    registration = workloads().get(name)
    if registration is not None:
        from .workloads.semantics import SEMANTICS
        from dataclasses import replace
        return replace(registration.build(), variant_semantics=SEMANTICS[name])
    value = load(name)
    return value() if callable(value) else value
