"""Measure alternative compiler configurations in the same workload invocation."""
from dataclasses import replace
from functools import partial

from ..model import Implementation


def _prepare(original, configuration, case, inputs, env):
    compiler = dict(env.options.get("compiler", {}))
    if any(key in compiler for key in ("configuration", "artifact_file", "row_id", "native", "variant", "tuning")):
        raise ValueError("a fixed study cannot be overlaid with a different compiler configuration")
    compiler["configuration"] = {k: v for k, v in configuration.items() if k not in ("native", "tuning")}
    if "tuning" in configuration:
        if "native" in configuration:
            raise ValueError("use one selection policy per participant")
        compiler["tuning"] = configuration["tuning"]
    if "native" in configuration:
        compiler["native"] = configuration["native"]
    selected = replace(env, options={**env.options, "compiler": compiler})
    call = original.prepare(case, inputs, selected)
    if ("tuning" in compiler and call.metadata.get("tuning_policy") != compiler["tuning"] or
            call.metadata.get("compiler_configuration") != compiler["configuration"] or
            call.metadata.get("native_launch") != compiler.get("native")):
        raise ValueError(f"{original.name} did not bind the study configuration")
    return call


def configure(workload, configurations):
    """Only the compiler settings vary. Authors, arguments, timers and oracles are shared."""
    implementations = dict(workload.implementations)
    for name, configuration in configurations.items():
        base, _, label = name.partition("@")
        if (not base.startswith("intent:") or not label or base not in workload.implementations
                or name in implementations or not isinstance(configuration, dict)):
            raise ValueError(f"invalid configured participant {name}")
        implementations[name] = Implementation(name, partial(
            _prepare, workload.implementations[base], configuration))
    return replace(workload, implementations=implementations)
