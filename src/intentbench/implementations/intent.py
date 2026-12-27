"""Convert a public prepared call to the Bench operator protocol across all product exits."""

from __future__ import annotations

from functools import partial

from intentbench.harness import transfer_to_device, transfer_to_host

from ..exits import resolve_backend_device, intent_exit_names
from ..model import Implementation
from .program import bind_definition


def prepare(definition, args, env, backend="triton"):
    device = resolve_backend_device(env, backend, is_intent_exit=True)
    target = env.options.get("compiler", {})
    if device == "cpu":
        bound_args = tuple(transfer_to_host(args, "cpu", to_numpy=True))
        entry = "prepared_native_sequence"
    else:
        from ..workloads._domain_common import transfer_tensors
        bound_args = transfer_tensors(args, device)
        entry = "prepared_launch"
    return bind_definition(
        definition,
        backend,
        bound_args,
        env,
        device,
        author_program=getattr(definition, "name", None) or getattr(definition, "__name__", None),
        extra_metadata={"candidate": target.get("candidate"), "operator_entry": entry},
    )


def registrations(resolve_definition, *, workload_tag: str | None = None):
    """Register intent:<exit> implementations dynamically for every declared product exit."""

    def _prepare_exit(backend, case, inputs, env):
        import inspect

        defn = (
            resolve_definition(inputs, env)
            if len(inspect.signature(resolve_definition).parameters) >= 2
            else resolve_definition(inputs)
        )
        if workload_tag is not None:
            from ..intent_examples import load_intent_examples
            from .program import resolve_variant_symbol

            examples = load_intent_examples(env)
            device = resolve_backend_device(env, backend, is_intent_exit=True)
            default_sym = getattr(defn, "name", None) or getattr(defn, "__name__", "")
            sym = resolve_variant_symbol(
                workload_tag, default_sym, case=case, env=env, device=device
            )
            if sym and sym != default_sym:
                defn = getattr(examples, sym)
        return prepare(defn, inputs, env, backend=backend)

    return {
        "intent:" + backend: Implementation(
            "intent:" + backend, partial(_prepare_exit, backend)
        )
        for backend in intent_exit_names()
    }
