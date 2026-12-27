"""MLU DSA staging ablation competitors (direct vs double-buffer)."""

from copy import deepcopy
from functools import partial
import numpy as np
from ..model import EnvironmentUnavailable, Implementation, UnsupportedSignature

NAMES = (
    "intent:bangc-direct",
    "intent:bangc-double",
)


def register(name):
    return {k: Implementation(k, partial(prepare, name, k)) for k in NAMES}


def prepare(name, impl, case, inputs, env):
    if not env.device.startswith("mlu"):
        raise EnvironmentUnavailable(f"{impl} requires a local MLU")
    import torch
    import torch_mlu  # noqa: F401

    args = tuple(
        torch.from_numpy(v).to(env.device) if isinstance(v, np.ndarray) else v
        for v in inputs
    )
    from ..intent_examples import load_intent_examples
    from .program import bind_definition

    examples = load_intent_examples(env)
    fn = (
        examples.softmax
        if name == "softmax"
        else examples.rms_norm
    )
    spec = env.options.get("compiler", {})
    # Both arms use the same ownership and row batch. The compiler checks
    # target capacity and legality, including whether overlap is possible.
    settings = env.options.get("supply", {})
    owners = int(settings.get("owners", 16))
    batch = int(settings.get("batch", 2))
    if owners < 1 or batch < 1:
        raise ValueError("supply owners and batch must be positive")
    mode = "direct" if impl.endswith("-direct") else "double-buffer"
    row = f"{mode}-{owners}" + (f"-b{batch}" if batch != 1 else "")
    expected = {
        "levels/execution/block::ordered-owners": f"owners-{owners}",
        "levels/storage/dsa::ordered-supply": row,
    }
    cfg = deepcopy(spec.get("configuration") or {})
    controls = cfg.setdefault("exits", {}).setdefault("bangc", {}).setdefault("decisions", {})
    for key, selection in expected.items():
        controls.setdefault(key, {})["candidate"] = selection
    prepared = bind_definition(fn, "bangc", args, env, env.device, configuration=cfg,
                               author_program=fn.name, extra_metadata={"supply": row})
    decisions = prepared.provenance()["artifact"].get("decisions", ())
    for key, selection in expected.items():
        actual = [d["structure"] for d in decisions if d["family"] == key]
        if actual != [selection]:
            raise UnsupportedSignature(f"{key}: requested {selection}, observed {actual}")
    orig_res = prepared.result
    prepared.result = lambda: orig_res().detach().cpu().numpy()
    return prepared
