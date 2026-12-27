"""End-to-end programs used to evaluate resource-dependent schedule choice."""
from functools import partial
import numpy as np

from ..exits import resolve_backend_device
from ..harness.numerics import ToleranceOverride
from ..implementations.program import bind_definition
from ..intent_examples import load_intent_examples
from ..model import Case, Implementation, Workload
from ._domain_common import transfer_tensors


# The fourth shape is public development data after its first evaluation.
# Reserve the fifth for the locked, two-phase transfer experiment.
TIERS = ("small", "medium", "large", "development", "held_out")
TARGETS = ("triton", "cutile", "mojo", "bangc")
SIZES = {
    "softmax": ((64, 256), (512, 4096), (4096, 8192), (513, 4099), (769, 6149)),
    "row_entropy": ((64, 256), (512, 4096), (384, 8192), (131, 3581), (257, 5119)),
    "gemm_nt": ((128, 128, 128), (512, 512, 512), (2048, 2048, 2048),
                (1025, 1537, 769), (897, 1665, 1023)),
    "online_attention": ((1, 8, 8, 1024, 1024, 64), (2, 8, 8, 2048, 2048, 128),
                         (4, 32, 32, 4096, 4096, 128), (3, 24, 24, 2303, 2303, 128),
                         (2, 16, 16, 2813, 2813, 128)),
    "grouped_attention": tuple((2, 32, 8, 16, k, 128) for k in (2048, 4096, 8192, 3581, 5631)),
}


def cases(name):
    fields = {2: ("rows", "columns"), 3: ("m", "n", "k"),
              6: ("batch", "query_heads", "kv_heads", "queries", "keys", "depth")}
    return [Case("x".join(map(str, shape)), dict(zip(fields[len(shape)], shape, strict=True)))
            for shape in SIZES[name]]


def register(suite):
    from .semantics import declare
    for name in SIZES:
        path = "schedules/" + name
        declare(path, "float32" if name in ("softmax", "row_entropy") else "float16", dtypes=())
        suite.register(name=path, family="schedules", argument=name,
                       factory="intentbench.workloads.schedules:build",
                       implementations=tuple("intent:" + t for t in TARGETS),
                       oracle="intentbench.workloads.schedules:oracle")


def inputs(case, seed):
    random = np.random.default_rng(seed)
    p = case.parameters
    if "columns" in p:
        return (random.standard_normal((p["rows"], p["columns"]), dtype="f"),)
    if "m" in p:
        return tuple(random.standard_normal((rows, p["k"]), dtype="f").astype("e")
                     for rows in (p["m"], p["n"]))
    def tensor(heads, length):
        return random.standard_normal((p["batch"], heads, length, p["depth"]), dtype="f").astype("e")
    return (tensor(p["query_heads"], p["queries"]), tensor(p["kv_heads"], p["keys"]),
            tensor(p["kv_heads"], p["keys"]), p["depth"] ** -.5)


def oracle(name, case, data):
    """Direct high-precision definitions with bounded-memory query panels."""
    x = data[0].astype(np.float64)
    if name == "gemm_nt":
        return (x @ data[1].astype(np.float64).T).astype("e")
    if len(data) == 1:
        centered = x - x.max(-1, keepdims=True)
        logp = centered - np.log(np.exp(centered).sum(-1, keepdims=True))
        if name == "softmax":
            return np.exp(logp).astype("f")
        return -(np.exp(logp) * logp).sum(-1).astype("f")
    _, k, v, scale = data
    result = np.empty_like(data[0])
    group = x.shape[1] // k.shape[1]
    for b in range(len(x)):
        for h in range(k.shape[1]):
            heads = slice(h * group, (h + 1) * group)
            kt = k[b, h].astype(np.float64).T
            values = v[b, h].astype(np.float64)
            for i in range(0, x.shape[-2], 128):
                scores = (x[b, heads, i:i+128] @ kt) * scale
                if name == "online_attention":
                    keep = np.arange(kt.shape[1])[None, :] <= i + np.arange(scores.shape[1])[:, None]
                    scores = np.where(keep, scores, -np.inf)
                weights = np.exp(scores - scores.max(-1, keepdims=True))
                result[b, heads, i:i+128] = (weights / weights.sum(-1, keepdims=True)) @ values
    return result


def prepare(name, backend, case, data, env):
    device = resolve_backend_device(env, backend, is_intent_exit=True)
    definition = getattr(load_intent_examples(env), name)
    args = data if device == "cpu" else transfer_tensors(data, device)
    return bind_definition(definition, backend, args, env, device, author_program=name)


def build(name):
    arms = {"intent:" + t: Implementation("intent:" + t, partial(prepare, name, t)) for t in TARGETS}
    atol, rtol = {"gemm_nt": (.05, .02), "online_attention": (.02, .02),
                  "grouped_attention": (.05, .02)}.get(name, (2e-5, 1e-5))
    return Workload("schedules/" + name, cases(name), inputs, arms, family="schedules",
                    oracle=partial(oracle, name),
                    tolerance=ToleranceOverride(atol=atol, rtol=rtol, allow_same_fallback=False,
                                                reason="Fixed full-output schedule comparison"))
