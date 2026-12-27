import numpy as np
from intentbench import Case, Workload, callable_implementation

def inputs(case, seed):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(4, case.parameters["width"])).astype("float32"),)

def center(x):
    return x - x.mean(axis=1, keepdims=True)

def other(x):
    return x - x.sum(axis=1, keepdims=True) / np.float32(x.shape[1])

def reference(case, values):
    x = values[0].astype("float64")
    return (x - x.mean(axis=1, keepdims=True)).astype("float32")

bench = Workload(
    "center", [Case("small", {"width": 32}), Case("tail", {"width": 119})],
    inputs=inputs, oracle=reference, family="reduction",
    implementations={"mean": callable_implementation("mean", center),
                     "sum": callable_implementation("sum", other)},
)
