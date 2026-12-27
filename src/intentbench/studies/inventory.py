"""Account for every registered coordinate, including trials absent from an export."""
from dataclasses import asdict
import json

from .matrix import DEVICES, balanced_gpu_rounds


class Inventory:
    def __init__(self):
        from . import historical, product, revision
        from ..workloads.submitted import OPERATORS, task_name

        self.authors = {task_name(source, name): spec.author or spec.symbol
                        for source, ops in OPERATORS.items() for name, spec in ops.items()}
        self.plan = {}
        self.observed = {}
        self.measurements = {}
        for suite, module in (("historical", historical), ("product", product), ("revision", revision)):
            for trial in module.trials():
                key = (suite, trial.path)
                if key in self.plan:
                    raise ValueError(f"duplicate registered coordinate {key}")
                # JSON serializes immutable tuples as arrays.
                self.plan[key] = json.loads(json.dumps(asdict(trial)))
                self.observed[key] = []

    def record(self, suite, trial, rows, source, machine, state, comparisons=()):
        key = (suite, trial.path)
        expected = self.plan.get(key)
        if expected is None:
            raise ValueError(f"unregistered study coordinate {trial.path}")
        if suite == "historical" and expected["family"] == "gpu":
            # Only the number of complete order pairs can be extended.
            # The replay check independently counts every recorded round.
            protocol = balanced_gpu_rounds(expected["measurement"], trial.measurement.get("paired_rounds"))
            expected = dict(expected, measurement=protocol)
        for row in rows:
            raw = row["metadata"]["study"]["trial"]
            if (raw != expected or list(raw["configurations"]) != list(expected["configurations"])):
                raise ValueError(f"trial differs from current study definition {trial.path}")
        arms = dict(zip(("off", "on"), trial.records, strict=True)) if trial.family == "passes" else {}
        active = [r for r in rows if r["status"] in ("passed", "numerical_failed")]
        for row in active:
            params = row.get("parameters") or {}
            if (params != (active[0].get("parameters") or {}) or
                    any(k not in params or params[k] != v for k, v in trial.parameters.items()) or
                    (not trial.parameters and row["case"] != trial.case)):
                raise ValueError(f"input differs from registered case {trial.path}")
            meta = row["metadata"]
            impl = row["implementation"]
            if trial.workload == "program/softmax" and impl.startswith("intent:"):
                symbol = "softmax_row_scale" if impl.endswith("@row-scale") else "softmax"
                if meta.get("author_program") != symbol:
                    raise ValueError(f"normalization author differs from registered arm {trial.path}")
            if row["device"].partition(":")[0] != DEVICES[trial.target]:
                raise ValueError(f"device differs from trial target {trial.path}")
            if trial.device_model in ("H100", "RTX 5090D", "MLU370"):
                reported = (meta.get("device_name") or "").replace(" ", "")
                if trial.device_model.replace(" ", "") not in reported:
                    raise ValueError(f"device model differs from trial target {trial.path}")
            if arms:
                arm = impl.partition("@")[2]
                if arm not in arms or meta["study"].get("historical_key") != arms[arm]:
                    raise ValueError(f"incorrect historical intervention key {trial.path}")
            if suite == "historical" and impl.startswith("intent:") and trial.workload in self.authors:
                if meta.get("author_program") != self.authors[trial.workload]:
                    raise ValueError(f"author program differs from historical binding {trial.path}")
            if row.get("median_ms") is not None:
                self._check_clock(trial, row)
        self.observed[key].append((source, machine, state))
        if suite in ("historical", "product"):
            # Preserve all observations. Never pick a winning model for a coordinate.
            diagnostic = any(r["metadata"].get("cpu_worker_placement") or
                             r["metadata"].get("cpu_allocator_requests") for r in rows)
            if diagnostic:
                state = "cpu_diagnostic"
            pair = comparisons[0] if len(comparisons) == 1 and not diagnostic else {}
            single = rows[0]["median_ms"] if state == "single" and len(rows) == 1 else None
            self.measurements.setdefault(key, []).append(dict(
                source=source, device=machine, state=state, candidate_ms=pair.get("candidate_ms", single),
                reference_ms=pair.get("reference_ms"), speedup=pair.get("speedup")))

    @staticmethod
    def _check_clock(trial, row):
        method = trial.measurement.get("method")
        if method == "native":
            method = "cnrt_notifier" if trial.target == "bangc" else "cpu_native_monotonic"
        cache = trial.measurement.get("cache")
        if cache == "flush":
            cache = "flush_cpu_64m" if DEVICES[trial.target] == "cpu" else "flush_l2"
        scope = trial.measurement.get("scope")
        if ((method and row.get("method") != method) or
                (cache and row["metadata"].get("cache_policy") != cache) or
                (scope and row.get("scope") != scope)):
            raise ValueError(f"timer, cache or scope differs from study protocol {trial.path}")

    def rows(self):
        for key, t in self.plan.items():
            suite, path = key
            observations = self.observed[key]
            # A target may be run on several models. Preserve the input order
            # of all observations, even when a faster measurement exists.
            yield dict(suite=suite, coordinate=str(path), family=t["family"], name=t["name"],
                       target=t["target"], model=t["device_model"], tier=t["tier"], case=t["case"],
                       check_only=t["check_only"], held_out=t["tier"] == "held_out",
                       reference=t["baseline"], protocol=t["measurement"].get("protocol"),
                       records="|".join(t["records"]), positions=len(t["records"]) or 1,
                       observations=len(observations),
                       sources="|".join(source for source, _, _ in observations),
                       devices="|".join(machine for _, machine, _ in observations),
                       state="|".join(state for _, _, state in observations) or "unrun")
