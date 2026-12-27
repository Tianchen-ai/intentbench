from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from intentbench.harness import registered_timing_methods
from .variants import ShapeSemantics


class BenchError(RuntimeError):
    status = "execution_failed"


class ExpressionGap(BenchError):
    status = "expression_gap"


class EnvironmentUnavailable(BenchError):
    status = "environment_missing"


class ImplementationMissing(BenchError):
    status = "implementation_missing"


class UnsupportedSignature(BenchError):
    status = "unsupported"


@dataclass(frozen=True)
class Case:
    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    primary_case: str | None = None
    variant: str | None = None


@dataclass(frozen=True)
class Environment:
    device: str = "cpu"
    intent_root: Path | None = None
    compiler: str | None = None
    threads: int = 1
    options: Mapping[str, Any] = field(default_factory=dict)
    python: str | None = None
    name: str = "local"
    output_root: Path | None = None
    cpus: tuple[int, ...] | None = None
    launcher: tuple[str, ...] = ()


@dataclass(frozen=True)
class Measurement:
    method: str = "auto"
    samples: int | None = None
    warmup: int | None = None
    scope: str = "operator"
    enabled: bool = True
    cache: str = "flush"
    warmup_ms: float = 25
    rep_ms: float = 100
    throughput: str | None = None
    fresh_compile_cache: bool = False
    paired_rounds: int = 0
    protocol: str = "standard"

    def __post_init__(self):
        if self.paired_rounds < 0:
            raise ValueError("paired round count cannot be negative")
        if self.protocol not in ("standard", "host_eager", "cuda_external", "mojo_native"):
            raise ValueError(f"unknown measurement protocol: {self.protocol}")
        if self.protocol == "mojo_native" and (
            self.method != "native" or self.scope != "operator" or self.cache != "warm"
            or self.samples != 7 or self.warmup != 0
        ):
            raise ValueError("mojo_native requires seven warm native operator samples after one pilot")
        if self.scope == "prepared_call":
            object.__setattr__(self, "scope", "operator")
        if (self.samples is not None and self.samples < 1) or (self.warmup is not None and self.warmup < 0):
            raise ValueError("samples must be positive and warmup nonnegative")
        if self.warmup_ms < 0 or self.rep_ms <= 0:
            raise ValueError("warmup_ms must be nonnegative and rep_ms positive")
        if self.cache not in {"flush", "warm"}:
            raise ValueError("cache must be flush or warm")
        if self.throughput not in {None, "tflops", "gbps"}:
            raise ValueError("throughput must be tflops or gbps")
        if self.method not in registered_timing_methods():
            raise ValueError(f"unknown timing method: {self.method}")
        if self.scope not in {"operator", "host_call"}:
            raise ValueError("scope must be operator or host_call")
        if self.scope == "host_call" and self.method not in {"auto", "host"}:
            raise ValueError("host_call measures Python entry-to-completion time; use auto or host timing")


@dataclass
class PreparedCall:
    launch: Callable[[], Any]
    result: Callable[[], Any]
    reset: Callable[[], None] | None = None
    compile: Callable[[], None] | None = None
    synchronize: Callable[[], None] | None = None
    close: Callable[[], None] | None = None
    native_measure: Callable[[Measurement], Sequence[float]] | None = None
    device: str = "cpu"
    timing: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    scopes: tuple[str, ...] = ("operator",)
    host_run: Callable[[], Any] | None = None
    host_result: Callable[[], Any] | None = None
    tolerance: Any = None
    owners: Any = None
    tuning_report: Callable[[], dict] | None = None
    compiler_observations: Callable[[], Sequence[Any]] | None = None
    sentinel_guard: Any = None
    permissions: Any = None
    provenance: Any = None
    replayable: bool = False

    def __post_init__(self):
        self.scopes = tuple("operator" if scope == "prepared_call" else scope for scope in self.scopes)


@dataclass(frozen=True)
class Implementation:
    name: str
    prepare: Callable[[Case, Any, Environment], PreparedCall]
    description: str = ""


@dataclass
class Workload:
    name: str
    cases: Sequence[Case]
    inputs: Callable[[Case, int], Any]
    implementations: Mapping[str, Implementation]
    oracle: Callable[[Case, Any], Any] | Implementation | None = None
    tolerance: Any = None
    fp64_oracle: Callable[[Case, Any], Any] | None = None
    canonicalize: Callable[..., Any] | None = None
    check_signed_zero: bool = False
    family: str = "custom"
    description: str = ""
    work: Callable[[Case], Mapping[str, float]] | None = None
    default_baseline: str | None = None
    parameter_keys: tuple[str, ...] | None = None
    materialized_inputs: bool = True
    prepare_inputs: Callable[[Case, Any, Environment], Any] | None = None
    variant_semantics: ShapeSemantics | None = None
    # Some historical sources use a different return storage than the
    # input. Only project the independent ideal result, never the actual.
    output_dtypes: Mapping[str, str] = field(default_factory=dict)

    def expected_for(self, participant, reference, ideal):
        if participant not in self.output_dtypes:
            return reference
        import torch
        if not isinstance(ideal, torch.Tensor) or ideal.dtype != torch.float64:
            raise ValueError("per-participant storage requires an independent FP64 result")
        return ideal.to(getattr(torch, self.output_dtypes[participant]))

    def __post_init__(self):
        names = [case.name for case in self.cases]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate case names in {self.name}")


@dataclass
class Result:
    workload: str
    family: str
    case: str
    parameters: dict
    implementation: str
    status: str = "pending"
    correctness: str = "unchecked"
    stage: str = "inputs"
    device: str = ""
    method: str = ""
    scope: str = ""
    samples_ms: list[float] = field(default_factory=list)
    median_ms: float | None = None
    iqr_ms: float | None = None
    baseline: str | None = None
    baseline_ms: float | None = None
    speedup: float | None = None

    stages_seconds: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    traceback: str | None = None
    latency_comparison: dict | None = None
