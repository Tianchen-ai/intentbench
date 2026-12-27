"""Execute a serialized public request in the selected installed environment.

Thread environment variables and CPU affinity are applied using stdlib-only
primitives before importing any scientific or compiler runtime (torch, oneDNN,
NumPy, or PyTorch), matching torch.utils.benchmark and pyperf worker rules.
"""
import faulthandler
import json
import os
from pathlib import Path
import signal
import sys

_CPU_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "INTENT_CPU_THREADS",
)


def bootstrap_worker_process(raw_request: dict) -> None:
    """Configure thread counts and CPU affinity before importing runtime libraries."""
    env = raw_request.get("environment") or {}
    device = env.get("device") or "cpu"
    threads = int(env.get("threads") or 1)
    if device in {"cpu", "auto"} and threads >= 1:
        count = str(threads)
        for name in _CPU_THREAD_ENV_VARS:
            os.environ[name] = count
    if device == "cpu" and (env.get("options") or {}).get("historical_cpu_wait"):
        # Match the archived worker environment for both the generated
        # entry and its peer before importing either thread runtime.
        os.environ.update(OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0", GOMP_SPINCOUNT="0")
    cpus = env.get("cpus")
    if cpus is not None and hasattr(os, "sched_setaffinity"):
        selected = {int(c) for c in cpus}
        if selected and not selected.issubset(os.sched_getaffinity(0)):
            raise RuntimeError("requested CPU set is outside the worker affinity mask")
        if selected and selected.issubset(os.sched_getaffinity(0)):
            os.sched_setaffinity(0, selected)


def main():
    faulthandler.register(signal.SIGTERM, chain=True)
    raw = json.loads(Path(sys.argv[1]).read_text())
    bootstrap_worker_process(raw)
    from .request import RunRequest
    from .service import execute_local

    request = RunRequest.read(raw)
    outcome = execute_local(request)
    for row in outcome.results:
        if row.error:
            print(row.traceback or row.error, file=sys.stderr, flush=True)
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
