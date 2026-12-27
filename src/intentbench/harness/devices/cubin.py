"""Optional read-only GPU resource inspection after the first return."""
from pathlib import Path
from importlib.util import find_spec
import os
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


def resource_usage(text, symbol):
    """Accept the exact function only. SHARED here excludes dynamic allocation."""
    lines = text.splitlines()
    matches = [index for index, line in enumerate(lines)
               if line.strip() == f"Function {symbol}:"]
    if len(matches) != 1:
        return {}
    names = dict(REG="registers_per_thread", STACK="stack_bytes",
                 SHARED="static_shared_bytes", LOCAL="local_bytes")
    values = {}
    for line in lines[matches[0] + 1:]:
        if line.strip().startswith("Function ") or not line.strip():
            break
        for key, value in re.findall(r"\b(REG|STACK|SHARED|LOCAL):\s*(\d+)\b", line):
            if names[key] in values:
                return {}
            values[names[key]] = int(value)
    return values if "registers_per_thread" in values else {}


def _inspect(exe, symbol, data):
    if not exe:
        return {}, "cuobjdump unavailable"
    try:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "kernel.cubin"
            path.write_bytes(data)
            result = subprocess.run([exe, "--dump-resource-usage", str(path)], timeout=15,
                                    capture_output=True, check=True, text=True)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return {}, "cuobjdump failed"
    obs = resource_usage(result.stdout, symbol)
    return obs, None if obs else "unresolved function"


def _tools():
    primary = shutil.which("cuobjdump")
    if primary:
        yield "path", primary
    # The default toolkit on a shared machine can predate the target SM.
    # Use only a pre-existing inspection binary. Never change PATH, import
    # another compiler or run a second compilation.
    package = find_spec("triton")
    if package and package.origin:
        local = Path(package.origin).parent / "backends/nvidia/bin/cuobjdump"
        if (local.is_file() and os.access(local, os.X_OK)
                and (not primary or local.resolve() != Path(primary).resolve())):
            yield "triton_toolkit", str(local)


def collect_images(call, report):
    """Fill only cuTile resources, preserving original step indices and tuning identity."""
    if "steps" in report:
        for step, desc in zip(call.steps, report["steps"], strict=True):
            if desc.get("op") == "call":
                collect_images(step, desc)
        return
    images = getattr(call, "native_images", None)
    if images is None:
        return
    tools = list(_tools())
    records = []
    for rid, options, symbol, binary in images():
        obs, reason, inspector = {}, "cuobjdump unavailable", None
        for name, exe in tools:
            obs, reason = _inspect(exe, symbol, binary)
            if obs:
                inspector = name
                break
        records.append(dict(row_id=rid, requested=options, observed=obs,
                            unavailable=reason, inspector=inspector))
    if records:
        report["native_resources"] = records


def instruction_sites(text, symbol):
    """Count static instructions for exactly one function in a cuobjdump listing."""
    from collections import Counter

    sections = re.split(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", text)
    bodies = [s for name, s in zip(sections[1::2], sections[2::2]) if name == symbol]
    if len(bodies) != 1:
        return {}
    ops = Counter(re.findall(
        r"(?m)^\s*/\*[0-9a-fA-F]+\*/\s*(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)\b", bodies[0]))
    if not ops["EXIT"]:
        return {}
    return {op: ops[op] for op in ("HGMMA", "HMMA", "UTMALDG", "UTMASTG", "LDG", "STG", "LDL", "STL")}


def selected_sites(call, report):
    """Inspect the selected cubin on SM90, without compiling or replaying the kernel."""
    row = report.get("winner_row_id")
    images = [entry for entry in getattr(call, "native_images", lambda: ())() if entry[0] == row]
    if len(images) != 1:
        return {}
    _, _, name, binary = images[0]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "selected.cubin"
        path.write_bytes(binary)
        for _, exe in _tools():
            try:
                result = subprocess.run([exe, "--dump-sass", str(path)], timeout=30,
                                        capture_output=True, check=True, text=True)
            except (OSError, subprocess.SubprocessError, UnicodeError):
                continue
            stats = instruction_sites(result.stdout, name)
            if stats:
                return stats
    return {}
