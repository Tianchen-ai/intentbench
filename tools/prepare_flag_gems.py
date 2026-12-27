"""Prepare an isolated FlagGems support package for the registered CUDA code.

Run once per environment, then prepend the output directory to PYTHONPATH.
The measured kernels and their launch configurations are unchanged. Only
the host argument list used on a cache hit and the destination type in
the pointwise helper need adapting to the installed Triton interface.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil


def adapt(root, version):
    if version[:2] not in ((3, 7), (3, 8)):
        raise ValueError("This compatibility patch is for Triton 3.7 and 3.8 only.")
    changed = []
    entry = root / "utils/libentry.py"
    source = entry.read_text()
    # CompiledKernel expects the complete bound signature in positional
    # order, including constants. Select the existing full-argument path.
    guard = "major_version == 3 and 3 <= minor_version <= 6"
    if source.count(guard) != 3:
        raise ValueError("Unrecognized FlagGems dispatcher. Check the dependency revision.")
    entry.write_text(source.replace(guard, f"major_version == 3 and 3 <= minor_version <= {version[1]}"))
    changed.append("utils/libentry.py")
    if version[:2] == (3, 8):
        helper = root / "utils/pointwise_dynamic.py"
        source = helper.read_text()
        # A block pointer is now an aggregate. The original output pointer
        # still carries the actual element dtype, as for the input loads.
        old = "out{i}.to(out{i}_bptr.type.element_ty)"
        if source.count(old) != 1:
            raise ValueError("Unrecognized FlagGems block pointer template.")
        helper.write_text(source.replace(old, "out{i}.to(out{i}_ptr.type.element_ty)"))
        changed.append("utils/pointwise_dynamic.py")
    return changed


def main():
    from importlib.metadata import version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    spec = importlib.util.find_spec("flag_gems")
    if spec is None or not spec.origin:
        raise RuntimeError("Install the FlagGems support package first.")
    source = Path(spec.origin).resolve().parent
    destination = args.destination.resolve()
    if source in destination.parents or source == destination:
        raise ValueError("Choose a separate directory outside the installed package.")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    root = destination / "flag_gems"
    shutil.copytree(source, root, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    compiler = version("triton")
    files = adapt(root, tuple(map(int, compiler.split(".")[:2])))
    record = {"triton": compiler, "flag_gems": version("flag_gems"), "changes": files}
    report = json.dumps(record, indent=2)
    (destination / "compatibility.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
