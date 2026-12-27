#!/usr/bin/env python3
"""Validate the source-level boundaries of an assembled anonymous artifact."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


FORBIDDEN = re.compile("|".join(("compiler" + "infra", "compiler" + "_" + "infra",
                                  "Compiler" + "Infra", "tile" + "lang")), re.I)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("compiler_root", type=Path)
    p.add_argument("bench_root", type=Path)
    args = p.parse_args(argv)
    failures = []
    for root in (args.compiler_root.resolve(), args.bench_root.resolve()):
        for path in root.rglob("*"):
            if (not path.is_file() or ".git" in path.parts or "build" in path.parts
                    or path.resolve() == Path(__file__).resolve()):
                continue
            if path.suffix in {".pyc", ".so", ".o", ".a"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if FORBIDDEN.search(text):
                failures.append(str(path))
    if failures:
        print("forbidden internal names:")
        print("\n".join(failures))
        return 1
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(args.bench_root / "src")
    listed = subprocess.run(
        [sys.executable, "-m", "intentbench.cli", "list", "--kind", "suites", "--json"],
        cwd=args.bench_root, env=env, check=False,
    )
    return listed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
