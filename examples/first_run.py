"""Check a small NumPy workload using the same CLI as an installed benchmark."""
import argparse
from pathlib import Path

from intentbench.cli import main


if __name__ == "__main__":
    flags = argparse.ArgumentParser(description=__doc__)
    flags.add_argument("--output", type=Path, default=Path("output/first-run"))
    args = flags.parse_args()
    workload = Path(__file__).resolve().with_name("custom.py")
    raise SystemExit(main(["run", str(workload), "--device", "cpu", "--impl", "mine",
                           "--case", "small", "--check-only", "--output", str(args.output)]))
