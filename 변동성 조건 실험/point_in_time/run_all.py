"""Rebuild the separate point-in-time evaluation and fee-adjusted backtest."""

from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main():
    for script in ("build_cohort.py", "evaluate.py", "backtest.py"):
        subprocess.run([sys.executable, "-u", str(HERE / script)], check=True, cwd=HERE)


if __name__ == "__main__":
    main()
