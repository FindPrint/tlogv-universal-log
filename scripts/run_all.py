"""End-to-end single-command reproducible orchestrator for the TLogV scientific study."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(f"Command failed (exit {res.returncode}): {' '.join(cmd)}")
    print(f"<<< Finished in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    py = sys.executable
    run_step([py, "scripts/01_build_datasets.py"])
    run_step([py, "scripts/02_run_experiments.py", "--phase", "ab", "--workers", "4"])
    run_step([py, "scripts/02_run_experiments.py", "--phase", "c", "--workers", "4"])
    run_step([py, "scripts/03_run_audit_and_stats.py"])
    run_step([py, "scripts/05_run_v11_hardening.py", "--workers", "4"])
    run_step([py, "scripts/04_generate_figures.py"])
    run_step([py, "-m", "pytest", "-v", "tests/"])
    print("\n[ALL STEPS COMPLETED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
