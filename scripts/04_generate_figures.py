"""Step 5 Script: Generate all 7 publication-grade (300 DPI) figures."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.figures import generate_all_figures


def main() -> None:
    paths = generate_all_figures()
    for p in paths:
        print(f"[FIG] Generated {p} ({p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
