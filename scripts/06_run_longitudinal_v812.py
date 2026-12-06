"""Run comparative v8.11.3 -> v8.12.0 validation and real longitudinal benchmark (M=199 IAAFT).

Usage:
    python scripts/06_run_longitudinal_v812.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.data_longitudinal import build_all_longitudinal_datasets  # noqa: E402
from tlogv_study.longitudinal_v812 import (  # noqa: E402
    run_longitudinal_benchmark_v812,
    run_v812_comparative_validation,
)


def main() -> int:
    print("=== [1/3] Ensuring real longitudinal datasets are curated offline ===", flush=True)
    build_all_longitudinal_datasets(force_download=False)

    print("\n=== [2/3] Running comparative v8.11.3 vs v8.12.0 validation ===", flush=True)
    comp = run_v812_comparative_validation()
    print(json.dumps(comp, indent=2), flush=True)

    print("\n=== [3/3] Running UNIVERSAL_LOG v8.12.0 real longitudinal benchmark (M=199 FULL / M=99 Ablation IAAFT) ===", flush=True)
    summary = run_longitudinal_benchmark_v812(n_surrogates=199, n_surrogates_ablation=99, max_workers=4)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
