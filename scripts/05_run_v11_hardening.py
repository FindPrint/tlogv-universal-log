"""Step 5b Script (v1.1.0): Execute Scientific Hardening Suite (Packs 1 + 2)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.hardening_v11 import run_all_v11_hardening


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TLogV v1.1.0 scientific hardening audits.")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    res = run_all_v11_hardening(max_workers=args.workers)
    print("\n=== v1.1.0 HARDENING SUMMARY ===")
    print("Total runtime:", res["total_runtime_s"], "s")
    print("\n--- Pooled H0 Calibration ---")
    print(json.dumps(res["pooled_h0_calibration"], indent=2))
    print("\n--- WDBC Anti-Selection-Bias ---")
    print(json.dumps(res["wdbc_anti_selection_bias"], indent=2))
    print("\n--- Multi-Tie-Consensus B=20 ---")
    for r in res["multi_tie_consensus_B20"]["pairs"]:
        print(
            f"  {r['system_id']:22s} | {r['control']:20s} -> {r['target']:20s} | "
            f"uniq={r['control_unique_ratio']*100:4.1f}% | nonNull={r['non_null_consensus_rate']*100:5.1f}% | "
            f"maxT={r['maxt_sig_consensus_rate']*100:5.1f}% | robust={r['robust_non_null_ge80']}"
        )


if __name__ == "__main__":
    main()
