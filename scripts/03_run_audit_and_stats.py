"""Step 4 Script: Execute Independent Scientific Audit & Hypothesis Tests (H1-H6)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.audit_suite import run_full_audit


def main() -> None:
    audit = run_full_audit()
    print("=== AUDIT COMPLETE ===", flush=True)
    print("Runtime:", audit["runtime_s"], "s")
    print("KD-Tree exactness:", audit["audit_math_and_determinism"])
    print(
        "M=33 vs M=99 agreement:",
        f"{audit['audit_surrogate_M33_vs_M99']['exact_agreement_rate']*100:.1f}%",
        "kappa=",
        round(audit["audit_surrogate_M33_vs_M99"]["cohens_kappa"], 3),
    )
    print("\n--- H5 Cross-Domain Summary ---")
    for r in audit["H5_cross_domain_and_engines"]["by_domain"]:
        print(
            f"  {r['domain']:16s} | GradeAB={r['grade_AB_rate']*100:5.1f}% | "
            f"TG29_NL={r['full_tg29_nonlinear_rate']*100:5.1f}% | "
            f"TG29_DA={r['full_tg29_dim_anom_rate']*100:5.1f}% | "
            f"TG4_nonNull={r['full_tg4_non_null_rate']*100:5.1f}% | kappa={r['all_states_tg29_vs_tg4_kappa']:+.3f}"
        )
    print("\n--- H3 Remove-One Ablation Change Rate vs Null ---")
    for r in audit["H3_remove_ablation"]["by_system"]:
        print(
            f"  {r['system_id']:24s} | TG29_chg={r['tg29_change_rate']*100:5.1f}% (q={r['tg29_q_bh_vs_null']:.4g}) | "
            f"TG4_chg={r['tg4_change_rate']*100:5.1f}% | rem_std={r['tg29_rate_when_removing_std']*100:4.1f}% rem_unc={r['tg29_rate_when_removing_unc']*100:4.1f}%"
        )
    print("\n--- H6 Clinical Ground Truth ---")
    print(json.dumps(audit["H6_clinical_ground_truth"], indent=2))


if __name__ == "__main__":
    main()
