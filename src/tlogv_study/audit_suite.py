"""Independent Scientific Audit & Formal Hypothesis Testing Suite (H1-H6).

Provides:
- Formal statistical tests with Benjamini-Hochberg FDR control for H1..H6
- External zero-leakage clinical ground-truth validation on WDBC & TCGA-COADREAD
- High-resolution M=33 vs M=99 IAAFT surrogate stability audit
- Tie-block permutation invariance audit for integer-quantized clinical axes
- Static-ordering bug impact quantification vs upstream monolith
- Deterministic reproducibility verification & full SHA-256 manifest builder
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    AUDIT_DIR,
    DATA_PROCESSED_DIR,
    MASTER_SEED,
    N_SURROGATES_AUDIT,
    N_SURROGATES_TG29,
    ONSAGER_TC_2D_ISING,
    PFEUTY_GC_1D_TFIM,
    PROJECT_ROOT,
    RESULTS_DIR,
    SYSTEM_ORDER,
    SYSTEM_SPECS,
    TABLES_DIR,
)
from .monolith_bridge import limit_blas_threads, load_monolith, sha256_file, upstream_provenance
from .rotation_ablation import deterministic_seed, tg4_levina_bickel_kdtree


def bh_fdr(pvals: List[float]) -> List[float]:
    """Exact Benjamini-Hochberg step-up FDR q-values preserving NaN positions."""
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    valid_idx = np.where(np.isfinite(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return out.tolist()
    pv = arr[valid_idx]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out[valid_idx[order]] = q
    return out.tolist()


def cohens_kappa(y1: List[str], y2: List[str]) -> float:
    """Unweighted Cohen's kappa for two discrete verdict sequences."""
    if len(y1) != len(y2) or len(y1) == 0:
        return float("nan")
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    po = sum(a == b for a, b in zip(y1, y2)) / n
    pe = sum((y1.count(lbl) / n) * (y2.count(lbl) / n) for lbl in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def audit_h1_critical_recovery(df_a: pd.DataFrame, df_b: pd.DataFrame) -> Dict[str, Any]:
    """H1: Recovery of Onsager Tc (classical) and Pfeuty gc (quantum) + finite-size scaling."""
    out: Dict[str, Any] = {"classical_ising": {}, "quantum_tfim": {}}

    for group_key, prefix, theo, ctrl_name in (
        ("classical_ising", "ising_classical_", ONSAGER_TC_2D_ISING, "temperature"),
        ("quantum_tfim", "ising_quantum_", PFEUTY_GC_1D_TFIM, "transverse_field"),
    ):
        sub_a = df_a[(df_a["system_id"].str.startswith(prefix)) & (df_a["control"] == ctrl_name)]
        sub_b = df_b[(df_b["system_id"].str.startswith(prefix)) & (df_b["control"] == ctrl_name)]
        sys_rows = []
        for sid in sorted(sub_a["system_id"].unique()):
            sa = sub_a[sub_a["system_id"] == sid]
            sb_full = sub_b[(sub_b["system_id"] == sid) & (sub_b["subset_id"] == "FULL")]
            sb_std = sub_b[(sub_b["system_id"] == sid) & (sub_b["subset_id"] == "STD_BASELINE")]
            std_a = sa[sa["target_type"] == "standard"]
            unc_a = sa[sa["target_type"] == "uncommon"]
            best_row = sa.loc[sa["abs_err_critical"].idxmin()] if sa["abs_err_critical"].notna().any() else None
            sys_rows.append({
                "system_id": sid,
                "theoretical_critical": theo,
                "n_targets": int(len(sa)),
                "grade_AB_count": int(sa["grade"].isin(["A", "B"]).sum()),
                "grade_A_count": int((sa["grade"] == "A").sum()),
                "median_T0_all": float(sa["T0"].median()),
                "median_abs_err_all": float(sa["abs_err_critical"].median()),
                "median_abs_err_std": float(std_a["abs_err_critical"].median()),
                "median_abs_err_unc": float(unc_a["abs_err_critical"].median()),
                "best_target": str(best_row["target"]) if best_row is not None else "",
                "best_target_T0": float(best_row["T0"]) if best_row is not None else float("nan"),
                "best_target_err": float(best_row["abs_err_critical"]) if best_row is not None else float("nan"),
                "best_target_grade": str(best_row["grade"]) if best_row is not None else "",
                "mv_full_T0": float(sb_full["mv_T0"].iloc[0]) if len(sb_full) else float("nan"),
                "mv_full_err": float(sb_full["mv_abs_err_critical"].iloc[0]) if len(sb_full) else float("nan"),
                "mv_full_verdict": str(sb_full["mv_verdict"].iloc[0]) if len(sb_full) else "",
                "mv_std_T0": float(sb_std["mv_T0"].iloc[0]) if len(sb_std) else float("nan"),
                "mv_std_err": float(sb_std["mv_abs_err_critical"].iloc[0]) if len(sb_std) else float("nan"),
            })
        out[group_key] = sys_rows
    return out


def audit_h2_directional_asymmetry(df_a: pd.DataFrame, df_c: pd.DataFrame) -> Dict[str, Any]:
    """H2: Directional asymmetry between (c, y) and (y, c) in Grade, Tension Gap, and TG-29 verdict."""
    rows = []
    full_c = df_c[df_c["subset_id"] == "FULL"]

    for sid in SYSTEM_ORDER:
        sa = df_a[df_a["system_id"] == sid].set_index(["control", "target"])
        sc = full_c[full_c["system_id"] == sid].set_index(["control", "target"])
        fluxes = list(SYSTEM_SPECS[sid].all_fluxes)
        grade_diff = 0
        verdict_diff = 0
        verdict_tg4_diff = 0
        gap_diffs = []
        n_pairs = 0
        for i in range(len(fluxes)):
            for j in range(i + 1, len(fluxes)):
                u, v = fluxes[i], fluxes[j]
                if (u, v) not in sa.index or (v, u) not in sa.index:
                    continue
                n_pairs += 1
                if sa.loc[(u, v), "grade"] != sa.loc[(v, u), "grade"]:
                    grade_diff += 1
                if sc.loc[(u, v), "verdict_tg29"] != sc.loc[(v, u), "verdict_tg29"]:
                    verdict_diff += 1
                if sc.loc[(u, v), "verdict_tg4"] != sc.loc[(v, u), "verdict_tg4"]:
                    verdict_tg4_diff += 1
                g1 = float(sc.loc[(u, v), "tg29_tension_gap"])
                g2 = float(sc.loc[(v, u), "tg29_tension_gap"])
                if math.isfinite(g1) and math.isfinite(g2):
                    gap_diffs.append(abs(g1 - g2))
        rows.append({
            "system_id": sid,
            "domain": SYSTEM_SPECS[sid].domain,
            "n_unordered_pairs": n_pairs,
            "grade_asymmetry_rate": grade_diff / n_pairs if n_pairs else float("nan"),
            "tg29_verdict_asymmetry_rate": verdict_diff / n_pairs if n_pairs else float("nan"),
            "tg4_verdict_asymmetry_rate": verdict_tg4_diff / n_pairs if n_pairs else float("nan"),
            "median_abs_delta_gap_swap": float(np.median(gap_diffs)) if gap_diffs else float("nan"),
            "mean_abs_delta_gap_swap": float(np.mean(gap_diffs)) if gap_diffs else float("nan"),
        })

    # Also quantify the upstream monolith's static-ordering bug:
    # In the upstream monolith, rotating control c != canonical_control NEVER changed target verdicts!
    # Compare FULL verdicts when control == canonical vs control != canonical for the same target y.
    bug_rows = []
    for sid in SYSTEM_ORDER:
        sc = full_c[full_c["system_id"] == sid]
        canon = SYSTEM_SPECS[sid].canonical_control
        canon_map = sc[sc["control"] == canon].set_index("target")["verdict_tg29"].to_dict()
        non_canon = sc[(sc["control"] != canon) & (sc["target"].isin(canon_map.keys()))]
        disagreements = [
            row.verdict_tg29 != canon_map[row.target]
            for row in non_canon.itertuples(index=False)
        ]
        bug_rows.append({
            "system_id": sid,
            "domain": SYSTEM_SPECS[sid].domain,
            "n_rotated_control_pairs": len(disagreements),
            "n_verdicts_changed_by_true_control_resort": int(sum(disagreements)),
            "rate_changed_by_true_control_resort": float(np.mean(disagreements)) if disagreements else float("nan"),
        })
    return {"pairwise_asymmetry": rows, "monolith_static_order_bug_impact": bug_rows}


def audit_h3_remove_ablation(df_rem: pd.DataFrame) -> Dict[str, Any]:
    """H3: Leave-One-Out ablation transformation rates vs matched H0 null + uncommon vs standard impact."""
    null_rem_80 = df_rem[df_rem["system_id"] == "null_gaussian_n80"]
    null_rem_500 = df_rem[df_rem["system_id"] == "null_gaussian_n500"]
    n_null = len(null_rem_80)
    k_null_29 = int(null_rem_80["tg29_changed"].sum())
    k_null_4 = int(null_rem_80["tg4_changed"].sum())
    n_null500 = len(null_rem_500)
    k_null500_29 = int(null_rem_500["tg29_changed"].sum()) if n_null500 else k_null_29
    k_null500_4 = int(null_rem_500["tg4_changed"].sum()) if n_null500 else k_null_4

    sys_rows = []
    pvals_29 = []
    pvals_4 = []
    for sid in SYSTEM_ORDER:
        sub = df_rem[df_rem["system_id"] == sid]
        n = len(sub)
        k29 = int(sub["tg29_changed"].sum())
        k4 = int(sub["tg4_changed"].sum())
        is_null = sid.startswith("null_")
        # Compare cancer cohorts against size-matched n=500 null (if present), physics against n=80 null
        use_500 = (SYSTEM_SPECS[sid].domain == "cancer") and (n_null500 > 0)
        kn29, kn4, nn = (k_null500_29, k_null500_4, n_null500) if use_500 else (k_null_29, k_null_4, n_null)
        _, p29 = stats.fisher_exact([[k29, n - k29], [kn29, nn - kn29]], alternative="greater") if not is_null else (1.0, float("nan"))
        _, p4 = stats.fisher_exact([[k4, n - k4], [kn4, nn - kn4]], alternative="greater") if not is_null else (1.0, float("nan"))
        pvals_29.append(float(p29))
        pvals_4.append(float(p4))

        sub_std = sub[sub["removed_flux_type"] == "standard"]
        sub_unc = sub[sub["removed_flux_type"] == "uncommon"]
        sys_rows.append({
            "system_id": sid,
            "domain": SYSTEM_SPECS[sid].domain,
            "null_ref_used": "null_gaussian_n500" if use_500 else "null_gaussian_n80",
            "n_transitions": n,
            "tg29_changed_count": k29,
            "tg29_change_rate": k29 / n if n else float("nan"),
            "tg29_p_vs_null": float(p29),
            "tg4_changed_count": k4,
            "tg4_change_rate": k4 / n if n else float("nan"),
            "tg4_p_vs_null": float(p4),
            "tg29_rate_when_removing_std": float(sub_std["tg29_changed"].mean()),
            "tg29_rate_when_removing_unc": float(sub_unc["tg29_changed"].mean()),
            "median_abs_delta_gap_std": float(sub_std["delta_tg29_gap"].abs().median()),
            "median_abs_delta_gap_unc": float(sub_unc["delta_tg29_gap"].abs().median()),
            "median_abs_delta_r2_std": float(sub_std["delta_r2_context"].abs().median()),
            "median_abs_delta_r2_unc": float(sub_unc["delta_r2_context"].abs().median()),
        })

    q29 = bh_fdr(pvals_29)
    q4 = bh_fdr(pvals_4)
    for r, q_a, q_b in zip(sys_rows, q29, q4):
        r["tg29_q_bh_vs_null"] = q_a
        r["tg4_q_bh_vs_null"] = q_b

    flux_imp = (
        df_rem.groupby(["system_id", "domain", "removed_flux", "removed_flux_type"], as_index=False)
        .agg(
            n_pairs=("tg29_changed", "count"),
            tg29_change_rate=("tg29_changed", "mean"),
            tg4_change_rate=("tg4_changed", "mean"),
            mean_abs_delta_gap=("delta_tg29_gap", lambda s: float(np.nanmean(np.abs(s)))),
            mean_abs_delta_r2=("delta_r2_context", lambda s: float(np.nanmean(np.abs(s)))),
        )
        .sort_values(["system_id", "tg29_change_rate", "mean_abs_delta_r2"], ascending=[True, False, False])
    )
    return {
        "null_baseline": {
            "n_transitions": n_null,
            "tg29_change_rate": k_null_29 / n_null if n_null else float("nan"),
            "tg4_change_rate": k_null_4 / n_null if n_null else float("nan"),
        },
        "null_baseline_n500": {
            "n_transitions": n_null500,
            "tg29_change_rate": k_null500_29 / n_null500 if n_null500 else float("nan"),
            "tg4_change_rate": k_null500_4 / n_null500 if n_null500 else float("nan"),
        },
        "by_system": sys_rows,
        "by_flux": flux_imp.to_dict(orient="records"),
    }


def audit_h4_add_uncommon(
    df_a: pd.DataFrame,
    df_add_ctx: pd.DataFrame,
    df_add_unl: pd.DataFrame,
) -> Dict[str, Any]:
    """H4: Context-transformation and new-role unlock impact of adding uncommon fluxes."""
    null_add = df_add_ctx[(df_add_ctx["system_id"] == "null_gaussian_n80") & (df_add_ctx["added_scope"] == "single_uncommon")]
    k_null = int(null_add["tg29_changed"].sum())
    n_null = len(null_add)

    sys_rows = []
    pvals = []
    for sid in SYSTEM_ORDER:
        sub_s = df_add_ctx[(df_add_ctx["system_id"] == sid) & (df_add_ctx["added_scope"] == "single_uncommon")]
        sub_all = df_add_ctx[(df_add_ctx["system_id"] == sid) & (df_add_ctx["added_scope"] == "all_uncommon_cumulative")]
        sub_u = df_add_unl[df_add_unl["system_id"] == sid]
        sa = df_a[df_a["system_id"] == sid]
        sa_std = sa[sa["pair_category"] == "standard->standard"]
        sa_involving_unc = sa[sa["pair_category"] != "standard->standard"]

        ks = int(sub_s["tg29_changed"].sum())
        ns = len(sub_s)
        _, p = stats.fisher_exact([[ks, ns - ks], [k_null, n_null - k_null]], alternative="greater") if not sid.startswith("null_") else (1.0, float("nan"))
        pvals.append(float(p))

        sys_rows.append({
            "system_id": sid,
            "domain": SYSTEM_SPECS[sid].domain,
            "add1_tg29_change_rate": float(sub_s["tg29_changed"].mean()),
            "add1_tg4_change_rate": float(sub_s["tg4_changed"].mean()),
            "add1_p_vs_null": float(p),
            "add_all3_tg29_change_rate": float(sub_all["tg29_changed"].mean()),
            "add_all3_tg4_change_rate": float(sub_all["tg4_changed"].mean()),
            "add_all3_median_delta_r2": float(sub_all["delta_r2_context"].median()),
            "unlocked_pairs_n": int(len(sub_u)),
            "unlocked_nonlinear_tg29_rate": float((sub_u["verdict_tg29"] == "NONLINEAR_STRUCTURE").mean()),
            "unlocked_dim_anom_tg29_rate": float((sub_u["verdict_tg29"] == "DIM_ANOMALY_VS_SURROGATE").mean()),
            "grade_AB_rate_std_only_pairs": float(sa_std["grade"].isin(["A", "B"]).mean()),
            "grade_AB_rate_involving_uncommon": float(sa_involving_unc["grade"].isin(["A", "B"]).mean()),
        })

    qs = bh_fdr(pvals)
    for r, q in zip(sys_rows, qs):
        r["add1_q_bh_vs_null"] = q

    per_uncommon = (
        df_add_ctx[df_add_ctx["added_scope"] == "single_uncommon"]
        .groupby(["system_id", "domain", "added_flux"], as_index=False)
        .agg(
            ctx_tg29_change_rate=("tg29_changed", "mean"),
            ctx_tg4_change_rate=("tg4_changed", "mean"),
            ctx_mean_delta_r2=("delta_r2_context", "mean"),
            ctx_mean_abs_delta_gap=("delta_tg29_gap", lambda s: float(np.nanmean(np.abs(s)))),
        )
    )
    return {"by_system": sys_rows, "by_added_uncommon_flux": per_uncommon.to_dict(orient="records")}


def audit_h5_cross_domain_and_engines(df_a: pd.DataFrame, df_c: pd.DataFrame) -> Dict[str, Any]:
    """H5: Cross-domain synthesis + TG-29 vs TG-4 concordance (binary non-null detection)."""
    full_c = df_c[df_c["subset_id"] == "FULL"]
    dom_rows = []
    for dom in ("ising_classical", "ising_quantum", "cancer", "null_control"):
        sa = df_a[df_a["domain"] == dom]
        sc = full_c[full_c["domain"] == dom]
        sc_all = df_c[df_c["domain"] == dom]
        b29 = ["NON_NULL" if v in ("NONLINEAR_STRUCTURE", "DIM_ANOMALY_VS_SURROGATE") else "NULL" for v in sc_all["verdict_tg29"]]
        b4 = ["NON_NULL" if v not in ("NULL_CONTRADICTED", "UNDERPOWERED") else "NULL" for v in sc_all["verdict_tg4"]]
        dom_rows.append({
            "domain": dom,
            "n_systems": int(sa["system_id"].nunique()),
            "n_rotation_pairs": int(len(sa)),
            "grade_A_rate": float((sa["grade"] == "A").mean()),
            "grade_AB_rate": float(sa["grade"].isin(["A", "B"]).mean()),
            "grade_D_rate": float((sa["grade"] == "D").mean()),
            "p3_rename_invariance_rate": float(sa["p3_rename_invariant"].mean()),
            "full_tg29_nonlinear_rate": float((sc["verdict_tg29"] == "NONLINEAR_STRUCTURE").mean()),
            "full_tg29_dim_anom_rate": float((sc["verdict_tg29"] == "DIM_ANOMALY_VS_SURROGATE").mean()),
            "full_tg29_null_rate": float((sc["verdict_tg29"] == "LINEAR_OR_STOCHASTIC_NULL").mean()),
            "full_tg4_non_null_rate": float((~sc["verdict_tg4"].isin(["NULL_CONTRADICTED", "UNDERPOWERED"])).mean()),
            "all_states_tg29_vs_tg4_binary_agree": float(np.mean([x == y for x, y in zip(b29, b4)])),
            "all_states_tg29_vs_tg4_kappa": cohens_kappa(b29, b4),
            "median_full_r2_context": float(sc["r2_context"].median()),
            "median_full_tg29_gap": float(sc["tg29_tension_gap"].median()),
        })
    return {"by_domain": dom_rows}


def audit_h6_clinical_ground_truth(df_a: pd.DataFrame) -> Dict[str, Any]:
    """H6: Post-hoc zero-leakage clinical ground-truth validation on WDBC & TCGA-COADREAD."""
    out: Dict[str, Any] = {}

    # 1. UCI WDBC: check whether blindly detected thresholds separate benign vs malignant!
    wdbc_flux = pd.read_csv(DATA_PROCESSED_DIR / "cancer_wdbc_morphometry.csv")
    wdbc_aud = pd.read_csv(DATA_PROCESSED_DIR / "cancer_wdbc_morphometry_diagnostics.csv")
    y_mal = wdbc_aud["diagnosis_malignant"].to_numpy(dtype=int)
    wdbc_a = df_a[(df_a["system_id"] == "cancer_wdbc_morphometry") & (df_a["grade"].isin(["A", "B"]))]

    wdbc_checks = []
    for ctrl in ("mean_radius", "mean_concavity", "isoperimetric_quotient", "pleomorphism_area_ratio"):
        sub = wdbc_a[wdbc_a["control"] == ctrl]
        if len(sub) == 0:
            sub = df_a[(df_a["system_id"] == "cancer_wdbc_morphometry") & (df_a["control"] == ctrl)]
        med_t0 = float(sub["T0"].median())
        x = wdbc_flux[ctrl].to_numpy(dtype=float)
        hi = x >= med_t0
        lo = ~hi
        a11 = int((hi & (y_mal == 1)).sum())
        a10 = int((hi & (y_mal == 0)).sum())
        a01 = int((lo & (y_mal == 1)).sum())
        a00 = int((lo & (y_mal == 0)).sum())
        orr, pval = stats.fisher_exact([[a11, a10], [a01, a00]])
        rate_lo = a01 / max(1, a01 + a00)
        rate_hi = a11 / max(1, a11 + a10)
        # Balanced accuracy oriented to whichever side has higher malignancy
        if rate_hi >= rate_lo:
            tpr = a11 / max(1, a11 + a01)
            tnr = a00 / max(1, a00 + a10)
        else:
            tpr = a01 / max(1, a11 + a01)
            tnr = a10 / max(1, a00 + a10)
        wdbc_checks.append({
            "control": ctrl,
            "n_grade_AB_targets": int(len(wdbc_a[wdbc_a["control"] == ctrl])),
            "median_blind_T0": med_t0,
            "malignancy_rate_below_T0": round(rate_lo, 4),
            "malignancy_rate_above_T0": round(rate_hi, 4),
            "balanced_accuracy": round(0.5 * (tpr + tnr), 4),
            "odds_ratio": float(orr),
            "fisher_p": float(pval),
        })
    out["wdbc_malignancy_validation"] = wdbc_checks

    # 2. TCGA-COADREAD: check whether blindly detected thresholds recover MSI-H (HM-indel) vs CIN!
    coad_flux = pd.read_csv(DATA_PROCESSED_DIR / "cancer_tcga_coadread.csv")
    coad_aud = pd.read_csv(DATA_PROCESSED_DIR / "cancer_tcga_coadread_diagnostics.csv")
    subtypes = coad_aud["SUBTYPE"].fillna("UNKNOWN").astype(str)
    is_msi_subtype = subtypes.str.contains("HM-indel|MSI", case=False, regex=True).to_numpy()
    coad_a = df_a[df_a["system_id"] == "cancer_tcga_coadread"]

    coad_checks = []
    for ctrl in ("msi_mantis_score", "tmb_nonsynonymous", "fraction_genome_altered", "aneuploidy_score", "buffa_hypoxia_score", "tbl_score"):
        sub_ab = coad_a[(coad_a["control"] == ctrl) & (coad_a["grade"].isin(["A", "B"]))]
        sub_use = sub_ab if len(sub_ab) else coad_a[coad_a["control"] == ctrl]
        med_t0 = float(sub_use["T0"].median())
        x = coad_flux[ctrl].to_numpy(dtype=float)
        hi = x >= med_t0
        lo = ~hi
        a11 = int((hi & is_msi_subtype).sum())
        a10 = int((hi & (~is_msi_subtype)).sum())
        a01 = int((lo & is_msi_subtype).sum())
        a00 = int((lo & (~is_msi_subtype)).sum())
        orr, pval = stats.fisher_exact([[a11, a10], [a01, a00]])
        coad_checks.append({
            "control": ctrl,
            "n_grade_AB_targets": int(len(sub_ab)),
            "median_blind_T0": med_t0,
            "msi_hm_rate_below_T0": round(a01 / max(1, a01 + a00), 4),
            "msi_hm_rate_above_T0": round(a11 / max(1, a11 + a10), 4),
            "odds_ratio": float(orr),
            "fisher_p": float(pval),
        })
    out["tcga_coadread_msi_vs_cin_validation"] = coad_checks
    out["tcga_coadread_subtype_counts"] = subtypes.value_counts().to_dict()

    # 3. TCGA-BRCA: check whether blind thresholds separate PAM50 aggressive (Basal/Her2/LumB) vs LumA!
    brca_flux = pd.read_csv(DATA_PROCESSED_DIR / "cancer_tcga_brca.csv")
    brca_aud = pd.read_csv(DATA_PROCESSED_DIR / "cancer_tcga_brca_diagnostics.csv")
    b_sub = brca_aud["SUBTYPE"].fillna("UNKNOWN").astype(str)
    is_basal = (b_sub == "BRCA_Basal").to_numpy()
    is_luma = (b_sub == "BRCA_LumA").to_numpy()
    brca_a = df_a[df_a["system_id"] == "cancer_tcga_brca"]

    brca_checks = []
    for ctrl in ("aneuploidy_score", "tmb_nonsynonymous", "buffa_hypoxia_score", "fraction_genome_altered", "tbl_score"):
        sub_ab = brca_a[(brca_a["control"] == ctrl) & (brca_a["grade"].isin(["A", "B"]))]
        sub_c = brca_a[(brca_a["control"] == ctrl) & (brca_a["grade"] == "C")]
        sub_use = sub_ab if len(sub_ab) else (sub_c if len(sub_c) else brca_a[brca_a["control"] == ctrl])
        med_t0 = float(sub_use["T0"].median())
        x = brca_flux[ctrl].to_numpy(dtype=float)
        hi = x >= med_t0
        lo = ~hi
        # Compare BRCA_Basal enrichment above vs below blind T0
        a11 = int((hi & is_basal).sum())
        a10 = int((hi & (~is_basal)).sum())
        a01 = int((lo & is_basal).sum())
        a00 = int((lo & (~is_basal)).sum())
        orr_b, pval_b = stats.fisher_exact([[a11, a10], [a01, a00]])
        # Compare BRCA_LumA enrichment below vs above blind T0
        l11 = int((hi & is_luma).sum())
        l10 = int((hi & (~is_luma)).sum())
        l01 = int((lo & is_luma).sum())
        l00 = int((lo & (~is_luma)).sum())
        orr_l, pval_l = stats.fisher_exact([[l11, l10], [l01, l00]])
        brca_checks.append({
            "control": ctrl,
            "n_grade_AB_targets": int(len(sub_ab)),
            "median_blind_T0": med_t0,
            "basal_rate_below_T0": round(a01 / max(1, a01 + a00), 4),
            "basal_rate_above_T0": round(a11 / max(1, a11 + a10), 4),
            "basal_odds_ratio": float(orr_b),
            "basal_fisher_p": float(pval_b),
            "luma_rate_below_T0": round(l01 / max(1, l01 + l00), 4),
            "luma_rate_above_T0": round(l11 / max(1, l11 + l10), 4),
            "luma_fisher_p": float(pval_l),
        })
    out["tcga_brca_pam50_validation"] = brca_checks
    out["tcga_brca_subtype_counts"] = b_sub.value_counts().to_dict()
    return out


def audit_surrogate_resolution_m33_vs_m99(df_c: pd.DataFrame) -> Dict[str, Any]:
    """Audit 2: Re-evaluate stratified canonical FULL pairs with M=99 IAAFT surrogates vs M=33."""
    limit_blas_threads()
    ulog = load_monolith()
    orch = ulog.MultiAgentOrchestrator(max_workers=1)

    target_systems = [
        "ising_classical_L32",
        "ising_quantum_N10",
        "cancer_wdbc_morphometry",
        "cancer_tcga_coadread",
        "null_gaussian_n80",
    ]
    rows = []
    for sid in target_systems:
        spec = SYSTEM_SPECS[sid]
        df = pd.read_csv(DATA_PROCESSED_DIR / f"{sid}.csv")
        ctrl = spec.canonical_control
        order = np.argsort(df[ctrl].to_numpy(dtype=np.float64), kind="stable")
        full_fluxes = list(spec.all_fluxes)
        sub_c = df_c[(df_c["system_id"] == sid) & (df_c["subset_id"] == "FULL") & (df_c["control"] == ctrl)]
        c_map = sub_c.set_index("target").to_dict(orient="index")

        for tgt in full_fluxes:
            if tgt == ctrl:
                continue
            ctx_cols = [c for c in full_fluxes if c != ctrl and c != tgt]
            y_s = df[tgt].to_numpy(dtype=np.float64)[order]
            X_s = np.column_stack([df[c].to_numpy(dtype=np.float64)[order] for c in ctx_cols])
            res = ulog._tg_ridge_residual(y_s, X_s)
            seed_eval = deterministic_seed(MASTER_SEED, sid, "FULL", ctrl, tgt)
            hv99 = orch.analyze(res, n_surrogates=N_SURROGATES_AUDIT, surrogate_mode="iaaft", seed=seed_eval)
            v33 = str(c_map[tgt]["verdict_tg29"])
            v99 = str(hv99.regime_signature)
            rows.append({
                "system_id": sid,
                "control": ctrl,
                "target": tgt,
                "verdict_M33": v33,
                "verdict_M99": v99,
                "agree": bool(v33 == v99),
                "p_maxT_M33": float(c_map[tgt]["tg29_p_maxT_global"]),
                "p_maxT_M99": float(hv99.p_maxT_global) if hv99.p_maxT_global is not None else float("nan"),
                "p_permEn_M33": float(c_map[tgt]["tg29_p_perm_en"]),
                "p_permEn_M99": float(hv99.results["PermutationEntropy"].p_vs_null) if hv99.results["PermutationEntropy"].p_vs_null is not None else float("nan"),
            })
    agree_rate = float(np.mean([r["agree"] for r in rows]))
    kappa = cohens_kappa([r["verdict_M33"] for r in rows], [r["verdict_M99"] for r in rows])
    return {
        "n_pairs_audited": len(rows),
        "M_baseline": N_SURROGATES_TG29,
        "M_high_res": N_SURROGATES_AUDIT,
        "exact_agreement_rate": agree_rate,
        "cohens_kappa": kappa,
        "details": rows,
    }


def audit_tie_permutation_sensitivity(n_shuffles: int = 12) -> Dict[str, Any]:
    """Audit 3: Sensitivity of TG-29 verdicts to random permutation inside control-axis tie blocks."""
    limit_blas_threads()
    ulog = load_monolith()
    orch = ulog.MultiAgentOrchestrator(max_workers=1)

    cases = [
        ("cancer_tcga_coadread", "age_at_diagnosis", "fraction_genome_altered"),
        ("cancer_tcga_coadread", "aneuploidy_score", "msi_mantis_score"),
        ("cancer_tcga_coadread", "buffa_hypoxia_score", "tbl_score"),
        ("cancer_tcga_coadread", "fraction_genome_altered", "aneuploidy_score"),
        ("cancer_tcga_coadread", "msi_mantis_score", "tmb_nonsynonymous"),
        ("cancer_wdbc_morphometry", "mean_radius", "mean_concavity"),
        ("cancer_wdbc_morphometry", "mean_fractal_dimension", "isoperimetric_quotient"),
    ]
    rows = []
    for sid, ctrl, tgt in cases:
        df = pd.read_csv(DATA_PROCESSED_DIR / f"{sid}.csv")
        spec = SYSTEM_SPECS[sid]
        full_fluxes = list(spec.all_fluxes)
        ctx_cols = [c for c in full_fluxes if c != ctrl and c != tgt]
        c_vals = df[ctrl].to_numpy(dtype=np.float64)
        uniq_ratio = float(len(np.unique(c_vals))) / float(len(c_vals))

        verdicts = []
        gaps = []
        rng = np.random.default_rng(MASTER_SEED + 777)
        for sh in range(n_shuffles):
            if sh == 0:
                order = np.argsort(c_vals, kind="stable")
            else:
                # Randomly break ties while preserving strict ascending order across distinct values
                jitter = rng.random(len(c_vals))
                order = np.lexsort((jitter, c_vals))
            y_s = df[tgt].to_numpy(dtype=np.float64)[order]
            X_s = np.column_stack([df[c].to_numpy(dtype=np.float64)[order] for c in ctx_cols])
            res = ulog._tg_ridge_residual(y_s, X_s)
            hv = orch.analyze(res, n_surrogates=N_SURROGATES_TG29, surrogate_mode="iaaft", seed=MASTER_SEED)
            verdicts.append(str(hv.regime_signature))
            gaps.append(float(hv.tension_gap))

        base_v = verdicts[0]
        match_rate = float(np.mean([v == base_v for v in verdicts[1:]]))
        rows.append({
            "system_id": sid,
            "control": ctrl,
            "target": tgt,
            "control_unique_ratio": round(uniq_ratio, 4),
            "baseline_verdict": base_v,
            "tie_shuffle_verdict_stability": round(match_rate, 4),
            "verdict_counts": pd.Series(verdicts).value_counts().to_dict(),
            "gap_std_across_tie_shuffles": round(float(np.nanstd(gaps)), 5),
        })
    return {"n_shuffles": n_shuffles, "cases": rows}


def audit_kdtree_equivalence_and_determinism() -> Dict[str, Any]:
    """Audit 4: Verify cKDTree Levina-Bickel matches monolith pdist (<1e-12) and check determinism."""
    ulog = load_monolith()
    rng = np.random.default_rng(MASTER_SEED)
    max_err = 0.0
    for n in (40, 80, 150, 300):
        x = rng.normal(0.0, 1.0, n)
        v_mono = float(ulog._tg_levina_bickel_dim(x, m=3, tau=1, k=2))
        v_fast = tg4_levina_bickel_kdtree(x, m=3, tau=1, k=2)
        max_err = max(max_err, abs(v_mono - v_fast))

    # Determinism check on MultiAgentOrchestrator
    orch = ulog.MultiAgentOrchestrator(max_workers=1)
    x_det = np.sin(np.linspace(0, 6 * np.pi, 80)) + rng.normal(0, 0.1, 80)
    hv1 = orch.analyze(x_det, n_surrogates=33, surrogate_mode="iaaft", seed=12345)
    hv2 = orch.analyze(x_det, n_surrogates=33, surrogate_mode="iaaft", seed=12345)
    det_ok = bool(
        hv1.regime_signature == hv2.regime_signature
        and abs(hv1.tension_gap - hv2.tension_gap) == 0.0
        and hv1.p_maxT_global == hv2.p_maxT_global
    )
    return {
        "kdtree_vs_monolith_pdist_max_abs_err": max_err,
        "kdtree_bit_equivalent_pass": bool(max_err < 1e-12),
        "tg29_determinism_exact_pass": det_ok,
    }


def build_reproducibility_manifest() -> Dict[str, Any]:
    """Hash every source file, dataset, and master result table into reproducibility_manifest.json."""
    import matplotlib
    import scipy
    import sklearn

    src_hashes = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
        for p in sorted((PROJECT_ROOT / "src").rglob("*.py"))
    }
    script_hashes = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
        for p in sorted((PROJECT_ROOT / "scripts").rglob("*.py"))
    }
    data_hashes = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
        for p in sorted(DATA_PROCESSED_DIR.glob("*.csv"))
    }
    table_hashes = {
        str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256_file(p)
        for p in sorted(TABLES_DIR.glob("master_*.csv"))
    }

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "master_seed": MASTER_SEED,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "upstream_files": upstream_provenance(),
        "source_code_sha256": src_hashes,
        "scripts_sha256": script_hashes,
        "datasets_sha256": data_hashes,
        "master_tables_sha256": table_hashes,
    }
    out_path = RESULTS_DIR / "reproducibility_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_full_audit() -> Dict[str, Any]:
    """Execute the entire scientific audit and persist JSON results to results/audit/."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    df_a = pd.read_csv(TABLES_DIR / "master_layerA_rotation.csv")
    df_b = pd.read_csv(TABLES_DIR / "master_layerB_mv_ablation.csv")
    df_c = pd.read_csv(TABLES_DIR / "master_layerC_contextual_grammar.csv")
    df_rem = pd.read_csv(TABLES_DIR / "master_ablation_remove_transitions.csv")
    df_add_ctx = pd.read_csv(TABLES_DIR / "master_ablation_add_context_transitions.csv")
    df_add_unl = pd.read_csv(TABLES_DIR / "master_ablation_add_role_unlocks.csv")

    t0 = time.time()
    audit = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "H1_critical_recovery": audit_h1_critical_recovery(df_a, df_b),
        "H2_directional_asymmetry": audit_h2_directional_asymmetry(df_a, df_c),
        "H3_remove_ablation": audit_h3_remove_ablation(df_rem),
        "H4_add_uncommon": audit_h4_add_uncommon(df_a, df_add_ctx, df_add_unl),
        "H5_cross_domain_and_engines": audit_h5_cross_domain_and_engines(df_a, df_c),
        "H6_clinical_ground_truth": audit_h6_clinical_ground_truth(df_a),
        "audit_surrogate_M33_vs_M99": audit_surrogate_resolution_m33_vs_m99(df_c),
        "audit_tie_permutation": audit_tie_permutation_sensitivity(n_shuffles=12),
        "audit_math_and_determinism": audit_kdtree_equivalence_and_determinism(),
    }
    audit["runtime_s"] = round(time.time() - t0, 2)

    out_json = AUDIT_DIR / "scientific_audit_summary.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    build_reproducibility_manifest()
    return audit
