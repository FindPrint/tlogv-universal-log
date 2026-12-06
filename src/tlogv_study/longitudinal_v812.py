"""UNIVERSAL_LOG v8.12.0 Comparative Validation & Real Longitudinal Multivariate Benchmark.

Executes:
1. Comparative v8.11.3 vs v8.12.0 validation audit (verifying all 6 fixes quantitatively:
   L=64 multivariate recovery, cKDTree speedup & bit-exactness, Theorem 2 folding
   sensitivity/specificity, true control re-sorting, crc32 determinism, 29/29 active agents).
2. Exhaustive real longitudinal multivariate benchmark across 4 systems (n=140..180,
   8 fluxes = 5 standard + 3 uncommon per system) using UNIVERSAL_LOG v8.12.0:
   - Layer A: All 56 rotated (control, target) pairs via universal_log.analyze()
   - Layer B: All 8 rotated control axes x 13 bidirectional ablation subsets via
     scan_multivariate_channels(variance_floor_ratio=0.10)
   - Layer C: Confirmatory M=199 IAAFT Contextual Tension Grammar across all 56
     rotated pairs (with inter-pair BH-FDR q_bh_maxT & Theorem 2 folding flag)
     plus canonical-axis bidirectional Add/Remove ablations
   - Zero-leakage external ground-truth alignment (EEG withheld eye_state,
     USA Epi calendar dates, Earth-system calendar years, AR(1) H0 specificity).
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import universal_log
from .config import AUDIT_DIR as RESULTS_AUDIT_DIR, DATA_PROCESSED_DIR, TABLES_DIR as RESULTS_TABLES_DIR
from .data_longitudinal import LONGITUDINAL_SPECS
from .monolith_bridge import load_monolith

ROOT = Path(__file__).resolve().parents[2]


def _limit_threads_env() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def run_v812_comparative_validation() -> Dict[str, Any]:
    """Quantitatively benchmark v8.12.0 against frozen upstream v8.11.3 across all 6 fixes."""
    v8113 = load_monolith()  # frozen v8.11.3
    out: Dict[str, Any] = {
        "v8113_version": str(v8113.VERSION),
        "v8120_version": str(universal_log.VERSION),
    }

    # 1. Ising L=64 multivariate scan recovery (Fix #5a: empirical-Bayes variance floor)
    df64 = pd.read_csv(DATA_PROCESSED_DIR / "ising_classical_L64.csv")
    x64 = df64["temperature"].to_numpy(dtype=float)
    fl64 = {c: df64[c].to_numpy(dtype=float) for c in df64.columns if c != "temperature"}
    mv_old = v8113.scan_multivariate_channels(x64, fl64, window=8, min_group=4, n_perm=100, n_surrogates=100, seed=42)
    mv_new = universal_log.scan_multivariate_channels(x64, fl64, window=8, min_group=4, n_perm=100, n_surrogates=100, seed=42)
    tc_onsager = 2.0 / math.log(1.0 + math.sqrt(2.0))
    out["fix5a_ising_L64_multivariate"] = {
        "onsager_Tc": tc_onsager,
        "v8113_idx": int(mv_old["idx"]),
        "v8113_T0": float(mv_old["control_value"]),
        "v8113_abs_err": abs(float(mv_old["control_value"]) - tc_onsager),
        "v8113_verdict": str(mv_old["verdict"]),
        "v8120_idx": int(mv_new["idx"]),
        "v8120_T0": float(mv_new["control_value"]),
        "v8120_abs_err": abs(float(mv_new["control_value"]) - tc_onsager),
        "v8120_verdict": str(mv_new["verdict"]),
        "v8120_variance_floor_ratio": float(mv_new["variance_floor_ratio"]),
    }

    # 2. cKDTree vs O(n^2) pdist timing and exactness on TCGA-BRCA (n=976) (Fix #3)
    brca = pd.read_csv(DATA_PROCESSED_DIR / "cancer_tcga_brca.csv")
    sig_brca = brca["buffa_hypoxia_score"].to_numpy(dtype=float)
    t0 = time.perf_counter()
    d_old = float(v8113._tg_levina_bickel_dim(sig_brca))
    dt_old = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    d_new = float(universal_log._tg_levina_bickel_dim(sig_brca))
    dt_new = (time.perf_counter() - t1) * 1000.0
    out["fix3_ckdtree_levina_bickel_brca_n976"] = {
        "n_points": int(len(sig_brca)),
        "v8113_value": d_old,
        "v8120_value": d_new,
        "max_abs_diff": abs(d_old - d_new),
        "v8113_ms": round(dt_old, 3),
        "v8120_ms": round(dt_new, 3),
        "speedup_x": round(dt_old / max(dt_new, 1e-6), 2),
    }

    # 3. Theorem 2 Branch-Folding risk diagnostic audit on physical unimodal vs monotone axes (Fix #5b)
    tfim12 = pd.read_csv(DATA_PROCESSED_DIR / "ising_quantum_N12.csv")
    folding_audit = {}
    for label, arr in [
        ("ising64_temperature_monotone", df64["temperature"].to_numpy(dtype=float)),
        ("ising64_susceptibility_unimodal", df64["susceptibility"].to_numpy(dtype=float)),
        ("ising64_heat_capacity_unimodal", df64["heat_capacity"].to_numpy(dtype=float)),
        ("tfim12_transverse_field_monotone", tfim12["transverse_field"].to_numpy(dtype=float)),
        ("tfim12_fidelity_susc_unimodal", tfim12["fidelity_susceptibility"].to_numpy(dtype=float)),
        ("tfim12_concurrence_unimodal", tfim12["concurrence_nn"].to_numpy(dtype=float)),
    ]:
        fd = universal_log.detect_control_folding_risk(arr)
        folding_audit[label] = {
            "folding_risk": bool(fd["folding_risk"]),
            "risk_level": str(fd["risk_level"]),
            "spearman_vs_input_order": round(float(fd["spearman_vs_input_order"]), 4),
            "raw_lag1_autocorr": round(float(fd["raw_lag1_autocorr"]), 4),
            "interior_peak_prominence": round(float(fd["interior_peak_prominence"]), 4),
            "predicted_fold_boundary_c_star": fd["predicted_fold_boundary_c_star"],
        }
    out["fix5b_theorem2_folding_diagnostic"] = folding_audit

    # 4. Static-copy bug check on Ising L=64 (Fix #1 + Fix #4)
    tg_old = v8113.run_contextual_tension_grammar(df64, control="temperature", seed=42, n_surrogates=33)
    tg_new = universal_log.run_contextual_tension_grammar(
        df64, control="temperature", seed=42, n_surrogates=33, tie_consensus_b=0
    )
    pr_old = tg_old["pair_rotations"]
    pr_new = tg_new["pair_rotations"]
    merged = pr_old.merge(pr_new, on=["control", "target"], suffixes=("_v8113", "_v8120"))
    n_diff = int((merged["pair_verdict_v8113"] != merged["pair_verdict_v8120"]).sum())
    out["fix1_fix4_ising_L64_tension_grammar"] = {
        "v8113_n_pair_rotations": int(len(pr_old)),
        "v8120_n_pair_rotations": int(len(pr_new)),
        "v8113_includes_control_as_target": bool("temperature" in set(pr_old["target"])),
        "v8120_includes_control_as_target": bool("temperature" in set(pr_new["target"])),
        "overlapping_pairs_compared": int(len(merged)),
        "verdict_disagreements_due_to_v8113_static_bug": n_diff,
        "verdict_disagreement_rate": round(n_diff / max(len(merged), 1), 4),
        "v8120_confirmatory_maxT_sig_pairs": int(pr_new["maxT_significant"].sum()),
    }

    # 5. Active agents & describe_limits honesty (Fix #6b)
    limits_txt = universal_log.describe_limits()
    out["fix6b_active_agents_and_limits"] = {
        "n_estimators_registered": int(len(universal_log.ESTIMATORS)),
        "danco_finite_on_brca": bool(math.isfinite(float(universal_log.apply_estimators(sig_brca[:120])["Danco"]))),
        "describe_limits_reports_0_stubs": bool("all 29 active, 0 stubs" in limits_txt),
    }

    RESULTS_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_AUDIT_DIR / "v812_comparative_validation.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def _build_ablation_subsets(standard: List[str], uncommon: List[str]) -> List[Tuple[str, str, List[str]]]:
    """Return the exact 13 bidirectional ablation subsets (FULL, STD_BASELINE, 3 ADD, 8 REMOVE)."""
    full = list(standard) + list(uncommon)
    subsets: List[Tuple[str, str, List[str]]] = [
        ("FULL", "baseline_full", full),
        ("STD_BASELINE", "standard_only", list(standard)),
    ]
    for u in uncommon:
        subsets.append((f"ADD_{u}", "add_uncommon", list(standard) + [u]))
    for f in full:
        subsets.append((f"REMOVE_{f}", "remove_one", [c for c in full if c != f]))
    return subsets


def _run_layer_a_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    _limit_threads_env()
    df = pd.read_csv(task["csv_path"])
    ctrl = task["control"]
    tgt = task["target"]
    sys_name = task["system"]
    cfg = universal_log.UniversalConfig(
        mode="fast",
        seed=int(task["seed"]),
        verbose=False,
        run_multi_regime=True,
    )
    tmp_out = Path(task["tmp_dir"]) / f"{sys_name}__{ctrl}__{tgt}"
    res = universal_log.analyze(df, control=ctrl, target=tgt, config=cfg, output_dir=tmp_out)
    scan = res.get("scan", {})
    grade_info = res.get("grade", {})
    falsif = res.get("falsification", {})
    ar_info = falsif.get("ar_surrogate", {})
    mr = res.get("multi_regime", {})
    fold = res.get("control_folding_diagnostic", {})
    tie = res.get("tie_order_diagnostic", {})
    return {
        "system": sys_name,
        "domain": task["domain"],
        "control": ctrl,
        "target": tgt,
        "is_canonical_control": bool(ctrl == task["canonical_control"]),
        "control_is_uncommon": bool(ctrl in task["uncommon"]),
        "target_is_uncommon": bool(tgt in task["uncommon"]),
        "n": int(len(df)),
        "grade": str(grade_info.get("grade", "D")),
        "detector": str(scan.get("detector", "none")),
        "idx": scan.get("idx"),
        "T0": scan.get("control_value"),
        "cohen_d": scan.get("cohen_d"),
        "p_adj": scan.get("p_channel_adjusted"),
        "ar_p_surr": ar_info.get("p_value"),
        "ar_model": ar_info.get("model"),
        "multi_regime_verdict": str(mr.get("verdict", "")),
        "multi_regime_n_breaks": int(mr.get("n_breaks", 0)),
        "multi_regime_breaks_ctrl": json.dumps(
            [float(bp.get("control_value")) for bp in mr.get("breakpoints", []) if bp.get("control_value") is not None]
        ),
        "folding_risk": bool(fold.get("folding_risk", False)),
        "folding_level": str(fold.get("risk_level", "low")),
        "folding_c_star": fold.get("predicted_fold_boundary_c_star"),
        "t0_near_fold_boundary": fold.get("t0_near_fold_boundary"),
        "control_unique_ratio": float(tie.get("control_unique_ratio", float("nan"))),
        "tie_order_risk": bool(tie.get("tie_order_risk", False)),
    }


def _run_layer_b_system(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    _limit_threads_env()
    sys_name = task["system"]
    spec = LONGITUDINAL_SPECS[sys_name]
    df = pd.read_csv(task["csv_path"])
    n = len(df)
    w = max(8, n // 10)
    subsets = _build_ablation_subsets(spec["standard"], spec["uncommon"])
    rows: List[Dict[str, Any]] = []
    for sub_id, sub_kind, cols in subsets:
        for ctrl in cols:
            order = np.argsort(df[ctrl].to_numpy(dtype=float), kind="stable")
            x_sorted = df[ctrl].to_numpy(dtype=float)[order]
            fl_sorted = {c: df[c].to_numpy(dtype=float)[order] for c in cols if c != ctrl}
            mv = universal_log.scan_multivariate_channels(
                x_sorted,
                fl_sorted,
                window=w,
                min_group=4,
                n_perm=150,
                n_surrogates=150,
                seed=universal_log._tg_stable_seed(42, "MV", sys_name, sub_id, ctrl),
                variance_floor_ratio=0.10,
            )
            fold = universal_log.detect_control_folding_risk(
                df[ctrl].to_numpy(dtype=float),
                row_ids_sorted=order,
                detected_t0=mv.get("control_value"),
            )
            rows.append({
                "system": sys_name,
                "domain": spec["domain"],
                "subset_id": sub_id,
                "subset_kind": sub_kind,
                "n_fluxes_in_subset": len(cols),
                "control": ctrl,
                "is_canonical_control": bool(ctrl == spec["control"]),
                "control_is_uncommon": bool(ctrl in spec["uncommon"]),
                "status": str(mv.get("status", "")),
                "verdict": str(mv.get("verdict", "")),
                "idx": mv.get("idx"),
                "T0": mv.get("control_value"),
                "composite_effect": mv.get("composite_effect"),
                "p_perm": mv.get("p_permutation_scan_corrected"),
                "p_surr": mv.get("p_multivariate_surrogate"),
                "folding_risk": bool(fold["folding_risk"]),
                "folding_level": str(fold["risk_level"]),
            })
    return rows


def _run_layer_c_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    _limit_threads_env()
    df = pd.read_csv(task["csv_path"])
    ctrl = task["control"]
    tgt = task["target"]
    ctx_cols = list(task["context_cols"])
    n_surr = int(task["n_surrogates"])
    alpha = float(task["alpha"])
    seed = int(task["seed"])

    c_raw = df[ctrl].to_numpy(dtype=float)
    order = np.argsort(c_raw, kind="stable")
    y_sorted = df[tgt].to_numpy(dtype=float)[order]
    ctx_sorted = (
        np.column_stack([df[c].to_numpy(dtype=float)[order] for c in ctx_cols])
        if ctx_cols else np.zeros((len(y_sorted), 0))
    )
    res_vec = universal_log._tg_ridge_residual(y_sorted, ctx_sorted)
    orch = universal_log.MultiAgentOrchestrator(max_workers=1)
    hv = orch.analyze(
        res_vec,
        n_surrogates=n_surr,
        surrogate_mode="iaaft",
        seed=seed,
        alpha=alpha,
    )
    fold = universal_log.detect_control_folding_risk(c_raw, row_ids_sorted=order)
    u_ratio = float(len(np.unique(c_raw))) / float(max(len(c_raw), 1))
    p_mt = hv.p_maxT_global
    conf_v = (
        "CONFIRMED_MAXT_NONLINEAR"
        if (p_mt is not None and math.isfinite(float(p_mt)) and float(p_mt) <= alpha)
        else "NULL_COMPATIBLE_MAXT"
    )
    return {
        "system": task["system"],
        "domain": task["domain"],
        "subset_id": task["subset_id"],
        "subset_kind": task["subset_kind"],
        "control": ctrl,
        "target": tgt,
        "is_canonical_control": bool(ctrl == task["canonical_control"]),
        "control_is_uncommon": bool(ctrl in task["uncommon"]),
        "target_is_uncommon": bool(tgt in task["uncommon"]),
        "n_context": len(ctx_cols),
        "n_surrogates": n_surr,
        "dsat": hv.d_sat,
        "dcrit": hv.d_crit,
        "ddiv": hv.d_div,
        "dnull": hv.d_null_score,
        "tension_gap": hv.tension_gap,
        "regime_signature": str(hv.regime_signature),
        "p_maxT_global": p_mt,
        "maxT_driver_agent": hv.maxT_driver_agent,
        "confirmatory_verdict": conf_v,
        "maxT_significant": bool(conf_v == "CONFIRMED_MAXT_NONLINEAR"),
        "control_unique_ratio": u_ratio,
        "tie_order_risk": bool(u_ratio < 0.60),
        "folding_risk": bool(fold["folding_risk"]),
        "folding_level": str(fold["risk_level"]),
    }


def _external_ground_truth_audit(df_a: pd.DataFrame, df_b: pd.DataFrame, df_c_full: pd.DataFrame) -> Dict[str, Any]:
    """Zero-leakage post-hoc external alignment on all 4 longitudinal systems."""
    out: Dict[str, Any] = {}

    # 1. EEG blind alignment with withheld eye_closed_majority transitions
    eeg_diag = pd.read_csv(DATA_PROCESSED_DIR / "longitudinal_eeg_neurophysiology_diagnostics.csv")
    eye = eeg_diag["eye_closed_majority"].to_numpy(dtype=int)
    t_sec = eeg_diag["time_sec"].to_numpy(dtype=float)
    true_transitions_idx = np.where(np.diff(eye) != 0)[0] + 1
    true_transitions_sec = [round(float(t_sec[i]), 2) for i in true_transitions_idx]
    eeg_canon_a = df_a[(df_a["system"] == "longitudinal_eeg_neurophysiology") & (df_a["is_canonical_control"])]
    eeg_ab = eeg_canon_a[eeg_canon_a["grade"].isin(["A", "B"])]
    t0_dists = []
    for _, r in eeg_ab.iterrows():
        if pd.notna(r["T0"]) and true_transitions_sec:
            d_min = min(abs(float(r["T0"]) - tt) for tt in true_transitions_sec)
            t0_dists.append({"target": r["target"], "grade": r["grade"], "T0_sec": round(float(r["T0"]), 2), "dist_to_nearest_eye_transition_sec": round(d_min, 2)})
    eeg_mv = df_b[(df_b["system"] == "longitudinal_eeg_neurophysiology") & (df_b["subset_id"] == "FULL") & (df_b["is_canonical_control"])]
    eeg_mv_row = eeg_mv.iloc[0].to_dict() if len(eeg_mv) else {}
    mv_t0 = eeg_mv_row.get("T0")
    mv_dist = min(abs(float(mv_t0) - tt) for tt in true_transitions_sec) if (mv_t0 is not None and math.isfinite(float(mv_t0)) and true_transitions_sec) else None
    out["longitudinal_eeg_neurophysiology"] = {
        "n_true_eye_state_transitions": int(len(true_transitions_sec)),
        "true_eye_transitions_sec": true_transitions_sec,
        "canonical_grade_AB_count": int(len(eeg_ab)),
        "canonical_grade_AB_alignment": t0_dists,
        "canonical_mv_full_verdict": eeg_mv_row.get("verdict"),
        "canonical_mv_full_T0_sec": round(float(mv_t0), 2) if mv_t0 is not None and math.isfinite(float(mv_t0)) else None,
        "canonical_mv_dist_to_eye_transition_sec": round(float(mv_dist), 2) if mv_dist is not None else None,
    }

    # 2. USA Epi clinical surveillance alignment with historical calendar dates (withheld)
    epi_diag = pd.read_csv(DATA_PROCESSED_DIR / "longitudinal_epi_icu_usa_diagnostics.csv")
    wk_map = dict(zip(epi_diag["week_index"].astype(int), epi_diag["week_start"]))
    epi_canon_a = df_a[(df_a["system"] == "longitudinal_epi_icu_usa") & (df_a["is_canonical_control"])]
    epi_ab = epi_canon_a[epi_canon_a["grade"].isin(["A", "B"])]
    epi_dates = []
    for _, r in epi_ab.iterrows():
        wk_i = int(round(float(r["T0"]))) if pd.notna(r["T0"]) else None
        epi_dates.append({
            "target": r["target"],
            "grade": r["grade"],
            "detector": r["detector"],
            "T0_week_index": wk_i,
            "calendar_week_start": wk_map.get(wk_i, "unknown"),
            "cohen_d": round(float(r["cohen_d"]), 3) if pd.notna(r["cohen_d"]) else None,
        })
    epi_mv = df_b[(df_b["system"] == "longitudinal_epi_icu_usa") & (df_b["subset_id"] == "FULL") & (df_b["is_canonical_control"])]
    epi_mv_row = epi_mv.iloc[0].to_dict() if len(epi_mv) else {}
    mv_wk = int(round(float(epi_mv_row["T0"]))) if (epi_mv_row.get("T0") is not None and math.isfinite(float(epi_mv_row["T0"]))) else None
    out["longitudinal_epi_icu_usa"] = {
        "date_span": [str(epi_diag["week_start"].iloc[0]), str(epi_diag["week_start"].iloc[-1])],
        "canonical_grade_AB_count": int(len(epi_ab)),
        "canonical_grade_AB_calendar_alignment": epi_dates,
        "canonical_mv_full_verdict": epi_mv_row.get("verdict"),
        "canonical_mv_full_T0_week": mv_wk,
        "canonical_mv_full_calendar_date": wk_map.get(mv_wk, "unknown") if mv_wk is not None else None,
    }

    # 3. Earth-system climate-solar-ENSO alignment
    cl_canon_a = df_a[(df_a["system"] == "longitudinal_climate_earth_system") & (df_a["is_canonical_control"])]
    cl_ab = cl_canon_a[cl_canon_a["grade"].isin(["A", "B"])]
    cl_mv = df_b[(df_b["system"] == "longitudinal_climate_earth_system") & (df_b["subset_id"] == "FULL") & (df_b["is_canonical_control"])]
    cl_mv_row = cl_mv.iloc[0].to_dict() if len(cl_mv) else {}
    out["longitudinal_climate_earth_system"] = {
        "canonical_grade_AB_count": int(len(cl_ab)),
        "canonical_grade_AB_years": [
            {"target": r["target"], "grade": r["grade"], "detector": r["detector"], "T0_year": round(float(r["T0"]), 2)}
            for _, r in cl_ab.iterrows()
        ],
        "canonical_mv_full_verdict": cl_mv_row.get("verdict"),
        "canonical_mv_full_T0_year": round(float(cl_mv_row["T0"]), 2) if cl_mv_row.get("T0") is not None and math.isfinite(float(cl_mv_row["T0"])) else None,
    }

    # 4. Matched autocorrelated AR(1) H0 negative control specificity
    h0_a = df_a[df_a["system"] == "longitudinal_null_ar1_n150"]
    h0_b = df_b[df_b["system"] == "longitudinal_null_ar1_n150"]
    h0_c = df_c_full[df_c_full["system"] == "longitudinal_null_ar1_n150"]
    out["longitudinal_null_ar1_n150"] = {
        "layerA_n_pairs": int(len(h0_a)),
        "layerA_grade_AB_count": int(h0_a["grade"].isin(["A", "B"]).sum()),
        "layerA_grade_AB_rate": round(float(h0_a["grade"].isin(["A", "B"]).mean()), 4),
        "layerB_n_runs": int(len(h0_b)),
        "layerB_mv_confirmed_count": int((h0_b["verdict"] == "multivariate_break_confirmed").sum()),
        "layerB_mv_confirmed_rate": round(float((h0_b["verdict"] == "multivariate_break_confirmed").mean()), 4),
        "layerC_full_n_pairs": int(len(h0_c)),
        "layerC_maxT_sig_count": int(h0_c["maxT_significant"].sum()),
        "layerC_maxT_sig_rate": round(float(h0_c["maxT_significant"].mean()), 4),
        "layerC_bh_fdr_05_count": int(h0_c["bh_fdr_significant_05"].sum()),
    }
    return out


def run_longitudinal_benchmark_v812(
    n_surrogates: int = 199,
    n_surrogates_ablation: int = 99,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Execute complete 3-layer real longitudinal benchmark on UNIVERSAL_LOG v8.12.0."""
    _limit_threads_env()
    t0 = time.perf_counter()
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / "results" / "_tmp_longitudinal_v812"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # --- Layer A tasks (4 systems x 56 rotated pairs = 224 runs) ---
    tasks_a: List[Dict[str, Any]] = []
    for sys_name, spec in LONGITUDINAL_SPECS.items():
        cols = spec["standard"] + spec["uncommon"]
        csv_path = str(DATA_PROCESSED_DIR / f"{sys_name}.csv")
        for ctrl in cols:
            for tgt in cols:
                if ctrl == tgt:
                    continue
                tasks_a.append({
                    "system": sys_name,
                    "domain": spec["domain"],
                    "canonical_control": spec["control"],
                    "uncommon": spec["uncommon"],
                    "control": ctrl,
                    "target": tgt,
                    "csv_path": csv_path,
                    "tmp_dir": str(tmp_dir),
                    "seed": universal_log._tg_stable_seed(42, "LA", sys_name, ctrl, tgt),
                })

    print(f"[LONG-V812] Running Layer A ({len(tasks_a)} rotated analyze() calls, workers={max_workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows_a = list(ex.map(_run_layer_a_pair, tasks_a))
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(RESULTS_TABLES_DIR / "longitudinal_v812_layerA_rotation.csv", index=False)
    print(f"[LONG-V812] Layer A complete ({len(df_a)} rows, {time.perf_counter()-t0:.1f}s).", flush=True)

    # --- Layer B tasks (4 systems x 13 ablation subsets x rotated controls = 384 runs) ---
    tasks_b = [
        {"system": s, "csv_path": str(DATA_PROCESSED_DIR / f"{s}.csv")}
        for s in LONGITUDINAL_SPECS
    ]
    print(f"[LONG-V812] Running Layer B (4 systems x 13 subsets x rotated controls, workers={max_workers})...", flush=True)
    t_b = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        nested_b = list(ex.map(_run_layer_b_system, tasks_b))
    rows_b = [r for sub in nested_b for r in sub]
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(RESULTS_TABLES_DIR / "longitudinal_v812_layerB_multivariate_ablation.csv", index=False)
    print(f"[LONG-V812] Layer B complete ({len(df_b)} rows, {time.perf_counter()-t_b:.1f}s).", flush=True)

    # --- Layer C tasks (M=199 IAAFT):
    #     (1) FULL all 56 rotated pairs per system (224 pairs)
    #     (2) Canonical-axis bidirectional ablation (STD_BASELINE + 3 ADD + 7 REMOVE_ctx per target)
    tasks_c: List[Dict[str, Any]] = []
    for sys_name, spec in LONGITUDINAL_SPECS.items():
        cols = spec["standard"] + spec["uncommon"]
        canon = spec["control"]
        csv_path = str(DATA_PROCESSED_DIR / f"{sys_name}.csv")
        # (1) All 56 rotated pairs under FULL context
        for ctrl in cols:
            for tgt in cols:
                if ctrl == tgt:
                    continue
                ctx = [c for c in cols if c != ctrl and c != tgt]
                tasks_c.append({
                    "system": sys_name,
                    "domain": spec["domain"],
                    "canonical_control": canon,
                    "uncommon": spec["uncommon"],
                    "subset_id": "FULL",
                    "subset_kind": "full_rotation",
                    "control": ctrl,
                    "target": tgt,
                    "context_cols": ctx,
                    "csv_path": csv_path,
                    "n_surrogates": int(n_surrogates),
                    "alpha": 0.03,
                    "seed": universal_log._tg_stable_seed(42, "LC_FULL", sys_name, ctrl, tgt),
                })
        # (2) Canonical control axis bidirectional Add/Remove ablations across all non-control targets
        for sub_id, sub_kind, sub_cols in _build_ablation_subsets(spec["standard"], spec["uncommon"]):
            if sub_id == "FULL" or canon not in sub_cols:
                continue
            for tgt in sub_cols:
                if tgt == canon:
                    continue
                ctx = [c for c in sub_cols if c != canon and c != tgt]
                tasks_c.append({
                    "system": sys_name,
                    "domain": spec["domain"],
                    "canonical_control": canon,
                    "uncommon": spec["uncommon"],
                    "subset_id": sub_id,
                    "subset_kind": sub_kind,
                    "control": canon,
                    "target": tgt,
                    "context_cols": ctx,
                    "csv_path": csv_path,
                    "n_surrogates": int(n_surrogates_ablation),
                    "alpha": 0.03,
                    "seed": universal_log._tg_stable_seed(42, f"LC_{sub_id}", sys_name, canon, tgt),
                })

    print(
        f"[LONG-V812] Running Layer C (FULL M={n_surrogates}, Ablation M={n_surrogates_ablation} IAAFT; "
        f"{len(tasks_c)} runs across 4 systems, workers={max_workers})...",
        flush=True,
    )
    t_c = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows_c = list(ex.map(_run_layer_c_pair, tasks_c))
    df_c = pd.DataFrame(rows_c)

    # Compute inter-pair BH-FDR per system on FULL 56 rotated pairs (exact Theorem 1 calibration!)
    from universal_log.tension_grammar import _tg_bh_adjust

    df_c["q_bh_maxT"] = np.nan
    df_c["bh_fdr_significant_05"] = False
    for sys_name in LONGITUDINAL_SPECS:
        mask = (df_c["system"] == sys_name) & (df_c["subset_id"] == "FULL")
        qs = _tg_bh_adjust(df_c.loc[mask, "p_maxT_global"].tolist())
        df_c.loc[mask, "q_bh_maxT"] = qs
        df_c.loc[mask, "bh_fdr_significant_05"] = np.asarray(qs, dtype=float) <= 0.05

    df_c.to_csv(RESULTS_TABLES_DIR / "longitudinal_v812_layerC_maxT_M199.csv", index=False)
    print(f"[LONG-V812] Layer C complete ({len(df_c)} rows, {time.perf_counter()-t_c:.1f}s).", flush=True)

    # --- Summarize per-system metrics + ablation flip rates + external alignment ---
    df_c_full = df_c[df_c["subset_id"] == "FULL"].copy()
    per_system_summary: Dict[str, Any] = {}
    for sys_name, spec in LONGITUDINAL_SPECS.items():
        sa = df_a[df_a["system"] == sys_name]
        sb = df_b[df_b["system"] == sys_name]
        sc_full = df_c_full[df_c_full["system"] == sys_name]
        sc_canon_full = sc_full[sc_full["is_canonical_control"]].set_index("target")
        sc_rem = df_c[(df_c["system"] == sys_name) & (df_c["subset_kind"] == "remove_one")]
        rem_flips = 0
        rem_total = 0
        for _, r in sc_rem.iterrows():
            if r["target"] in sc_canon_full.index:
                rem_total += 1
                if bool(r["maxT_significant"]) != bool(sc_canon_full.loc[r["target"], "maxT_significant"]):
                    rem_flips += 1
        sc_std = df_c[(df_c["system"] == sys_name) & (df_c["subset_id"] == "STD_BASELINE")].set_index("target")
        sc_add = df_c[(df_c["system"] == sys_name) & (df_c["subset_kind"] == "add_uncommon")]
        add_flips = 0
        add_total = 0
        add_unlocks_sig = 0
        for _, r in sc_add.iterrows():
            if r["target"] in sc_std.index:
                add_total += 1
                if bool(r["maxT_significant"]) != bool(sc_std.loc[r["target"], "maxT_significant"]):
                    add_flips += 1
            elif bool(r["maxT_significant"]):
                add_unlocks_sig += 1

        # Layer B canonical FULL vs STD_BASELINE
        sb_full_c = sb[(sb["subset_id"] == "FULL") & (sb["is_canonical_control"])]
        sb_std_c = sb[(sb["subset_id"] == "STD_BASELINE") & (sb["is_canonical_control"])]
        per_system_summary[sys_name] = {
            "domain": spec["domain"],
            "n_rows": int(sa["n"].iloc[0]),
            "layerA_n_pairs": int(len(sa)),
            "layerA_grade_A": int((sa["grade"] == "A").sum()),
            "layerA_grade_B": int((sa["grade"] == "B").sum()),
            "layerA_grade_AB_rate": round(float(sa["grade"].isin(["A", "B"]).mean()), 4),
            "layerA_folding_flagged_pairs": int(sa["folding_risk"].sum()),
            "layerA_canonical_grade_AB": int(sa[sa["is_canonical_control"]]["grade"].isin(["A", "B"]).sum()),
            "layerB_n_runs": int(len(sb)),
            "layerB_mv_confirmed_count": int((sb["verdict"] == "multivariate_break_confirmed").sum()),
            "layerB_mv_confirmed_rate": round(float((sb["verdict"] == "multivariate_break_confirmed").mean()), 4),
            "layerB_canonical_FULL_verdict": str(sb_full_c["verdict"].iloc[0]) if len(sb_full_c) else None,
            "layerB_canonical_FULL_T0": float(sb_full_c["T0"].iloc[0]) if len(sb_full_c) else None,
            "layerB_canonical_STD_verdict": str(sb_std_c["verdict"].iloc[0]) if len(sb_std_c) else None,
            "layerC_full_n_pairs": int(len(sc_full)),
            "layerC_maxT_sig_count": int(sc_full["maxT_significant"].sum()),
            "layerC_maxT_sig_rate": round(float(sc_full["maxT_significant"].mean()), 4),
            "layerC_bh_fdr_05_count": int(sc_full["bh_fdr_significant_05"].sum()),
            "layerC_bh_fdr_05_rate": round(float(sc_full["bh_fdr_significant_05"].mean()), 4),
            "layerC_min_q_bh": float(sc_full["q_bh_maxT"].min()) if len(sc_full) else float("nan"),
            "layerC_canonical_remove_flip_rate": round(rem_flips / max(rem_total, 1), 4),
            "layerC_canonical_remove_flips": f"{rem_flips}/{rem_total}",
            "layerC_canonical_add_context_flip_rate": round(add_flips / max(add_total, 1), 4),
            "layerC_canonical_add_uncommon_unlocks_sig": int(add_unlocks_sig),
        }

    ext_audit = _external_ground_truth_audit(df_a, df_b, df_c_full)
    summary = {
        "version": str(universal_log.VERSION),
        "n_surrogates_iaaft_full": int(n_surrogates),
        "n_surrogates_iaaft_ablation": int(n_surrogates_ablation),
        "alpha_fwer_intra_pair": 0.03,
        "fdr_inter_pair": 0.05,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "per_system_summary": per_system_summary,
        "external_ground_truth_alignment": ext_audit,
    }
    (RESULTS_AUDIT_DIR / "longitudinal_v812_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    # Clean temporary analyze() per-pair output artifacts so workspace stays spotless
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return summary
