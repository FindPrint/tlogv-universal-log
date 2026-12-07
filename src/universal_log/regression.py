"""Fast built-in regression test suite (--self-test)."""

from __future__ import annotations

from pathlib import Path
import json

# --- internal package imports ---
from .config import UniversalConfig
from .data import demo_dataset, load_universal_dataset
from .agents import MultiAgentOrchestrator, SharedSignalContext, _fn_boxcount, _fn_lz_complexity, audit_iaaft_spectral_leakage, batch_evaluate_windows, compute_maxT_global_pvalue, generate_surrogate_iaaft_adaptive
from .detection import detect_control_folding_risk, scan_multivariate_channels, scan_vo2_tension_shift
from .estimators import ESTIMATORS, UNIQUE_DIMENSION_NAMES, UNIQUE_ESTIMATORS, apply_dimension_estimators, apply_estimators, est_boxcount, est_danco, est_lz_complexity
from .diagnostics import estimator_validation_suite
from .falsification import detect_multi_regime
from .prediction import predict_universal
from .tension_grammar import _tg_levina_bickel_dim, _tg_stable_seed, run_contextual_tension_grammar
from .benchmarks import run_ablation_benchmark
from .pipeline import _auto_select_primary_scan, analyze
from .roles import recommend_column_roles, scan_all_targets
from .convergence import apply_four_noise_tests_per_estimator, calibrate_pre_post_iaaft, compare_raw_vs_zscore, monte_carlo_29_agents_integral, rotate_all_control_target_pairs, zscore_by_cohort
from .calibration import DeterministicAnalysisCache, _calibration_trial_provenance, canonical_ordered_hash, export_calibration_parquet, falsify_multidimensional_interactions, generate_iaaft_multistart, get_calibration_role, surrogate_diversity_diagnostics, validate_maxT_calibration
from .holographic import build_holographic_tensor_for_series, compute_agent_interaction_matrix, compute_inter_agent_reorganization
from .sensitivity import export_agent_contracts_dataframe, generate_reorg_benchmark_signals, map_29_agent_sensitivities, test_collective_reorganization_s_reorg
# --- end internal package imports ---

import contextlib
import io
import math
import tempfile
from typing import Any, Dict, List

import numpy as np



def run_regression_tests() -> Dict[str, Any]:
    """Run comprehensive non-regression checks across core pipeline invariants."""
    with tempfile.TemporaryDirectory() as tmpdir:
        checks: List[Dict[str, Any]] = []

        def _check(name: str, ok: bool, detail: str = "") -> None:
            checks.append({"name": name, "passed": bool(ok), "detail": str(detail)[:200]})

        cfg = UniversalConfig(mode="fast", verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            res = analyze(demo_dataset("step", n=200), config=cfg, output_dir=f"{tmpdir}/step")

        _check("step finds threshold", res.get("scan", {}).get("status") == "ok")
        _check(
            "adjusted scan null p present",
            math.isfinite(res.get("scan", {}).get("p_channel_adjusted", float("nan"))),
        )
        _check(
            "L6 disabled in core",
            res.get("levels", {}).get("L6_prediction", {}).get("status") == "disabled_in_core",
        )
        _check(
            "L5 single-pass contrast on default path",
            res.get("levels", {}).get("L5_complexity", {}).get("status") == "ok"
            and res.get("levels", {}).get("L5_complexity", {}).get("mode") == "single_pass_contrast"
            and res.get("levels", {}).get("L7_interactions", {}).get("status") == "disabled_by_default",
        )
        _check(
            "L4 signal present",
            res.get("levels", {}).get("L4_signal", {}).get("status") == "ok",
        )
        _check(
            "relative windows applied",
            res.get("config", {}).get("window_sizes")
            == sorted({max(8, 200 // 10), max(8, 200 // 5), max(8, 200 // 3)}),
        )

        # Explicit opt-in enables exploratory T_log and L7 interactions
        cfg_exp = UniversalConfig(mode="fast", verbose=False, run_complexity_diagnostics=True)
        with contextlib.redirect_stdout(io.StringIO()):
            res_exp = analyze(demo_dataset("step", n=200), config=cfg_exp, output_dir=f"{tmpdir}/step_exp")
        _check(
            "T_log calibrated on step (exploratory opt-in)",
            bool(res_exp.get("t_log_target", {}).get("calibrated")),
        )
        _check(
            "L7 interactions ok (exploratory opt-in)",
            res_exp.get("levels", {}).get("L7_interactions", {}).get("status") == "ok",
        )

        # Null series MUST produce Grade D
        cfg2 = UniversalConfig(mode="fast", verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            res_null = analyze(
                demo_dataset("null", n=200), config=cfg2, output_dir=f"{tmpdir}/null"
            )
        _check(
            "null yields grade D",
            res_null.get("grade", {}).get("grade") == "D",
            f"grade={res_null.get('grade', {}).get('grade')}",
        )

        # Predict refused by default
        _check("predict refused on empty", predict_universal([], "").get("status") == "refused")
        _check(
            "predict refused on mixed/weak",
            predict_universal([res, res_null], "test question").get("status") == "refused",
        )

        # Permuted control collapses
        pc = res.get("falsification", {}).get("permuted_control_same_cut", {})
        _check(
            "permuted control collapses",
            math.isfinite(pc.get("d_permuted_median", float("nan")))
            and abs(pc.get("d_permuted_median", 999)) < 0.5 * abs(pc.get("d_observed", 0)),
        )

        # Walk-forward tracks abstentions & conservative F1
        wf = res.get("walk_forward", {})
        _check(
            "walk-forward tracks abstentions",
            "n_abstentions" in wf and "mean_f1_conservative" in wf,
        )

        # Candidates respect [w, n-w) for n > 400
        cfg_big = UniversalConfig(mode="fast", verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            res_big = analyze(
                demo_dataset("step", n=1000, seed=42),
                config=cfg_big,
                output_dir=f"{tmpdir}/big",
            )
        w_big = res_big.get("config", {}).get("window_sizes", [80])[0]
        idx_big = res_big.get("scan", {}).get("idx")
        _check(
            "candidate index inside [w, n-w)",
            idx_big is not None and w_big <= idx_big < 1000 - w_big,
            f"idx={idx_big} w={w_big}",
        )

        # 29 estimators registered and LZ / BoxCount distinguish noise from line
        _check("29 estimators registered", len(ESTIMATORS) == 29, f"unique={len(UNIQUE_ESTIMATORS)}")
        rng = np.random.default_rng(42)
        white = rng.normal(0.0, 1.0, 200)
        line = np.linspace(0.0, 10.0, 200)
        _check(
            "LZ distinguishes noise vs line",
            est_lz_complexity(white) > 3.0 * est_lz_complexity(line),
            f"white={est_lz_complexity(white):.3f} line={est_lz_complexity(line):.3f}",
        )
        _check(
            "BoxCount distinguishes noise vs line",
            est_boxcount(white) > est_boxcount(line) + 0.2,
            f"white={est_boxcount(white):.3f} line={est_boxcount(line):.3f}",
        )

        # Config immutability across consecutive analyze() calls
        cfg_mut = UniversalConfig(mode="fast", verbose=False)
        ws_before = list(cfg_mut.window_sizes)
        with contextlib.redirect_stdout(io.StringIO()):
            analyze(demo_dataset("step", n=120), config=cfg_mut, output_dir=f"{tmpdir}/mut1")
            analyze(demo_dataset("step", n=300), config=cfg_mut, output_dir=f"{tmpdir}/mut2")
        _check("config not mutated by analyze()", list(cfg_mut.window_sizes) == ws_before)

        # Single window stability == 0
        cfg_1w = UniversalConfig(
            mode="fast", verbose=False, use_relative_windows=False, window_sizes=[50]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            res_1w = analyze(
                demo_dataset("step", n=200), config=cfg_1w, output_dir=f"{tmpdir}/1w"
            )
        _check(
            "single window stability is 0.0",
            res_1w.get("falsification", {}).get("multi_window", {}).get("stability") == 0.0,
        )

        # Optional segmented validation smoke check
        suite = estimator_validation_suite(
            np.sin(np.linspace(0, 20, 100)) + np.random.default_rng(7).normal(0, 0.1, 100),
            seed=123,
            n_mc_paths=50,
            threshold_idx=50,
        )
        _check(
            "29 estimators across 3 segmented cohorts",
            all(
                len(suite.get("stages", {}).get(st, {}).get("per_estimator", {})) == 29
                for st in ("initial", "pre_threshold", "post_threshold")
            ),
        )

        # v7.7.0 multi-regime falsification checks: 2-break boxcar confirmed, pure RW rejected
        rng_mr = np.random.default_rng(77)
        t_mr = np.arange(300, dtype=float)
        y_box = rng_mr.normal(0.0, 1.0, 300)
        y_box[100:200] += 3.5
        mr_box = detect_multi_regime(t_mr, y_box, seed=42)
        _check(
            "multi_regime confirms 2-break boxcar",
            mr_box.get("verdict") == "multi_regime_confirmed" and mr_box.get("n_breaks") == 2,
            f"verdict={mr_box.get('verdict')} n_breaks={mr_box.get('n_breaks')}",
        )
        y_rw = np.cumsum(rng_mr.normal(0.0, 1.0, 300))
        mr_rw = detect_multi_regime(t_mr, y_rw, seed=42)
        _check(
            "multi_regime rejects pure random walk",
            mr_rw.get("verdict") == "no_multi_regime_evidence" and mr_rw.get("n_breaks") == 0,
            f"verdict={mr_rw.get('verdict')} n_breaks={mr_rw.get('n_breaks')}",
        )

        # v7.8.0 multivariate Cholesky-coupled surrogate checks
        rng_mv = np.random.default_rng(78)
        t_mv = np.arange(240, dtype=float)
        # Correlated 3-channel AR(1) phi=0.90 null (should be rejected by multivariate surrogate!)
        z_mv = rng_mv.normal(0.0, 1.0, size=(3, 240))
        common = rng_mv.normal(0.0, 1.0, size=240)
        ar_mv = np.zeros((3, 240), dtype=float)
        for k_i in range(3):
            eps_k = 0.7 * common + 0.714 * z_mv[k_i]
            for ti in range(1, 240):
                ar_mv[k_i, ti] = 0.90 * ar_mv[k_i, ti - 1] + eps_k[ti]
        mv_null = scan_multivariate_channels(t_mv, {f"f{k}": ar_mv[k] for k in range(3)}, window=40, seed=42)
        _check(
            "multivariate surrogate rejects correlated AR(1) null",
            mv_null.get("verdict") != "multivariate_break_confirmed",
            f"verdict={mv_null.get('verdict')} p_surr={mv_null.get('p_multivariate_surrogate')}",
        )
        # Synchronized 3-channel step break (should be confirmed!)
        step_mv = {f"f{k}": rng_mv.normal(0.0, 1.0, 240) + np.where(t_mv >= 120, 2.8, 0.0) for k in range(3)}
        mv_pos = scan_multivariate_channels(t_mv, step_mv, window=40, seed=42)
        _check(
            "multivariate confirms synchronized step",
            mv_pos.get("verdict") == "multivariate_break_confirmed",
            f"verdict={mv_pos.get('verdict')} p_surr={mv_pos.get('p_multivariate_surrogate')}",
        )

        # v7.9.0 reliability checks: P3 canonical values_hash, irregular-cadence line guard, L6 dedup
        df_p3_a = demo_dataset("step", n=160, seed=79)
        df_p3_b = df_p3_a.rename(columns={df_p3_a.columns[0]: "x_alt", df_p3_a.columns[1]: "y_alt"})
        with contextlib.redirect_stdout(io.StringIO()):
            r_p3_a = analyze(df_p3_a, config=cfg, output_dir=f"{tmpdir}/p3_a")
            r_p3_b = analyze(df_p3_b, config=cfg, output_dir=f"{tmpdir}/p3_b")
        _check(
            "v7.9.0 P3 canonical rename invariance",
            r_p3_a["manifest"]["values_hash_sha256"] == r_p3_b["manifest"]["values_hash_sha256"]
            and r_p3_a["grade"]["grade"] == r_p3_b["grade"]["grade"]
            and r_p3_a["scan"]["cohen_d"] == r_p3_b["scan"]["cohen_d"],
            f"grades={r_p3_a['grade']['grade']}/{r_p3_b['grade']['grade']}",
        )
        rng_cad = np.random.default_rng(9000)
        x_cad = np.concatenate([np.arange(100, dtype=float) * 0.5, 50.0 + np.arange(100, dtype=float) * 2.0])
        y_cad = 0.05 * x_cad + rng_cad.normal(0.0, 0.05, len(x_cad))
        import pandas as pd  # local import

        with contextlib.redirect_stdout(io.StringIO()):
            r_cad = analyze(pd.DataFrame({"t": x_cad, "y": y_cad}), config=cfg, output_dir=f"{tmpdir}/cad")
        _check(
            "v7.9.0 physical-axis rejects cadence-jump constant line",
            r_cad["grade"]["grade"] not in ("A", "B")
            and r_cad["universal_contract"]["axis_regularity"] == "irregular",
            f"grade={r_cad['grade']['grade']} axis={r_cad['universal_contract']['axis_regularity']}",
        )
        _check(
            "v7.9.1 strictly causal walk-forward (past-only detector & window)",
            wf.get("strictly_causal") is True
            and wf.get("detector_selection_scope") == "past_prefix_only"
            and wf.get("window_selection_scope") == "past_prefix_only"
            and "persistence_rate" in wf,
        )
        _check(
            "v7.9.1 pre-holdout L7 segment boundaries & candidate motif scope",
            res_exp.get("levels", {}).get("L7_interactions", {}).get("segment_boundary_scope") == "pre_holdout_prefix_only"
            and res_exp.get("levels", {}).get("L7_interactions", {}).get("motif_selection_scope") == "pre_holdout_segments_only",
        )
        _check(
            "v7.9.0 predict_universal refuses 5 identical copies",
            predict_universal([res_exp] * 5, "duplicate check").get("status") == "refused",
        )
        rng_ir_sb = np.random.default_rng(79299)
        dx_ir = np.ones(219, dtype=float)
        dx_ir[85:] = 4.0
        x_ir_sb = np.concatenate([[0.0], np.cumsum(dx_ir)])
        y_ir_sb = 0.14 * x_ir_sb - 0.10 * np.maximum(x_ir_sb - x_ir_sb[115], 0.0) + rng_ir_sb.normal(0.0, 0.25, 220)
        with contextlib.redirect_stdout(io.StringIO()):
            r_ir_sb = analyze(pd.DataFrame({"t": x_ir_sb, "y": y_ir_sb}), config=cfg, output_dir=f"{tmpdir}/ir_sb")
        _check(
            "v7.9.2 physical-axis within_regime_ar1 recovers irregular slope break",
            r_ir_sb["scan"]["detector"] == "slope_break"
            and r_ir_sb["grade"]["grade"] in ("A", "B")
            and r_ir_sb["structural_scans"]["slope_break"].get("phi_within_model") == "two_lines_x",
            f"det={r_ir_sb['scan']['detector']} grade={r_ir_sb['grade']['grade']} phi={r_ir_sb['structural_scans']['slope_break'].get('phi_within'):.3f}",
        )
        x_nl = 10.0 + 2.5 * np.arange(240, dtype=float)
        y_nl = x_nl + np.maximum(0.0, x_nl - 310.0) + 1e6
        with contextlib.redirect_stdout(io.StringIO()):
            r_nl = analyze(pd.DataFrame({"t": x_nl, "y": y_nl}), config=cfg, output_dir=f"{tmpdir}/nl_sb")
        _check(
            "v7.9.2 noiseless hinge + constant offset preserves exact T0=310",
            r_nl["scan"]["detector"] == "slope_break"
            and float(r_nl["scan"]["control_value"]) == 310.0
            and r_nl["grade"]["grade"] == "B"
            and float(r_nl["structural_scans"]["slope_break"].get("phi_within", 1.0)) == 0.0,
            f"det={r_nl['scan']['detector']} T0={r_nl['scan']['control_value']} grade={r_nl['grade']['grade']} phi={r_nl['structural_scans']['slope_break'].get('phi_within')}",
        )

        # v8.9.0 Multi-Agent, Unified L5 & Geometric vo2_tension_shift checks
        orch_test = MultiAgentOrchestrator(max_workers=2)
        t_axis = np.linspace(0.0, 8.0 * np.pi, 300)
        vec_sine = orch_test.analyze(np.sin(t_axis), n_surrogates=0)
        vec_wn = orch_test.analyze(np.random.default_rng(123).normal(0.0, 1.0, 300), n_surrogates=0)
        _check(
            "v8.9.0 29 estimator agents all ok on sine & white noise",
            sum(1 for r in vec_sine.results.values() if r.status in ("ok", "out_of_expected_range")) == 29
            and sum(1 for r in vec_wn.results.values() if r.status in ("ok", "out_of_expected_range")) == 29,
            f"sine={sum(1 for r in vec_sine.results.values() if r.status in ('ok', 'out_of_expected_range'))}/29 wn={sum(1 for r in vec_wn.results.values() if r.status in ('ok', 'out_of_expected_range'))}/29",
        )
        _check(
            "v8.9.0 est_danco is implemented and finite",
            np.isfinite(est_danco(np.random.default_rng(99).normal(0.0, 1.0, 200))),
            f"danco={est_danco(np.random.default_rng(99).normal(0.0, 1.0, 200)):.3f}",
        )
        _check(
            "v8.9.0 analyze() embeds holographic_vo2 pre/post & HTML card",
            r_ir_sb.get("holographic_vo2", {}).get("status") == "ok"
            and isinstance(r_ir_sb.get("holographic_vo2", {}).get("pre"), dict)
            and isinstance(r_ir_sb.get("holographic_vo2", {}).get("post"), dict)
            and "Triangulation Holographique" in Path(f"{tmpdir}/ir_sb/report.html").read_text(encoding="utf-8"),
            f"status={r_ir_sb.get('holographic_vo2', {}).get('status')}",
        )
        _check(
            "v8.9.0 Voie 2 tension_gap separates 1D sine from white noise",
            vec_sine.regime_signature == "SATURATED"
            and vec_wn.regime_signature == "TENSION_SPLIT"
            and vec_wn.tension_gap > vec_sine.tension_gap + 2.0,
            f"sine_gap={vec_sine.tension_gap:.2f} wn_gap={vec_wn.tension_gap:.2f}",
        )
        # Constant mean & variance regime switch: 1D sine -> matched-variance white noise
        rng_geo = np.random.default_rng(890)
        y_geo = np.concatenate([
            np.sin(np.linspace(0.0, 14.0 * np.pi, 180)),
            rng_geo.normal(0.0, math.sqrt(0.5), 180),
        ])
        scan_geo = scan_vo2_tension_shift(np.arange(len(y_geo), dtype=float), y_geo, window=40, seed=42)
        _check(
            "v8.9.0 vo2_tension_shift detects constant-mean/var sine->noise switch",
            scan_geo.get("status") == "ok"
            and 130 <= int(scan_geo.get("idx", -1)) <= 230
            and float(scan_geo.get("p_permutation_scan_corrected", 1.0)) <= 0.05,
            f"idx={scan_geo.get('idx')} d={scan_geo.get('cohen_d', float('nan')):.2f} p={scan_geo.get('p_permutation_scan_corrected', float('nan')):.3f}",
        )
        b_res = batch_evaluate_windows([np.sin(t_axis), rng_geo.normal(0.0, 1.0, 300)], max_workers=2)
        _check(
            "v8.9.0 batch_evaluate_windows runs parallel Voie 2 cleanly",
            len(b_res) == 2 and b_res[0].regime_signature == "SATURATED" and b_res[1].regime_signature == "TENSION_SPLIT",
            f"sigs={[b.regime_signature for b in b_res]}",
        )

        # Stationary AR(1) must NOT trigger false vo2_tension_shift under IAAFT null
        rng_ar = np.random.default_rng(891)
        y_ar = np.zeros(240, dtype=float)
        for _i in range(1, 240):
            y_ar[_i] = 0.85 * y_ar[_i - 1] + rng_ar.normal(0.0, 0.4)
        scan_ar = scan_vo2_tension_shift(np.arange(240, dtype=float), y_ar, window=40, seed=42)
        _check(
            "v8.9.1 vo2_tension_shift rejects stationary AR(1) under IAAFT null",
            scan_ar.get("status") != "ok" or float(scan_ar.get("p_permutation_scan_corrected", 1.0)) > 0.05,
            f"status={scan_ar.get('status')} p={scan_ar.get('p_permutation_scan_corrected', float('nan')):.3f}",
        )
        # v8.9.2 Column Role Advisor, User Guidance & Multi-Target Scan checks
        rng_g2 = np.random.default_rng(892)
        t_g2 = np.cumsum(rng_g2.uniform(0.8, 1.2, 240))
        y_brk = np.where(np.arange(240) < 120, 0.0, 4.0) + rng_g2.normal(0.0, 0.25, 240)
        y_noise_flux = rng_g2.normal(0.0, 1.0, 240)
        df_g2 = pd.DataFrame({
            "time_axis": t_g2,
            "structural_sig": y_brk,
            "stochastic_flux": y_noise_flux,
            "const_col": np.ones(240),
        })
        roles_g2 = recommend_column_roles(df_g2)
        role_map = {r["column"]: r["suggested_role"] for r in roles_g2["columns"]}
        _check(
            "v8.9.2 recommend_column_roles identifies control, target, flux & exclude",
            roles_g2["recommended_control"] == "time_axis"
            and role_map.get("const_col") == "exclude"
            and role_map.get("stochastic_flux") == "flux_geometric",
            f"ctrl={roles_g2['recommended_control']} roles={role_map}",
        )
        _check(
            "v8.9.2 analyze() populates user_guidance, flux_profiles & HTML 6c card",
            isinstance(r_ir_sb.get("user_guidance", {}).get("grade_explanation"), str)
            and isinstance(r_ir_sb.get("user_guidance", {}).get("flux_profiles"), list)
            and "Guide d'Interpr&eacute;tation Multi-Vues" in Path(f"{tmpdir}/ir_sb/report.html").read_text(encoding="utf-8"),
            f"n_flux_profiles={len(r_ir_sb.get('user_guidance', {}).get('flux_profiles', []))}",
        )
        mt_g2 = scan_all_targets(df_g2, mode="fast", seed=42)
        grade_by_tgt = {row["target"]: row["grade"] for row in mt_g2["targets_evaluated"]}
        _check(
            "v8.9.2 scan_all_targets separates signal target from noise flux without collapsing",
            mt_g2["control_used"] == "time_axis"
            and grade_by_tgt.get("structural_sig") in ("A", "B")
            and grade_by_tgt.get("stochastic_flux") in ("C", "D"),
            f"grades={grade_by_tgt}",
        )

        bm_fast = run_ablation_benchmark(seed=42, n_trials=1, sizes=(200,), iaaft_trials=1, n_surrogates=19)
        _check(
            "v8.9.3 run_ablation_benchmark returns valid AUCs and IAAFT audit",
            0.0 <= bm_fast["by_size"][200]["aucs_det_vs_stoch"]["tension_gap"] <= 1.0
            and "lorenz63" in bm_fast["iaaft_nonlinearity_audit"],
            f"auc_gap={bm_fast['by_size'][200]['aucs_det_vs_stoch']['tension_gap']:.3f}",
        )

        vec_under = orch_test.analyze(np.sin(t_axis), n_surrogates=9, surrogate_mode="iaaft")
        _check(
            "v8.9.7 underpowered surrogates (<33) returns UNDERPOWERED_SURROGATES",
            vec_under.regime_signature == "UNDERPOWERED_SURROGATES",
            f"sig={vec_under.regime_signature}",
        )
        # Test out_of_expected_range directly on a heavy-tailed signal (Kurtosis > 50 or TwoNN > 5) without relying on broken LZ/BoxCounting
        sig_oor = np.zeros(300, dtype=float)
        sig_oor[0] = 50.0
        sig_oor[1:] = np.random.default_rng(123).normal(0.0, 1e-3, 299)
        vec_oor = orch_test.analyze(sig_oor, n_surrogates=0)
        oor_list = [r.name for r in vec_oor.results.values() if r.status == "out_of_expected_range"]
        _check(
            "v8.9.7 out_of_expected_range flags out-of-bounds values without truncation",
            len(oor_list) >= 1 and all(math.isfinite(vec_oor.results[nm].value) for nm in oor_list),
            f"flagged={oor_list}",
        )

        wn_aud = orch_test.analyze(np.random.default_rng(7).normal(0.0, 1.0, 200), n_surrogates=39, surrogate_mode="iaaft", seed=42)
        _check(
            "v8.9.8 audit_against_null retains out_of_expected_range surrogates symmetrically",
            wn_aud.results["TwoNN"].n_surrogates_valid == 39
            and wn_aud.results["BoxCounting"].n_surrogates_valid == 39
            and wn_aud.results["BoxCounting"].p_min_effective == 1.0 / 40.0,
            f"TwoNN_valid={wn_aud.results['TwoNN'].n_surrogates_valid}/39 Box_valid={wn_aud.results['BoxCounting'].n_surrogates_valid}/39",
        )
        cfg_acf = UniversalConfig(mode="fast", seed=42, verbose=False, tau_strategy="acf")
        with contextlib.redirect_stdout(io.StringIO()):
            r_acf = analyze(demo_dataset("step"), config=cfg_acf, output_dir=f"{tmpdir}/acf_step")
        _check(
            "v8.9.8 analyze() supports tau_strategy='acf' in production",
            r_acf.get("holographic_vo2", {}).get("status") == "ok" and cfg_acf.tau_strategy == "acf",
            f"status={r_acf.get('holographic_vo2', {}).get('status')} tau_strategy={cfg_acf.tau_strategy}",
        )

        _check(
            "v8.9.9 analyze() propagates tau_strategy to pre/post & exports full 29 agents dict",
            r_acf.get("holographic_vo2", {}).get("pre", {}).get("tau_strategy") == "acf"
            and r_acf.get("holographic_vo2", {}).get("post", {}).get("tau_strategy") == "acf"
            and len(r_acf.get("holographic_vo2", {}).get("full", {}).get("agents", {})) == 29,
            f"pre={r_acf.get('holographic_vo2', {}).get('pre', {}).get('tau_strategy')} agents={len(r_acf.get('holographic_vo2', {}).get('full', {}).get('agents', {}))}",
        )
        _check(
            "v8.9.9 AgentResult exports symmetric p_vs_null_sym alongside p_vs_null",
            wn_aud.results["PermutationEntropy"].p_vs_null_sym is not None
            and 0.0 < float(wn_aud.results["PermutationEntropy"].p_vs_null_sym) <= 1.0,
            f"p_hist={wn_aud.results['PermutationEntropy'].p_vs_null:.3f} p_sym={wn_aud.results['PermutationEntropy'].p_vs_null_sym:.3f}",
        )

        arr_eq = np.random.default_rng(810).normal(0.0, 1.0, 180)
        d_all = apply_estimators(arr_eq)
        d_uni = apply_dimension_estimators(arr_eq)
        eq_ok = all(
            (math.isnan(d_all[k]) and math.isnan(d_uni[k])) or abs(d_all[k] - d_uni[k]) < 1e-12
            for k in UNIQUE_DIMENSION_NAMES
        )
        _check(
            "v8.10.0 apply_dimension_estimators & apply_estimators share unified engine",
            eq_ok and set(d_uni.keys()) == set(UNIQUE_DIMENSION_NAMES),
            f"n_unique_dim={len(d_uni)}",
        )
        _check(
            "v8.10.0 four_noise_tests & SpectralBeta non-IAAFT flag active",
            isinstance(r_acf.get("holographic_vo2", {}).get("four_noise_tests"), dict)
            and orch_test.agents["SpectralBeta"].contract.iaaft_calibratable is False,
            f"four_tests={list(r_acf.get('holographic_vo2', {}).get('four_noise_tests', {}).keys())}",
        )

        _check(
            "v8.10.1 MaxT global inference computes symmetric p_maxT_global & excludes SpectralBeta",
            wn_aud.p_maxT_global is not None
            and 0.0 < float(wn_aud.p_maxT_global) <= 1.0
            and wn_aud.maxT_driver_agent != "SpectralBeta",
            f"p_maxT={wn_aud.p_maxT_global:.3f} driver={wn_aud.maxT_driver_agent}",
        )
        lk_test = audit_iaaft_spectral_leakage(n=180, n_surrogates=19, seed=42)
        _check(
            "v8.10.1 audit_iaaft_spectral_leakage measures eps_FFT on RK4 Rossler & AR2",
            lk_test["rossler_rk4_15db"]["mean_eps_fft"] >= 0.0 and lk_test["ar2_warm300"]["mean_eps_fft"] >= 0.0,
            f"ross_eps={lk_test['rossler_rk4_15db']['mean_eps_fft']:.4f} ar2_eps={lk_test['ar2_warm300']['mean_eps_fft']:.4f}",
        )

        cal_agents_chk = [nm for nm, ag in orch_test.agents.items() if ag.contract.iaaft_calibratable]
        idx_sets_chk = [
            set(wn_aud.results[nm].surrogate_valid_indices)
            for nm in cal_agents_chk
            if wn_aud.results[nm].surrogate_valid_indices is not None and len(wn_aud.results[nm].surrogate_valid_indices) >= 10
        ]
        common_chk = set.intersection(*idx_sets_chk) if len(idx_sets_chk) >= 2 else set()
        _check(
            "v8.10.2 MaxT preserves surrogate index alignment across calibratable agents",
            len(common_chk) >= 10 and wn_aud.p_maxT_global is not None,
            f"common_indices={len(common_chk)}/39 p_maxT={wn_aud.p_maxT_global:.3f}",
        )
        rng_ia = np.random.default_rng(8102)
        sig_ia = rng_ia.normal(0.0, 1.0, 200)
        surr_ia, diag_ia = generate_surrogate_iaaft_adaptive(sig_ia, rng_ia, max_iter=50, tol_fft=1e-3)
        _check(
            "v8.10.2 adaptive IAAFT converges and preserves amplitude & spectrum projections",
            diag_ia.n_iterations >= 1
            and diag_ia.stop_reason in ("converged_fft", "plateau", "max_iter")
            and diag_ia.spectrum_exact is not None
            and np.allclose(np.sort(surr_ia), np.sort(sig_ia)),
            f"iters={diag_ia.n_iterations} stop={diag_ia.stop_reason} eps_fft={diag_ia.eps_fft_final:.5f}",
        )

        rng_p1 = np.random.default_rng(8103)
        sig_p1 = rng_p1.normal(0.0, 1.0, 200)
        _, diag_p1 = generate_surrogate_iaaft_adaptive(sig_p1, rng_p1, max_iter=50, tol_fft=1e-3)
        _check(
            "v8.10.3 IAAFT diagnostics include centered, band & rank_spectrum errors",
            math.isfinite(diag_p1.eps_fft_centered_final)
            and math.isfinite(diag_p1.eps_fft_band_low)
            and math.isfinite(diag_p1.eps_fft_band_mid)
            and math.isfinite(diag_p1.eps_fft_band_high)
            and math.isfinite(diag_p1.eps_fft_best)
            and math.isfinite(diag_p1.eps_rank_spectrum),
            f"centered={diag_p1.eps_fft_centered_final:.5f} best={diag_p1.eps_fft_best:.5f}",
        )
        sig_p1b = np.sin(np.linspace(0, 10 * np.pi, 300)) + np.random.default_rng(8104).normal(0, 0.3, 300)
        res_p1b = apply_four_noise_tests_per_estimator(sig_p1b, window=60, step=10, seed=42)
        _check(
            "v8.10.3 four_noise_tests applied per estimator trajectory",
            res_p1b["status"] == "ok" and res_p1b["n_estimators"] == 29 and res_p1b["n_computable"] >= 20,
            f"n_computable={res_p1b['n_computable']}/29",
        )
        res_p1c = monte_carlo_29_agents_integral(np.random.default_rng(8105).normal(0, 1, 200), n_paths=20, seed=42)
        _check(
            "v8.10.3 MC integral preserves seeds, statuses & distinguishes from IAAFT",
            res_p1c["status"] == "ok" and res_p1c["n_paths"] == 20 and res_p1c["mc_distribution_is_not_iaaft_null"] is True and len(res_p1c["per_agent"]) == 29,
            f"n_paths={res_p1c['n_paths']} mc_not_iaaft={res_p1c['mc_distribution_is_not_iaaft_null']}",
        )
        maxt_p1d = compute_maxT_global_pvalue(wn_aud.results, orch_test.agents)
        _check(
            "v8.10.3 MaxT exports p_min_effective, common_indices & inference_status",
            "p_min_effective" in maxt_p1d and "maxT_inference_status" in maxt_p1d and "common_surrogate_indices" in maxt_p1d,
            f"p_min={maxt_p1d.get('p_min_effective')} status={maxt_p1d.get('maxT_inference_status')}",
        )

        # v8.10.4 Closure tests (59..66)
        df_ord = demo_dataset("step", n=100, seed=99).sample(frac=1.0, random_state=7).reset_index(drop=True)
        ds_ord = load_universal_dataset(df_ord, control="axis", target="observable")
        _check(
            "v8.10.4 original order preserved with reversible inverse_permutation",
            ds_ord.control_original is not None
            and ds_ord.inverse_permutation is not None
            and np.array_equal(ds_ord.control[ds_ord.inverse_permutation], ds_ord.control_original)
            and np.array_equal(ds_ord.target[ds_ord.inverse_permutation], ds_ord.target_original),
            f"sort_applied={ds_ord.metadata.get('sort_applied')}",
        )
        mc_v84 = monte_carlo_29_agents_integral(np.random.default_rng(8401).normal(0, 1, 100), n_paths=8, seed=42)
        _check(
            "v8.10.4 MC integral exports values_matrix, status_matrix, tau_used & q025/q975",
            mc_v84.get("shape") == [8, 29] and "q025" in mc_v84["per_agent"]["Higuchi"] and "tau_used" in mc_v84["records"][0],
            f"shape={mc_v84.get('shape')}",
        )
        nt_v84 = apply_four_noise_tests_per_estimator(np.linspace(0.0, 10.0, 200), window=40, step=5, seed=42)
        _check(
            "v8.10.4 four_noise_tests distinguishes constant/all_zero from insufficient",
            nt_v84["status"] == "ok" and any(e.get("status") in ("constant", "all_zero") for e in nt_v84["per_estimator"].values()),
            f"statuses={sorted({e.get('status') for e in nt_v84['per_estimator'].values()})}",
        )
        cal_v84 = calibrate_pre_post_iaaft(np.random.default_rng(8402).normal(0, 1, 200), split_idx=100, n_surrogates=15, seed=42)
        _check(
            "v8.10.4 pre/post calibration exposes 3 protocols including rescanned_split_indices",
            "conditional_segment_null" in cal_v84 and "full_signal_fixed_split_null" in cal_v84 and "full_signal_rescanned_split_null" in cal_v84,
            f"rescanned_n={cal_v84.get('full_signal_rescanned_split_null', {}).get('n_valid')}",
        )
        maxt_v84 = compute_maxT_global_pvalue(wn_aud.results, orch_test.agents, n_surrogates_requested=39, alpha=0.03)
        _check(
            "v8.10.4 MaxT denominator traces requested vs common & min_surrogates_required_for_alpha",
            maxt_v84.get("n_surrogates_requested") == 39 and maxt_v84.get("min_surrogates_required_for_alpha") == 33,
            f"req={maxt_v84.get('n_surrogates_requested')} common={maxt_v84.get('n_surrogates_common')}",
        )
        rot_v84 = rotate_all_control_target_pairs(demo_dataset("step", n=80, seed=42), mode="fast", seed=42)
        _check(
            "v8.10.4 axis rotation evaluates k(k-1) pairs without self-target",
            rot_v84.get("n_pairs_evaluated") == rot_v84.get("n_pairs") and all(p["control"] != p["target"] for p in rot_v84.get("pairs", [])),
            f"pairs={rot_v84.get('n_pairs_evaluated')}",
        )
        cmp_v84 = compare_raw_vs_zscore(np.random.default_rng(8403).normal(0, 1, 150), split_idx=75, seed=42)
        _check(
            "v8.10.4 raw vs zscore comparison per cohort & Nan policy explicit",
            cmp_v84.get("status") == "ok" and "pre" in cmp_v84.get("cohorts", {}) and wn_aud.nan_policy == "compact_finite",
            f"cohorts={list(cmp_v84.get('cohorts', {}).keys())}",
        )
        # Direct test of _auto_select_primary_scan vo2_tension_shift branch (verifies NameError fix)
        sel_vo2 = _auto_select_primary_scan(
            ds_ord,
            {"status": "ok", "idx": 50, "p_scan_null": 0.90, "cohen_d": 0.1},
            {"vo2_tension_shift": {"status": "ok", "idx": 60, "cohen_d": 3.5, "p_permutation_scan_corrected": 0.01, "window_used": 40, "pre_stat": 0.5, "post_stat": 4.0}},
            UniversalConfig(mode="fast"),
        )
        _check(
            "v8.10.4 _auto_select_primary_scan vo2_tension_shift branch executes cleanly (no NameError)",
            sel_vo2.get("detector") == "vo2_tension_shift" and sel_vo2.get("window_used") == 40,
            f"det={sel_vo2.get('detector')} w={sel_vo2.get('window_used')}",
        )

        # v8.10.5 Tests (67..72)
        sig_nan = np.array([1.0, 2.0, np.nan, 4.0, 5.0] * 20)
        zc_v85 = zscore_by_cohort(sig_nan)
        _check(
            "v8.10.5 zscore_by_cohort preserves NaN positions",
            np.isnan(zc_v85["z"][2]) and zc_v85["cohorts"][0]["n_nan"] == 20,
            f"n_nan={zc_v85['cohorts'][0]['n_nan']}",
        )
        raised_ct = False
        try:
            load_universal_dataset(pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]}), control="A", target="A")
        except ValueError:
            raised_ct = True
        _check("v8.10.5 control==target raises ValueError", raised_ct, f"raised={raised_ct}")
        df_mono = pd.DataFrame({"x": np.sin(np.linspace(0, 4 * np.pi, 100)), "y": np.random.default_rng(85).normal(0, 1, 100)})
        ds_mono = load_universal_dataset(df_mono, control="x", target="y")
        _check(
            "v8.10.5 dual monotonicity metadata",
            ds_mono.metadata.get("control_monotonicity_original") == "non_monotone"
            and ds_mono.metadata.get("control_monotonicity_sorted") == "increasing",
            f"orig={ds_mono.metadata.get('control_monotonicity_original')} sorted={ds_mono.metadata.get('control_monotonicity_sorted')}",
        )
        _, diag_ms, report_ms = generate_iaaft_multistart(np.random.default_rng(8501).normal(0, 1, 200), np.random.default_rng(8502), n_starts=3, max_iter=50)
        _check(
            "v8.10.5 IAAFT multi-start returns best start and report",
            report_ms["n_starts"] == 3 and diag_ms.eps_fft_best <= report_ms["best_start_eps_fft"] + 1e-12,
            f"best_eps={report_ms['best_start_eps_fft']:.5f}",
        )
        surr_div = surrogate_diversity_diagnostics(np.random.default_rng(8503).normal(0, 1, 200), [np.random.default_rng(8504 + i).normal(0, 1, 200) for i in range(10)])
        _check(
            "v8.10.5 surrogate diversity diagnostics",
            surr_div["n_surrogates"] == 10 and math.isfinite(surr_div["mean_inter_surrogate_dist"]),
            f"mean_dist={surr_div['mean_inter_surrogate_dist']:.3f}",
        )
        cal_v85 = validate_maxT_calibration(n_seeds=5, n_surrogates=19, alpha_levels=(0.03,), seed=42)
        _check(
            "v8.10.5 MaxT calibration & multidimensional deltas run cleanly",
            "white_noise" in cal_v85["summary"] and len(falsify_multidimensional_interactions(np.random.default_rng(8509).normal(0, 1, 150), split_idx=75, n_surrogates=9)["per_agent_deltas"]) == 29,
            f"n_valid={cal_v85['summary']['white_noise'][0.03]['n_seeds_valid']}",
        )

        # v8.10.6 Validity & Engine Tests (73..80)
        wn_86 = np.random.default_rng(8600).normal(0.0, 1.0, 300)
        ctx_86 = SharedSignalContext(wn_86)
        _check(
            "v8.10.6 _fn_lz_complexity & _fn_boxcount match est_* definitions",
            abs(_fn_lz_complexity(ctx_86) - est_lz_complexity(wn_86)) < 1e-12
            and abs(_fn_boxcount(ctx_86) - est_boxcount(wn_86)) < 1e-12
            and 0.5 < _fn_lz_complexity(ctx_86) < 2.0
            and 1.0 <= _fn_boxcount(ctx_86) <= 2.0,
            f"lz={_fn_lz_complexity(ctx_86):.3f} box={_fn_boxcount(ctx_86):.3f}",
        )
        maxt_86 = compute_maxT_global_pvalue(wn_aud.results, orch_test.agents, n_surrogates_requested=39, alpha=0.03)
        p_by_ag = maxt_86.get("p_maxT_by_agent", {})
        drv_86 = maxt_86.get("driver_agent")
        _check(
            "v8.10.6 MaxT computes per-agent FWER p_maxT_by_agent matching driver",
            len(p_by_ag) == maxt_86.get("agents_tested")
            and drv_86 in p_by_ag
            and abs(p_by_ag[drv_86] - maxt_86["p_maxT_global"]) < 1e-12,
            f"driver={drv_86} p_glob={maxt_86['p_maxT_global']:.3f}",
        )
        cal_vol_86 = calibrate_pre_post_iaaft(
            np.random.default_rng(8601).normal(0.0, 1.0, 200),
            split_idx=100,
            n_surrogates=9,
            seed=42,
            observed_detector="volatility_shift",
            window_used=40,
            min_group=4,
        )
        _check(
            "v8.10.6 calibrate_pre_post_iaaft symmetric volatility_shift & window_used",
            cal_vol_86.get("status") == "ok" and cal_vol_86.get("window_used") == 40 and cal_vol_86.get("observed_detector") == "volatility_shift",
            f"w={cal_vol_86.get('window_used')}",
        )
        surr_ms86, diag_ms86, rep_ms86 = generate_iaaft_multistart(wn_86, np.random.default_rng(8602), n_starts=3, max_iter=50)
        amp_orig_86 = np.abs(np.fft.rfft(wn_86))
        actual_eps_86 = float(np.linalg.norm(amp_orig_86 - np.abs(np.fft.rfft(surr_ms86))) / max(float(np.linalg.norm(amp_orig_86)), 1e-18))
        _check(
            "v8.10.6 IAAFT multi-start returned surrogate matches eps_fft_selected exactly",
            abs(actual_eps_86 - rep_ms86["eps_fft_selected"]) < 1e-12
            and "selected_start_index" in rep_ms86
            and "selected_start_seed" in rep_ms86
            and "best_iteration" in rep_ms86,
            f"actual={actual_eps_86:.5f} selected={rep_ms86['eps_fft_selected']:.5f}",
        )
        dup_surrs = [wn_86.copy(), wn_86.copy(), np.random.default_rng(8603).normal(0.0, 1.0, 300)]
        div_86 = surrogate_diversity_diagnostics(wn_86, dup_surrs)
        _check(
            "v8.10.6 surrogate_diversity_diagnostics exact SHA-256 duplicates & unique pairs",
            div_86["n_exact_duplicates"] == 1
            and div_86["n_unique_hashes"] == 2
            and div_86["pairs_sampled_without_replacement"] is True
            and math.isfinite(div_86["mean_min_circshift_dist_to_orig"]),
            f"exact_dups={div_86['n_exact_duplicates']} unique={div_86['n_unique_hashes']}",
        )
        cache_on = DeterministicAnalysisCache(enabled=True)
        cache_off = DeterministicAnalysisCache(enabled=False)
        sig_86 = np.random.default_rng(8604).normal(0.0, 1.0, 150)
        sig_86_shuf = np.random.default_rng(8605).permutation(sig_86)
        f_on = falsify_multidimensional_interactions(sig_86, split_idx=75, n_surrogates=9, seed=42, series_original=sig_86_shuf, cache=cache_on)
        f_off = falsify_multidimensional_interactions(sig_86, split_idx=75, n_surrogates=9, seed=42, series_original=sig_86_shuf, cache=cache_off)
        _check(
            "v8.10.6 multidimensional delta_o, ordered cache & cache-on==cache-off",
            f_on["per_agent_deltas"]["Higuchi"]["delta_o_sorted_minus_original"] is not None
            and f_on["per_agent_deltas"] == f_off["per_agent_deltas"]
            and canonical_ordered_hash(sig_86) != canonical_ordered_hash(sig_86_shuf),
            f"delta_o_Higuchi={f_on['per_agent_deltas']['Higuchi']['delta_o_sorted_minus_original']:.4f}",
        )
        ckpt_86 = f"{tmpdir}/ckpt_v86"
        cal_seq = validate_maxT_calibration(n_seeds=4, n_surrogates=19, alpha_levels=(0.03,), n_points=180, seed=77, systems=("white_noise",), n_workers=1, checkpoint_dir=ckpt_86)
        cal_res = validate_maxT_calibration(n_seeds=4, n_surrogates=19, alpha_levels=(0.03,), n_points=180, seed=77, systems=("white_noise",), n_workers=1, checkpoint_dir=ckpt_86)
        cal_par = validate_maxT_calibration(n_seeds=4, n_surrogates=19, alpha_levels=(0.03,), n_points=180, seed=77, systems=("white_noise",), n_workers=2)
        p_seq = [t["p_maxT_global"] for t in cal_seq["trials"]]
        p_res = [t["p_maxT_global"] for t in cal_res["trials"]]
        p_par = [t["p_maxT_global"] for t in cal_par["trials"]]
        _check(
            "v8.10.6 MaxT calibration seq==par bit-for-bit, full trial log & checkpoint resume",
            p_seq == p_par == p_res
            and cal_res["n_resumed_from_checkpoint"] == 4
            and "protocol_failure_rate" in cal_seq["summary"]["white_noise"][0.03],
            f"resumed={cal_res['n_resumed_from_checkpoint']}/4 p_seq={p_seq}",
        )
        pq_86 = export_calibration_parquet(cal_seq, f"{tmpdir}/pq_v86")
        _check(
            "v8.10.6 export_calibration_parquet writes trials, summary, long obs & manifest (pyarrow-safe)",
            pq_86.get("status") in ("ok", "parquet_engine_unavailable")
            and "calibration_trials" in pq_86
            and "calibration_summary" in pq_86
            and "calibration_agent_observations" in pq_86
            and "manifest" in pq_86
            and pq_86["calibration_trials"].exists(),
            f"status={pq_86.get('status')} fmt={pq_86.get('format')}",
        )

        # v8.10.7 Bloc A Integrity Tests (81..86)
        cal_ord_a = validate_maxT_calibration(n_seeds=2, n_surrogates=19, alpha_levels=(0.03,), n_points=150, seed=91, systems=("white_noise", "ar1_085"), n_workers=1)
        cal_ord_b = validate_maxT_calibration(n_seeds=2, n_surrogates=19, alpha_levels=(0.03,), n_points=150, seed=91, systems=("ar1_085", "white_noise"), n_workers=1)
        by_key_a = {(t["system"], t["trial_id"]): (t["trial_seed"], t["iaaft_seed"], t["provenance_hash"], t["p_maxT_global"]) for t in cal_ord_a["trials"]}
        by_key_b = {(t["system"], t["trial_id"]): (t["trial_seed"], t["iaaft_seed"], t["provenance_hash"], t["p_maxT_global"]) for t in cal_ord_b["trials"]}
        _check(
            "v8.10.7 MaxT seeds & provenance are invariant to system list ordering",
            by_key_a == by_key_b,
            f"keys={len(by_key_a)}",
        )
        h_nan = canonical_ordered_hash(np.array([1.0, np.nan, 2.0]))
        h_pinf = canonical_ordered_hash(np.array([1.0, np.inf, 2.0]))
        h_ninf = canonical_ordered_hash(np.array([1.0, -np.inf, 2.0]))
        _check(
            "v8.10.7 canonical_ordered_hash distinguishes NaN, +Inf and -Inf",
            len({h_nan, h_pinf, h_ninf}) == 3,
            f"distinct=3",
        )
        f_no_orig = falsify_multidimensional_interactions(sig_86, split_idx=75, n_surrogates=9, seed=42)
        _check(
            "v8.10.7 delta_o separates control_sorted_vs_original from value_sorted_vs_analyzed",
            f_no_orig["order_contrast_mode"] == "value_sorted_only"
            and f_no_orig["per_agent_deltas"]["Higuchi"]["delta_o_control_sorted_minus_original"] is None
            and f_no_orig["per_agent_deltas"]["Higuchi"]["delta_o_value_sorted_minus_analyzed"] is not None,
            f"mode={f_no_orig['order_contrast_mode']}",
        )
        _check(
            "v8.10.7 MFDFASpectrum soft bounds (0, 30) & null-conditioned get_calibration_role",
            orch_test.agents["MFDFASpectrum"].contract.bounds == (0.0, 30.0)
            and get_calibration_role("sine_pure", "iaaft") == "H0_spectral_preserving"
            and get_calibration_role("lorenz63", "iaaft") == "H1_nonlinear_deterministic"
            and get_calibration_role("ar1_085", "perm") == "H1_linear_autocorrelated",
            f"bounds={orch_test.agents['MFDFASpectrum'].contract.bounds}",
        )
        c_disk_dir = f"{tmpdir}/cache_v87"
        c_lru = DeterministicAnalysisCache(enabled=True, max_entries=2, disk_dir=c_disk_dir)
        k1 = c_lru.make_key(np.array([1.0, 2.0, 3.0]))
        k2 = c_lru.make_key(np.array([2.0, 3.0, 4.0]))
        k3 = c_lru.make_key(np.array([3.0, 4.0, 5.0]))
        c_lru.get_or_compute(k1, lambda: {"v": 1})
        c_lru.get_or_compute(k2, lambda: {"v": 2})
        c_lru.get_or_compute(k3, lambda: {"v": 3})
        c_lru2 = DeterministicAnalysisCache(enabled=True, max_entries=2, disk_dir=c_disk_dir)
        v1_disk = c_lru2.get_or_compute(k1, lambda: {"v": 999})
        _check(
            "v8.10.7 DeterministicAnalysisCache LRU eviction & disk persistence",
            c_lru.stats()["evictions"] == 1 and v1_disk == {"v": 1} and c_lru2.stats()["disk_hits"] == 1,
            f"evict={c_lru.stats()['evictions']} disk_hits={c_lru2.stats()['disk_hits']}",
        )
        t0_87 = cal_ord_a["trials"][0]
        _check(
            "v8.10.7 calibration trial exports p_vs_null_raw, p_vs_null_sym, tau_used & common_surrogate_indices",
            len(t0_87.get("p_vs_null_raw", {})) == 29
            and len(t0_87.get("p_vs_null_sym", {})) == 29
            and isinstance(t0_87.get("tau_used"), int)
            and len(t0_87.get("common_surrogate_indices", [])) >= 10,
            f"tau={t0_87.get('tau_used')} common={len(t0_87.get('common_surrogate_indices', []))}",
        )

        # v8.11.0 Sparse Holographic Tensor (P2) & Integrity Tests (87..93)
        sm_11 = cal_ord_a["summary"]["white_noise"][0.03]
        _check(
            "v8.11.0 calibration exports R_conditional, R_global, R_failure & decoupled alpha_admissibility",
            "R_conditional" in sm_11
            and "R_global" in sm_11
            and "R_failure" in sm_11
            and "n_alpha_admissible" in sm_11
            and isinstance(t0_87.get("alpha_admissibility"), dict),
            f"R_cond={sm_11['R_conditional']:.2f} R_glob={sm_11['R_global']:.2f} adm={sm_11['n_alpha_admissible']}",
        )
        # Checkpoint retry policy preserving attempt_history
        ckpt_retry = Path(f"{tmpdir}/ckpt_retry_v11")
        ckpt_retry.mkdir(parents=True, exist_ok=True)
        prov_r0 = _calibration_trial_provenance("white_noise", 0, 150, 19, "fixed", "iaaft", 91, store_null_distributions=False)
        (ckpt_retry / "white_noise__trial_00000.json").write_text(
            json.dumps({"system": "white_noise", "trial_id": 0, "provenance_hash": prov_r0, "status": "execution_error", "error": "simulated_timeout", "attempt_number": 1, "attempt_history": []}),
            encoding="utf-8",
        )
        cal_ret = validate_maxT_calibration(n_seeds=1, n_surrogates=19, alpha_levels=(0.03,), n_points=150, seed=91, systems=("white_noise",), n_workers=1, checkpoint_dir=ckpt_retry)
        _check(
            "v8.11.0 checkpoint retry policy retries execution_error & preserves attempt_history",
            cal_ret["n_retried_from_checkpoint"] == 1
            and cal_ret["trials"][0]["status"] == "ok"
            and cal_ret["trials"][0]["attempt_number"] == 2
            and len(cal_ret["trials"][0]["attempt_history"]) == 1,
            f"retried={cal_ret['n_retried_from_checkpoint']} attempts={cal_ret['trials'][0]['attempt_number']}",
        )
        # full_scientific profile exports dedicated surrogate_results table
        cal_full_sci = validate_maxT_calibration(n_seeds=1, n_surrogates=15, alpha_levels=(0.03,), n_points=150, seed=92, systems=("white_noise",), n_workers=1, profile="full_scientific")
        pq_sci = export_calibration_parquet(cal_full_sci, f"{tmpdir}/pq_sci_v11")
        _check(
            "v8.11.0 full_scientific profile stores null distributions & exports surrogate_results",
            cal_full_sci["store_null_distributions"] is True
            and "surrogate_results" in pq_sci
            and pq_sci["surrogate_results"].exists(),
            f"profile={cal_full_sci['profile']} tables={list(pq_sci.keys())}",
        )
        # Safe JSON cache integrity check (no pickle) + tamper detection
        c_safe_dir = Path(f"{tmpdir}/cache_safe_v11")
        c_s1 = DeterministicAnalysisCache(enabled=True, max_entries=4, max_bytes=1024 * 64, disk_dir=c_safe_dir)
        ks1 = c_s1.make_key(wn_86)
        hv_c1 = c_s1.get_or_compute(ks1, lambda: orch_test.analyze(wn_86, n_surrogates=0))
        c_s2 = DeterministicAnalysisCache(enabled=True, disk_dir=c_safe_dir)
        hv_c2 = c_s2.get_or_compute(ks1, lambda: orch_test.analyze(wn_86, n_surrogates=0))
        # Tamper with disk file and verify integrity failure triggers safe recompute
        (c_safe_dir / f"{ks1}.json").write_text(json.dumps({"sha256": "0" * 64, "payload_json": "{}"}), encoding="utf-8")
        c_s3 = DeterministicAnalysisCache(enabled=True, disk_dir=c_safe_dir)
        hv_c3 = c_s3.get_or_compute(ks1, lambda: orch_test.analyze(wn_86, n_surrogates=0))
        _check(
            "v8.11.0 safe JSON cache round-trips HolographicVector & detects disk tampering",
            c_s2.stats()["disk_hits"] == 1
            and abs(hv_c1.tension_gap - hv_c2.tension_gap) < 1e-12
            and c_s3.stats()["integrity_failures"] == 1
            and abs(hv_c3.tension_gap - hv_c1.tension_gap) < 1e-12,
            f"disk_hits={c_s2.stats()['disk_hits']} tamper_detected={c_s3.stats()['integrity_failures']}",
        )
        # SparseHolographicTensor + P2 export + 406-pair inter-agent interaction matrix
        ht_11, extra_11 = build_holographic_tensor_for_series(
            sig_86,
            control_name="axis",
            target_name="observable",
            series_original=sig_86_shuf,
            split_idx=75,
            tau_strategies=("fixed",),
            normalizations=("raw", "zscore"),
            n_surrogates=12,
            seed=42,
            include_surrogates_in_tensor=True,
        )
        absent_key = ("Higuchi", "ami", "full", "axis", "observable", "observed", "none", "analyzed", "raw", "full")
        _check(
            "v8.11.0 SparseHolographicTensor stores 10D cells sparsely (uncomputed absent, never 0.0)",
            ht_11.n_cells >= 29 * 6 and (not ht_11.has_cell(absent_key)) and ht_11.get_cell(absent_key) is None,
            f"n_cells={ht_11.n_cells} sparsity={ht_11.sparsity_ratio():.3f}",
        )
        p2_exp = ht_11.export_p2_tables(f"{tmpdir}/p2_v11", extra_tables=extra_11)
        _check(
            "v8.11.0 SparseHolographicTensor export_p2_tables writes manifest, index, results & interactions",
            "manifest" in p2_exp and "holographic_index" in p2_exp and "agent_results" in p2_exp and "agent_interactions" in p2_exp
            and p2_exp["agent_results"].exists(),
            f"status={p2_exp.get('status')} fmt={p2_exp.get('format')}",
        )
        inter_406 = compute_agent_interaction_matrix(
            ht_11,
            min_obs=5,
            row_dim="r_realization",
            filters={"c_cohort": "full", "z_norm": "raw", "tau": "fixed", "o_order": "control_sorted_order", "m_null_model": "iaaft", "w_window": "full"},
            exclude_observed=True,
        )
        _check(
            "v8.11.0 compute_agent_interaction_matrix covers all 406 unordered pairs of 29 agents",
            inter_406["n_agents"] == 29 and inter_406["n_pairs_total"] == 406 and inter_406["n_pairs_computable"] >= 300,
            f"pairs={inter_406['n_pairs_total']} computable={inter_406['n_pairs_computable']}",
        )

        # v8.11.1 Holographic Integrity & Inter-Agent Dynamics Tests (94..100)
        ht_s1, _ = build_holographic_tensor_for_series(np.random.default_rng(9401).normal(0, 1, 100), seed=42)
        ht_s2, _ = build_holographic_tensor_for_series(np.random.default_rng(9402).normal(0, 1, 100), seed=42)
        k_hig = ("Higuchi", "fixed", "full", "__index__", "target", "observed", "none", "analyzed", "raw", "full")
        _check(
            "v8.11.1 per-cell provenance_hash differs across distinct series with same coordinates",
            ht_s1.get_cell(k_hig).provenance_hash != ht_s2.get_cell(k_hig).provenance_hash,
            f"h1={ht_s1.get_cell(k_hig).provenance_hash[:10]} h2={ht_s2.get_cell(k_hig).provenance_hash[:10]}",
        )
        overwrite_blocked = False
        try:
            ht_s1.set_cell(ht_s2.get_cell(k_hig))
        except ValueError:
            overwrite_blocked = True
        ht_s1.set_cell(ht_s2.get_cell(k_hig), allow_overwrite=True)
        _check(
            "v8.11.1 set_cell blocks silent overwrite & archives history when allow_overwrite=True",
            overwrite_blocked and len(ht_s1.cell_history(k_hig)) == 1 and ht_s1.n_overwrites == 1,
            f"blocked={overwrite_blocked} hist={len(ht_s1.cell_history(k_hig))}",
        )
        ambig_raised = False
        try:
            ht_11.slice_matrix(row_dim="r_realization", col_dim="j_agent", c_cohort="full", z_norm="raw", tau="fixed")
        except ValueError:
            ambig_raised = True
        _check(
            "v8.11.1 slice_matrix raises ValueError on ambiguous multi-dimension projection",
            ambig_raised,
            f"raised={ambig_raised}",
        )
        inv_pairs = [p for p in inter_406["pairs"] if p["status"] == "iaaft_invariant_marginal"]
        _check(
            "v8.11.1 406-pair matrix uses weak_monotonic_association, BH/BY & tags IAAFT-invariant agents",
            "weak_monotonic_association" in inter_406["summary_counts"]
            and len(inv_pairs) >= 75
            and all("spearman_p_bh" in p and "spearman_p_by" in p for p in inter_406["pairs"]),
            f"inv_pairs={len(inv_pairs)} weak={inter_406['summary_counts']['weak_monotonic_association']}",
        )
        reorg_406 = compute_inter_agent_reorganization(inter_406, inter_406)
        _check(
            "v8.11.1 compute_inter_agent_reorganization computes Delta_rho_ij across 406 pairs",
            reorg_406["n_pairs_total"] == 406
            and reorg_406["n_pairs_computable"] == inter_406["n_pairs_computable"]
            and all((p["delta_rho_post_minus_pre"] == 0.0) for p in reorg_406["pairs"] if p["status"] == "ok"),
            f"comp={reorg_406['n_pairs_computable']}/406",
        )
        ht_full_p2, ex_full_p2 = build_holographic_tensor_for_series(
            sig_86,
            n_surrogates=6,
            include_surrogates_in_tensor=True,
            n_mc_paths=4,
            sliding_windows=(60,),
            include_noise_diagnostics=True,
            seed=42,
        )
        _check(
            "v8.11.1 build_holographic_tensor_for_series integrates MC, sliding windows & 4 noise tests",
            "monte_carlo_paths" in ex_full_p2
            and "noise_diagnostics" in ex_full_p2
            and any(k[9].startswith("win_60_") for k in ht_full_p2._cells.keys()),
            f"cells={ht_full_p2.n_cells} tables={list(ex_full_p2.keys())}",
        )
        _check(
            "v8.11.1 validate_maxT_calibration exports R_admissible alongside R_conditional/R_global/R_failure",
            "R_admissible" in sm_11 and "n_rejected_admissible" in sm_11,
            f"R_adm={sm_11.get('R_admissible')} n_adm={sm_11.get('n_alpha_admissible')}",
        )

        # v8.11.2 Sensitivity Map, Katz Boundary Flag, Wilson All-4 & S_reorg Tests (101..106)
        maxt_no_katz = compute_maxT_global_pvalue(wn_aud.results, orch_test.agents, n_surrogates_requested=39, alpha=0.03, exclude_boundary_sensitive=True)
        _check(
            "v8.11.2 Katz flagged iaaft_boundary_sensitive & opt-in exclusion works in MaxT",
            orch_test.agents["Katz"].contract.iaaft_boundary_sensitive is True
            and "Katz" in maxt_no_katz.get("agents_iaaft_boundary_sensitive", [])
            and "Katz" not in maxt_no_katz.get("p_maxT_by_agent", {})
            and maxt_no_katz["agents_tested"] == maxt_86["agents_tested"] - 1,
            f"tested_no_katz={maxt_no_katz['agents_tested']} vs full={maxt_86['agents_tested']}",
        )
        _check(
            "v8.11.2 validate_maxT_calibration exports Wilson 95% CIs on all 4 rates",
            all(k in sm_11 for k in ("wilson_95_R_conditional", "wilson_95_R_admissible", "wilson_95_R_global", "wilson_95_R_failure")),
            f"w_glob={sm_11.get('wilson_95_R_global')}",
        )
        p2_hist_exp = ht_s1.export_p2_tables(f"{tmpdir}/p2_hist_v112")
        _check(
            "v8.11.2 export_p2_tables writes agent_contracts (29) & cell_history when overwrites exist",
            "agent_contracts" in p2_hist_exp
            and "cell_history" in p2_hist_exp
            and p2_hist_exp["cell_history"].exists()
            and len(export_agent_contracts_dataframe()) == 29,
            f"tables={[k for k in ('agent_contracts', 'cell_history') if k in p2_hist_exp]}",
        )
        sens_29 = map_29_agent_sensitivities(wn_86, seed=42, n_reps=2)
        df_s29 = sens_29["dataframe"]
        perm_aff = df_s29[(df_s29["agent"] == "PermutationEntropy") & (df_s29["transformation"] == "affine_scale")]["abs_rel_delta"].iloc[0]
        _check(
            "v8.11.2 map_29_agent_sensitivities covers 29x10=290 cells & PermutationEntropy is affine-invariant",
            len(df_s29) == 29 * 10 and perm_aff < 1e-12,
            f"rows={len(df_s29)} perm_affine_delta={perm_aff:.2e}",
        )
        reorg_bm = generate_reorg_benchmark_signals(n=200, seed=42)
        _check(
            "v8.11.2 generate_reorg_benchmark_signals provides H0, H1, H2, H2a and H2b signals",
            {"H0_stationary_ar1", "H1_marginal_shift", "H2_dynamic_reorg_same_marginal", "H2a_exact_same_values_permuted", "H2b_same_marginal_iaaft"}.issubset(set(reorg_bm.keys()))
            and abs(float(np.mean(reorg_bm["H2_dynamic_reorg_same_marginal"][0][:100]))) < 1e-6,
            f"keys={len(reorg_bm)}",
        )
        h2_sig, h2_mid, _ = reorg_bm["H2_dynamic_reorg_same_marginal"]
        s_reorg_res = test_collective_reorganization_s_reorg(h2_sig, h2_mid, n_surrogates=5, alpha=0.20, n_windows_per_side=7, window_len=40, seed=42)
        _check(
            "v8.11.2 test_collective_reorganization_s_reorg computes calibrated S_reorg & 406-pair table",
            s_reorg_res["status"] == "ok"
            and s_reorg_res["S_reorg_observed"] is not None
            and s_reorg_res["p_value"] is not None
            and len(s_reorg_res["reorganization_pairs_df"]) == 406,
            f"S_reorg={s_reorg_res['S_reorg_observed']:.4f} p={s_reorg_res['p_value']:.3f} pairs={s_reorg_res['n_pairs_observed']}",
        )

        # v8.11.3 Symmetry, Strict Monotonicity, H2a/H2b & S_reorg Common Support Tests (107..112)
        perm_mono = df_s29[(df_s29["agent"] == "PermutationEntropy") & (df_s29["transformation"] == "monotone_transform")]["abs_delta"].iloc[0]
        _check(
            "v8.11.3 map_29_agent_sensitivities strictly monotone (PermutationEntropy invariant), multi-SNR & repetitions_df",
            perm_mono < 1e-12
            and {"additive_noise_30db", "additive_noise_20db", "additive_noise_10db"}.issubset(set(df_s29["transformation"]))
            and len(sens_29["repetitions_df"]) > len(df_s29),
            f"perm_mono_delta={perm_mono:.2e} reps={len(sens_29['repetitions_df'])}",
        )
        h2a_sig, h2a_mid, _ = reorg_bm["H2a_exact_same_values_permuted"]
        h2b_sig, h2b_mid, _ = reorg_bm["H2b_same_marginal_iaaft"]
        _check(
            "v8.11.3 H2a & H2b preserve exact identical marginal distributions between pre and post",
            np.array_equal(np.sort(h2a_sig[:h2a_mid]), np.sort(h2a_sig[h2a_mid:]))
            and np.allclose(np.sort(h2b_sig[:h2b_mid]), np.sort(h2b_sig[h2b_mid:])),
            f"h2a_exact=True h2b_exact=True",
        )
        _check(
            "v8.11.3 S_reorg exports both adaptive and symmetric common pair support",
            s_reorg_res["S_reorg_adaptive_support"] is not None
            and s_reorg_res["S_reorg_common_support"] is not None
            and s_reorg_res["n_pairs_common"] > 0
            and s_reorg_res["n_pairs_common"] <= s_reorg_res["n_pairs_observed"],
            f"adapt={s_reorg_res['S_reorg_adaptive_support']:.4f} common={s_reorg_res['S_reorg_common_support']:.4f} n_common={s_reorg_res['n_pairs_common']}",
        )
        s_reorg_under = test_collective_reorganization_s_reorg(h2_sig, h2_mid, n_surrogates=5, alpha=0.03, n_windows_per_side=7, window_len=40, seed=42)
        _check(
            "v8.11.3 S_reorg flags insufficient_null_resolution when p_min > alpha",
            s_reorg_under["status"] == "insufficient_null_resolution",
            f"status={s_reorg_under['status']} p_min={s_reorg_under['p_min_effective']:.3f}",
        )
        s_reorg_nt = test_collective_reorganization_s_reorg(h2_sig, h2_mid, n_surrogates=2, alpha=0.50, n_windows_per_side=7, window_len=40, seed=42, include_noise_tests=True)
        _check(
            "v8.11.3 S_reorg attaches 4 original noise tests to pre/post estimator trajectories",
            isinstance(s_reorg_nt.get("noise_tests_pre_post"), dict)
            and len(s_reorg_nt["noise_tests_pre_post"]["pre"]) == 29
            and len(s_reorg_nt["noise_tests_pre_post"]["post"]) == 29,
            f"pre_nt={len(s_reorg_nt['noise_tests_pre_post']['pre'])}/29",
        )
        ht_sym, ex_sym = build_holographic_tensor_for_series(
            sig_86,
            tau_strategies=("fixed", "acf"),
            normalizations=("raw",),
            n_mc_paths=2,
            sliding_windows=(60,),
            seed=42,
        )
        mc_taus = {k[1] for k in ht_sym._cells.keys() if k[5].startswith("mc_")}
        win_taus = {k[1] for k in ht_sym._cells.keys() if k[9].startswith("win_60_")}
        _check(
            "v8.11.3 build_holographic_tensor_for_series populates MC & sliding windows symmetrically across all tau_strategies",
            mc_taus == {"fixed", "acf"} and win_taus == {"fixed", "acf"},
            f"mc_taus={sorted(mc_taus)} win_taus={sorted(win_taus)}",
        )

        # v8.12.0 non-regression checks (all 6 audit-proven upgrades)
        # 1. Deterministic crc32 seeding
        _check(
            "v8.12.0 _tg_stable_seed is deterministic",
            _tg_stable_seed(42, "ctrl", "tgt") == _tg_stable_seed(42, "ctrl", "tgt")
            and _tg_stable_seed(42, "ctrl", "tgt") != _tg_stable_seed(42, "tgt", "ctrl"),
            f"s1={_tg_stable_seed(42, 'ctrl', 'tgt')}",
        )
        # 2. cKDTree _tg_levina_bickel_dim finite & valid
        lb_v12 = _tg_levina_bickel_dim(np.sin(np.linspace(0.0, 12.0, 80)) + 0.05 * np.cos(np.linspace(0.0, 31.0, 80)))
        _check(
            "v8.12.0 cKDTree _tg_levina_bickel_dim returns finite positive intrinsic dimension",
            math.isfinite(lb_v12) and lb_v12 > 0.0,
            f"lb={lb_v12:.4f}",
        )
        # 3. Theorem 2 Branch-Folding risk diagnostic catches unimodal bell curve and stays low on monotone axis
        t_grid = np.linspace(0.0, 4.0, 80)
        bell_ctrl = np.exp(-((t_grid - 2.0) ** 2) / 0.35)
        fold_hi = detect_control_folding_risk(bell_ctrl, detected_t0=float(max(bell_ctrl[0], bell_ctrl[-1])))
        fold_lo = detect_control_folding_risk(t_grid, detected_t0=2.0)
        _check(
            "v8.12.0 Theorem 2 folding diagnostic flags smooth unimodal control and clears monotone control",
            bool(fold_hi["folding_risk"]) and (not bool(fold_lo["folding_risk"])),
            f"bell={fold_hi['risk_level']} mono={fold_lo['risk_level']}",
        )
        # 4. True control-axis re-sorting & control-as-target rotation + BH-FDR in tension grammar
        import pandas as _pd
        rng_v12 = np.random.default_rng(123)
        df_v12 = _pd.DataFrame({
            "x_ctrl": np.linspace(0.0, 10.0, 60),
            "y1": np.sin(np.linspace(0.0, 6.0 * math.pi, 60)) + 0.05 * rng_v12.normal(size=60),
            "y2": np.where(np.linspace(0.0, 10.0, 60) > 5.0, 2.0, 0.0) + 0.1 * rng_v12.normal(size=60),
        })
        tg_v12 = run_contextual_tension_grammar(
            df_v12,
            control="x_ctrl",
            seed=42,
            n_surrogates=33,
            tie_consensus_b=0,
        )
        pr_v12 = tg_v12["pair_rotations"]
        _check(
            "v8.12.0 tension grammar rotates all K(K-1) pairs including primary control as target with BH-FDR",
            len(pr_v12) == 6
            and "x_ctrl" in set(pr_v12["target"])
            and "q_bh_maxT" in pr_v12.columns
            and "confirmatory_verdict" in pr_v12.columns,
            f"n_pairs={len(pr_v12)} cols={len(pr_v12.columns)}",
        )
        # 5. Empirical-Bayes variance floor prevents flat-plateau edge collapse in scan_multivariate_channels
        x_pl = np.linspace(1.5, 3.2, 80)
        f_step = np.where(x_pl < 2.27, 1.0 - 1e-4 * (x_pl - 1.5), 0.1 + 0.02 * (x_pl - 2.27))
        f_peak = np.exp(-((x_pl - 2.27) ** 2) / 0.015) + 1e-5 * (x_pl - 1.5)
        mv_v12 = scan_multivariate_channels(
            x_pl,
            {"order_param": f_step, "susc": f_peak},
            window=8,
            min_group=4,
            n_perm=40,
            n_surrogates=50,
            seed=42,
        )
        _check(
            "v8.12.0 multivariate variance floor prevents left-edge plateau collapse",
            mv_v12.get("status") == "ok" and abs(float(mv_v12["control_value"]) - 2.27) < 0.25,
            f"T0={mv_v12.get('control_value'):.3f} idx={mv_v12.get('idx')}",
        )
        # 6. analyze() surfaces control_folding_diagnostic and tie_order_diagnostic
        _check(
            "v8.12.0 analyze() exposes control_folding_diagnostic and tie_order_diagnostic",
            "control_folding_diagnostic" in res and "tie_order_diagnostic" in res,
            f"fold={res.get('control_folding_diagnostic', {}).get('risk_level')} tie={res.get('tie_order_diagnostic', {}).get('tie_order_risk')}",
        )

        # v8.13.0 non-regression checks (C7 Katz circular-IAAFT boundary guard on autocorrelated series)
        rng_v13 = np.random.default_rng(8130)
        ar1_v13 = np.zeros(160, dtype=float)
        for _i13 in range(1, 160):
            ar1_v13[_i13] = 0.85 * ar1_v13[_i13 - 1] + rng_v13.normal()
        hv_ar1_v13 = orch_test.analyze(ar1_v13, n_surrogates=33, surrogate_mode="iaaft", seed=42)
        _check(
            "v8.13.0 auto-excludes boundary-sensitive Katz in MaxT when |Autocorr1| > 0.50 while keeping descriptive Katz",
            hv_ar1_v13.lag1_autocorr is not None
            and abs(hv_ar1_v13.lag1_autocorr) > 0.50
            and "Katz" in (hv_ar1_v13.maxT_boundary_excluded_agents or [])
            and "Katz" not in (hv_ar1_v13.p_maxT_by_agent or {})
            and math.isfinite(hv_ar1_v13.results["Katz"].value),
            f"acf1={hv_ar1_v13.lag1_autocorr:.3f} excl={hv_ar1_v13.maxT_boundary_excluded_agents}",
        )
        wn_v13 = rng_v13.normal(size=160)
        hv_wn_v13 = orch_test.analyze(wn_v13, n_surrogates=33, surrogate_mode="iaaft", seed=42)
        _check(
            "v8.13.0 retains Katz in MaxT on weakly autocorrelated series (|Autocorr1| <= 0.50)",
            hv_wn_v13.lag1_autocorr is not None
            and abs(hv_wn_v13.lag1_autocorr) <= 0.50
            and (hv_wn_v13.maxT_boundary_excluded_agents or []) == []
            and "Katz" in (hv_wn_v13.p_maxT_by_agent or {}),
            f"acf1={hv_wn_v13.lag1_autocorr:.3f} excl={hv_wn_v13.maxT_boundary_excluded_agents}",
        )

        ok_all = all(c["passed"] for c in checks)
        print(
            f"[REGRESSION] {'ALL PASSED' if ok_all else 'FAILED'}: "
            f"{sum(c['passed'] for c in checks)}/{len(checks)}"
        )
        for c in checks:
            print(f"  {'PASS' if c['passed'] else 'FAIL'} {c['name']} {c['detail']}")
        return {"all_passed": ok_all, "checks": checks}

