"""Command-line interface for UNIVERSAL_LOG."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

# --- internal package imports ---
from .config import UniversalConfig, VERSION
from .data import generate_example_csv, load_universal_dataset
from .agents import MultiAgentOrchestrator, _rk4_rossler, audit_iaaft_spectral_leakage, compare_iaaft_projections
from .estimators import ESTIMATORS
from .tension_grammar import run_contextual_tension_grammar
from .benchmarks import audit_29_agents_fpr_and_power, run_ablation_benchmark
from .pipeline import DEFAULT_ROUTING_GATES, analyze
from .roles import _fmt_num, recommend_column_roles, scan_all_targets
from .convergence import run_iaaft_convergence_matrix
from .calibration import validate_maxT_calibration
from .regression import run_regression_tests
# --- end internal package imports ---

import argparse
from typing import Any, List, Optional



def describe_limits() -> str:
    """Return a human-readable summary of frozen gates, stubs, and non-claims."""
    lines = [
        f"UNIVERSAL_LOG {VERSION} — frozen limits and non-claims",
        "",
        "Routing gates (DEFAULT_ROUTING_GATES):",
    ]
    for k, v in DEFAULT_ROUTING_GATES.items():
        lines.append(f"  {k} = {v}")
    n_stubs = 0
    lines += [
        "",
        f"Estimators registered: {len(ESTIMATORS)} total "
        f"(all {len(ESTIMATORS)} active, 0 stubs; Danco uses angular-corrected MLE intrinsic dimension; "
        f"PersistentHomology uses ripser if installed else autonomous H0_UnionFind; "
        f"13 unique dimension estimators evaluated in default L5 contrast; {n_stubs} stubs total).",
        "Surrogate null: Kendall/Marriott-Pope bias-corrected AR(1), integrated ARIMA(1,1,0) when phi_within >= 0.75 and phi_diff1 >= 0.25, "
        "and pipeline-matched raw-to-volatility surrogates (vol_arima_0_1_0 / vol_arima_1_1_0 / vol_ar1) on volatility_shift.",
        "Grading: compound falsification failure (AR/ARIMA + unstable/WF/white-noise/split-half, or unstable + opposite split-half) drops to Grade D.",
        "Multi-regime (v7.7.0): two-pass binary segmentation + isolated adjacent-regime Marriott-Pope AR(1)/ARIMA(1,1,0) surrogate pruning with Holm-Bonferroni correction and smooth-trend jump guard (separate from single-threshold A-D grade).",
        "Multivariate surrogate (v7.8.0 + v8.12.0): Cholesky-coupled Marriott-Pope AR(1)/ARIMA(1,1,0) surrogate null preserving both per-channel temporal autocorrelation and K x K instantaneous cross-channel innovation covariance, stabilized with empirical-Bayes variance floor (eta=0.10) to prevent flat-plateau edge collapse.",
        "v8.12.0 Contextual Tension Grammar & Diagnostics: true control-axis re-sorting across all K(K-1) Control x Target rotations (including control rotated into target), deterministic zlib.crc32 seeding, O(n log n) cKDTree Levina-Bickel, confirmatory p_maxT_global FWER + inter-pair BH-FDR (q_bh_maxT), Proposition 2 Branch-Folding risk diagnostic, and automatic B=20 within-tie-block consensus on quantized axes (unique_ratio < 0.60).",
        "v8.13.0 Autocorrelated IAAFT Boundary Guard (C7): compute_maxT_global_pvalue() automatically excludes iaaft_boundary_sensitive agents (Katz) when observed |Autocorr1| > 0.50 under circular IAAFT surrogates (while preserving Katz in descriptive Voie 2 outputs and retaining Katz on weakly autocorrelated series).",
        "Reliability & invariance (v7.9.0-v7.9.2): P3 canonical numeric values_hash (column-rename & input-format invariant grades across pandas 2.x/3.x), B=100 vectorized white-noise/shuffled nulls, physical-axis OLS slope_break with smooth quadratic curvature null (H0_quad) and physical-axis two_lines_x within-regime AR(1) detrending, strictly causal end-to-end walk-forward for fixed retained observations and split boundaries (per-split window, detector channel, preprocessing, and threshold selected on the past prefix only), and deduplicated L6 prediction gating with pre-holdout L7 segment boundaries & candidate pairs frozen before opening the last segment.",
        "T_log: permutation-calibrated diagnostic, n_perm=25 -> p-value floor 1/26 ~= 0.0385 "
        "(resolution limit, not proof).",
        "T_log never changes the A/B/C/D grade.",
        "",
        "Non-claims: detection + falsification only. NOT causal proof, NOT medical diagnosis, "
        "NOT financial advice.",
        "Any threshold (even Grade A) requires independent replication before action.",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> Any:
    """Parse CLI arguments and dispatch analysis, demo, or regression self-test."""
    ap = argparse.ArgumentParser(
        description=f"UNIVERSAL_LOG ({VERSION}) — Domain-agnostic threshold detection & falsification."
    )
    ap.add_argument("--input", type=str, default=None, help="Input CSV, Parquet, or JSON file.")
    ap.add_argument(
        "--describe-limits",
        action="store_true",
        help="Print frozen gates, placeholders, and non-claims, then exit.",
    )
    ap.add_argument(
        "--control",
        type=str,
        default=None,
        help="Ordered control column name (auto-inferred if omitted).",
    )
    ap.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target variable column name (auto-inferred if omitted).",
    )
    ap.add_argument(
        "--mode",
        type=str,
        default="fast",
        choices=["fast", "robust", "full"],
        help="Sampling intensity preset.",
    )
    ap.add_argument(
        "--detection-mode",
        type=str,
        default="auto",
        choices=["auto", "mean"],
        help="'auto' evaluates structural channels (jump/slope/vol) alongside level shifts; 'mean' restricts primary scan to level shift.",
    )
    ap.add_argument(
        "--output",
        type=str,
        default="./results_v7",
        help="Output directory for results.json, thresholds.csv, report.txt, and report.html.",
    )
    ap.add_argument(
        "--demo",
        type=str,
        default=None,
        choices=["step", "logistic", "null"],
        help="Generate and analyze a synthetic domain-free demo dataset.",
    )
    ap.add_argument(
        "--harmonic-ablation",
        action="store_true",
        help="Run comparative harmonic-jitter ablation test (P4).",
    )
    ap.add_argument(
        "--complexity-diagnostics",
        action="store_true",
        help="Enable exploratory 29-estimator complexity (L5 T_log) and L7 sliding interactions.",
    )
    ap.add_argument(
        "--full-validation",
        action="store_true",
        help="Run the heavy 3-cohort segmented MC + trajectory validation suite.",
    )
    ap.add_argument("--agents-demo", action="store_true", help="Run 29-agent Voie 2 demo")
    ap.add_argument("--profile-agents", action="store_true", help="Profile runtime (ms) of all 29 estimator agents")
    ap.add_argument("--inspect-columns", action="store_true", help="Recommend control / target / flux roles for every column")
    ap.add_argument("--scan-all-targets", action="store_true", help="Evaluate every eligible column as target without collapsing to one")
    ap.add_argument("--tension-grammar", action="store_true", help="Run domain-agnostic contextual tension grammar with leave-one-context-flux ablation."),
    ap.add_argument("--benchmark-ablation", action="store_true", help="Run reproducible threshold d0 & baseline ablation benchmark")
    ap.add_argument("--audit-29-agents", action="store_true", help="Audit FPR & power of all 29 agents with BH-FDR (100 seeds, 99 IAAFT)")
    ap.add_argument("--audit-spectral-leakage", action="store_true", help="Audit IAAFT FFT amplitude leakage vs agent surrogate values")
    ap.add_argument("--compare-iaaft", action="store_true", help="Compare amplitude-exact vs spectrum-exact adaptive IAAFT projections")
    ap.add_argument("--iaaft-matrix", action="store_true", help="Run P1-A IAAFT convergence matrix on Rossler")
    ap.add_argument("--validate-maxt", action="store_true", help="Run confirmatory H0 calibration of MaxT (configurable seeds/surrogates/workers/checkpoint)")
    ap.add_argument("--n-seeds", type=int, default=200, help="Number of independent seeds per system for --validate-maxt (default: 200).")
    ap.add_argument("--n-surrogates", type=int, default=199, help="Number of IAAFT surrogates per trial for --validate-maxt (default: 199).")
    ap.add_argument("--workers", type=int, default=1, help="Parallel worker processes for --validate-maxt (default: 1).")
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="Directory for per-trial checkpoint/resume during --validate-maxt.")
    ap.add_argument("--systems", type=str, default="white_noise,ar1_085", help="Comma-separated H0 systems for --validate-maxt.")
    ap.add_argument("--profile", choices=["fast_exploration", "full_scientific"], default="fast_exploration", help="Conservation profile for --validate-maxt.")
    ap.add_argument("--tau-strategy", choices=["fixed", "acf", "ami"], default="fixed", help="Embedding lag strategy (default: fixed tau=1)")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run the built-in non-regression test suite.",
    )
    ap.add_argument(
        "--no-multi-regime",
        action="store_true",
        help="Disable calibrated falsified multi-regime segmentation (enabled by default in v7.7.0).",
    )
    ap.add_argument(
        "--max-breaks",
        type=int,
        default=4,
        help="Maximum candidate breakpoints for calibrated multi-regime detection (default: 4).",
    )
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--quiet", action="store_true", help="Suppress verbose console output.")

    args = ap.parse_args(argv)
    cfg = UniversalConfig(
        mode=args.mode,
        seed=args.seed,
        output_dir=args.output,
        harmonic_ablation=args.harmonic_ablation,
        run_complexity_diagnostics=args.complexity_diagnostics,
        run_estimator_validation=args.full_validation,
        run_multi_regime=not args.no_multi_regime,
        multi_regime_max_breaks=int(args.max_breaks),
        detection_mode=args.detection_mode,
        verbose=not args.quiet,
    )

    if args.describe_limits:
        print(describe_limits())
        return None

    if getattr(args, "agents_demo", False):
        orch = MultiAgentOrchestrator(max_workers=4)
        rng_d = np.random.default_rng(7)
        t_d = np.linspace(0, 8 * np.pi, 400)
        for lbl, sg in {"sine_pure": np.sin(t_d), "white_noise": rng_d.normal(0.0, 1.0, 400)}.items():
            hv = orch.analyze(sg, n_surrogates=9, surrogate_mode="iaaft")
            print(f"[VOIE 2] {lbl}: d_sat={hv.d_sat:.2f} d_crit={hv.d_crit:.2f} d_div={hv.d_div:.2f} gap={hv.tension_gap:.2f} -> {hv.regime_signature}")
        return 0
    if getattr(args, "inspect_columns", False):
        if not args.input:
            ap.error("--inspect-columns requires --input")
        df_ic = pd.read_csv(args.input)
        roles_ic = recommend_column_roles(df_ic)
        print(f"[COLUMN ROLES] control_rec={roles_ic['recommended_control']} | targets_rec={roles_ic['recommended_targets']}")
        for r in roles_ic["columns"]:
            print(
                f"  {r['column']:18s} | role={r['suggested_role']:22s} | "
                f"d_sat={_fmt_num(r['d_sat'])} d_crit={_fmt_num(r['d_crit'])} d_div={_fmt_num(r['d_div'])} "
                f"gap={_fmt_num(r['tension_gap'])} | {r['reason']}"
            )
        return 0
    if getattr(args, "scan_all_targets", False):
        if not args.input:
            ap.error("--scan-all-targets requires --input")
        df_st = pd.read_csv(args.input)
        res_st = scan_all_targets(df_st, control=args.control, mode=args.mode, seed=args.seed)
        print(f"[MULTI-TARGET SCAN] control={res_st['control_used']} | n_targets={len(res_st['targets_evaluated'])}")
        for row in res_st["targets_evaluated"]:
            print(
                f"  {row['target']:18s} | Grade={row['grade']} | det={str(row['detector']):18s} | "
                f"T0={_fmt_num(row['T0'])} d={_fmt_num(row['cohen_d'])} p_adj={_fmt_num(row['p_adj'], 4)} | "
                f"sat={_fmt_num(row['d_sat'])} crit={_fmt_num(row['d_crit'])} div={_fmt_num(row['d_div'])} "
                f"gap={_fmt_num(row['tension_gap'])} ({row['regime_signature']})"
            )
        return 0
    if getattr(args, "tension_grammar", False):
        if not args.input:
            ap.error("--tension-grammar requires --input")
        df_tg = pd.read_csv(args.input)
        n_surr_tg = int(args.n_surrogates) if "--n-surrogates" in (argv or []) else 33
        result_tg = run_contextual_tension_grammar(
            df_tg,
            control=args.control,
            target=args.target,
            seed=args.seed,
            n_surrogates=n_surr_tg,
            output_dir=args.output,
        )
        print(json.dumps({
            "status": result_tg["status"],
            "version": result_tg.get("version"),
            "n_targets": result_tg["n_targets"],
            "n_pair_rotations": result_tg["n_pair_rotations"],
            "n_surrogates": result_tg["n_surrogates"],
            "verdict_distribution_full": result_tg["verdict_distribution_full"],
            "confirmatory_distribution_full": result_tg["confirmatory_distribution_full"],
            "confirmatory_distribution_rotations": result_tg["confirmatory_distribution_rotations"],
            "n_bh_fdr_significant_pairs": result_tg["n_bh_fdr_significant_pairs"],
            "ablation_transformation_counts": result_tg["ablation_transformation_counts"],
            "ablation_change_rate": result_tg["ablation_change_rate"],
            "confirmatory_ablation_change_rate": result_tg["confirmatory_ablation_change_rate"],
        }, indent=2, default=str))
        return 0
    if getattr(args, "validate_maxt", False):
        sys_list = tuple(s.strip() for s in str(args.systems).split(",") if s.strip()) or ("white_noise", "ar1_085")
        cal = validate_maxT_calibration(
            n_seeds=int(args.n_seeds),
            n_surrogates=int(args.n_surrogates),
            alpha_levels=(0.01, 0.03, 0.05),
            seed=args.seed,
            systems=sys_list,
            n_workers=int(args.workers),
            checkpoint_dir=args.checkpoint_dir,
            tau_strategy=args.tau_strategy,
            profile=args.profile,
        )
        print(
            f"[MAXT H0 CALIBRATION v8.11.0] profile={cal['profile']} seeds={cal['n_seeds_requested']} surr={cal['n_surrogates']} "
            f"workers={cal['n_workers']} systems={list(cal['summary'].keys())}"
        )
        for sn, lvls in cal["summary"].items():
            for af, info in lvls.items():
                print(
                    f"  {sn:12s} | alpha={af:.2f} | emp_rate={info['empirical_rejection_rate']*100:5.2f}% "
                    f"({info['n_rejected']}/{info['n_seeds_valid']}) "
                    f"| fail={info['protocol_failure_rate']*100:4.1f}% "
                    f"| Wilson95=[{info['wilson_95_lower']*100:4.2f}%, {info['wilson_95_upper']*100:4.2f}%]"
                )
        return 0
    if getattr(args, "iaaft_matrix", False):
        mat = run_iaaft_convergence_matrix(
            seed=args.seed,
            n_seeds=5,
            sizes=(300,),
            max_iters=(15, 50, 100, 250),
            tol_ffts=(1e-3, 1e-4),
            snrs_db=(15.0, 8.0),
            systems=("rossler",),
        )
        print(f"[P1-A IAAFT CONVERGENCE MATRIX] configs={mat['n_configs']}")
        for row in mat["summary"]:
            print(
                f"  {row['system']} n={row['n']} snr={row['snr_db']} max_iter={row['max_iter']:3d} tol={row['tol_fft']:.0e} | "
                f"eps_fft={row['eps_fft_mean']:.5f} eps_centered={row['eps_fft_centered_mean']:.5f} iters={row['mean_iters']:.1f}"
            )
        return 0
    if getattr(args, "compare_iaaft", False):
        rg_c = np.random.default_rng(args.seed)
        ross_c = _rk4_rossler(n=300, seed=args.seed) + rg_c.normal(0.0, 10.0 ** (-15.0 / 20.0), 300)
        cmp_res = compare_iaaft_projections(ross_c, n_surrogates=99, seed=args.seed)
        cs = cmp_res["convergence_summary"]
        print(f"[IAAFT PROJECTIONS: rossler_rk4_15db] mean_iter={cs['mean_iterations']:.1f} stops={cs['stop_reasons']} eps_fft={cs['mean_eps_fft_final']:.5f}")
        for an in ("PCA_Participation", "Higuchi", "Katz", "LevinaBickel", "SampleEn", "PermutationEntropy"):
            if an in cmp_res["agent_comparison"]:
                d = cmp_res["agent_comparison"][an]
                print(f"  {an:20s} | obs={d['observed']:.3f} | amp_mu={d['amp_mean']:.3f} | spec_mu={d['spec_mean']:.3f} | rho={d['spearman_amp_vs_spec']:+.3f}")
        return 0
    if getattr(args, "audit_spectral_leakage", False):
        lk = audit_iaaft_spectral_leakage(seed=args.seed)
        for lbl, info in lk.items():
            print(f"[IAAFT SPECTRAL LEAKAGE] {lbl} | mean_eps_fft={info['mean_eps_fft']:.5f} max={info['max_eps_fft']:.5f}")
            for an, ad in info["agents"].items():
                print(f"  {an:22s} | p_vs_null={ad['p_vs_null']:.3f} | spearman(eps_fft, val)={ad['spearman_rho_eps_fft']:+.3f} (p={ad['spearman_p']:.3f})")
        return 0
    if getattr(args, "audit_29_agents", False):
        au = audit_29_agents_fpr_and_power(seed=args.seed)
        print(f"[29-AGENT AUDIT] n={au['n']} seeds={au['n_seeds']} surr={au['n_surr']} alpha={au['alpha']}")
        sm = au["summary"]
        for an in sm["ar2_warm300"].keys():
            cal_flag = "" if sm["ar2_warm300"][an]["iaaft_calibratable"] else " [NON-IAAFT-CAL]"
            print(
                f"  {an:22s} | WN={sm['white_noise'][an]['raw_rate']*100:5.1f}% | "
                f"AR2={sm['ar2_warm300'][an]['raw_rate']*100:5.1f}% (BH:{sm['ar2_warm300'][an]['bh_rate']*100:4.1f}%) | "
                f"Rossler15dB={sm['rossler_15db'][an]['raw_rate']*100:5.1f}% (BH:{sm['rossler_15db'][an]['bh_rate']*100:4.1f}%) | "
                f"Henon15dB={sm['henon_15db'][an]['raw_rate']*100:5.1f}%{cal_flag}"
            )
        return 0
    if getattr(args, "benchmark_ablation", False):
        bm = run_ablation_benchmark(seed=args.seed)
        print(f"[HARDENED ABLATION BENCHMARK] seed={bm['seed']} trials={bm['n_trials']} iaaft_trials={bm['iaaft_trials']} n_surr={bm['n_surrogates']}")
        for n_sz, d in bm["by_size"].items():
            aucs = d["aucs_det_vs_stoch"]
            print(
                f"  n={n_sz:4d} | AUC(PermEn={aucs['PermEn']:.3f}, Hurst={aucs['Hurst']:.3f}, "
                f"d_sat={aucs['d_sat']:.3f}, d_crit={aucs['d_crit']:.3f}, d_div={aucs['d_div']:.3f}, "
                f"gap={aucs['tension_gap']:.3f})"
            )
            acc_str = " ".join(f"d0={k}:{v:.2f}" for k, v in d["d0_accuracy_det_vs_stoch"].items())
            print(f"         d0 Acc(Det/Stoch): {acc_str}")
        print(f"  [IAAFT Empirical Rejection Rate (n=300, {bm['n_surrogates']} surrogates, p<=0.03 over {bm['iaaft_trials']} seeds)]")
        for sn, ia in bm["iaaft_nonlinearity_audit"].items():
            print(f"    {sn:20s} [{ia.get('category', ''):15s}] | NONLINEAR_STRUCTURE={ia['nonlinear_rate']*100:5.1f}% | PermEn_p<=0.03={ia['perm_p03_rate']*100:5.1f}% | Levina_p<=0.03={ia['levina_p03_rate']*100:5.1f}%")
        print("  [Lorenz63 SNR Power Curve (n=500, 50 seeds, 99 IAAFT, p<=0.03)]")
        for n_snr, curve in bm["snr_sweep"].items():
            c_str = " | ".join(f"{db}dB:{rate*100:.0f}%" for db, rate in curve.items())
            print(f"    {n_snr:8s}: {c_str}")
        if "mcnemar_10db" in bm:
            for k_mc, (b01, b10) in bm["mcnemar_10db"].items():
                chi2 = ((abs(b01 - b10) - 1.0) ** 2 / (b01 + b10)) if (b01 + b10) > 0 else 0.0
                print(f"    McNemar@10dB {k_mc}: discordant=({b01},{b10}) chi2={chi2:.2f}")
        print("  [Non-Stationary IAAFT Rejection Rate (n=300, p<=0.03)]")
        for ns_n, ns_r in bm["nonstationary_audit"].items():
            print(f"    {ns_n:20s}: {ns_r*100:5.1f}%")
        if "tau_fpr_power" in bm:
            print(f"  [FPR & Power Matrix across tau protocols (n=400, {bm['iaaft_trials']} seeds, {bm['n_surrogates']} IAAFT, p<=0.03)]")
            for sn, mp in bm["tau_fpr_power"].items():
                print(
                    f"    {sn:14s} | tau=1:{mp['tau=1']*100:5.1f}% | tau=acf:{mp['tau=acf']*100:5.1f}% | "
                    f"tau=ami(cond):{mp['tau=ami']*100:5.1f}% | tau=ami(sym):{mp['tau=ami_sym']*100:5.1f}%"
                )
        return 0
    if getattr(args, "profile_agents", False):
        orch = MultiAgentOrchestrator(max_workers=1)
        if args.input:
            df_p = pd.read_csv(args.input)
            ds_p = load_universal_dataset(df_p, control=args.control, target=args.target)
            sig_p = ds_p.target
            lbl_p = f"{args.input} (n={len(sig_p)})"
        else:
            sig_p = np.random.default_rng(7).normal(0.0, 1.0, 400)
            lbl_p = "synthetic_white_noise (n=400)"
        hv = orch.analyze(sig_p, n_surrogates=0)
        print(f"[PROFILE 29 AGENTS] {lbl_p} | d_sat={hv.d_sat:.2f} d_crit={hv.d_crit:.2f} d_div={hv.d_div:.2f} gap={hv.tension_gap:.2f} -> {hv.regime_signature}")
        for r in sorted(hv.results.values(), key=lambda x: x.runtime_ms, reverse=True):
            print(f"  {r.name:22s} | {r.tlog_class.value:15s} | {r.status:10s} | {r.runtime_ms:6.2f} ms | val={r.value:.4f}")
        return 0
    if args.self_test:
        res = run_regression_tests()
        if not res.get("all_passed"):
            raise SystemExit(1)
        return res

    if args.demo:
        path = generate_example_csv(args.demo, f"./demo_{args.demo}.csv", seed=args.seed)
        if cfg.verbose:
            print(f"[DEMO {args.demo}] generated: {path}", flush=True)
        return analyze(path, config=cfg, output_dir=args.output)

    if not args.input:
        ap.error("--input is required (or specify --demo step|logistic|null or --self-test)")

    return analyze(
        args.input,
        control=args.control,
        target=args.target,
        config=cfg,
        output_dir=args.output,
    )


def cli_entry(argv: Optional[List[str]] = None) -> int:
    """Console-script entry point returning an integer exit code (0 on success).

    Preserves ``main()`` returning the Python result dictionary for API callers while
    ensuring ``universal-log`` installed via ``pyproject.toml`` exits with status 0.
    """
    main(argv)
    return 0


