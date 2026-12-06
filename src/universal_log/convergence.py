from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
import json
import math
import numpy as np
import pandas as pd
import tempfile

# --- internal package imports ---
from .config import UniversalConfig
from .agents import MultiAgentOrchestrator, SharedSignalContext, _rk4_rossler, generate_surrogate, generate_surrogate_iaaft_adaptive
from .detection import _deseasonalize_fft_dominant, _local_linear_stats_vec, _scan_max_d, _volatility_deviation_series
from .diagnostics import _four_noise_tests
from .pipeline import analyze
# --- end internal package imports ---


def run_iaaft_convergence_matrix(
    seed: int = 42,
    n_seeds: int = 5,
    sizes: Sequence[int] = (100, 300, 800),
    max_iters: Sequence[int] = (15, 50, 100, 250),
    tol_ffts: Sequence[float] = (1e-2, 1e-3, 1e-4),
    snrs_db: Sequence[float] = (float("inf"), 15.0, 8.0, 3.0),
    systems: Sequence[str] = ("white_noise", "ar1_085", "rossler", "henon"),
) -> Dict[str, Any]:
    """P1-A: Matrice de convergence IAAFT (eps_fft complet/centré/bandes, itérations, stop_reason)."""
    results: List[Dict[str, Any]] = []

    def _gen_sys(name: str, n: int, s: int) -> np.ndarray:
        rg = np.random.default_rng(s)
        if name == "white_noise":
            return rg.normal(0.0, 1.0, n)
        if name == "ar1_085":
            a = np.zeros(n)
            for i in range(1, n):
                a[i] = 0.85 * a[i - 1] + rg.normal(0.0, 0.4)
            return a
        if name == "rossler":
            return _rk4_rossler(n=n, seed=s)
        if name == "henon":
            xh, yh = 0.1 + rg.normal(0, 0.01), 0.1
            for _ in range(100):
                xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
            out = np.zeros(n)
            for i in range(n):
                xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
                out[i] = xh
            return (out - out.mean()) / max(float(out.std()), 1e-9)
        return rg.normal(0.0, 1.0, n)

    for sname in systems:
        for n_sz in sizes:
            for snr in snrs_db:
                for tr in range(n_seeds):
                    s_tr = int(seed + 50000 + tr * 101 + (sum(ord(c) for c in sname) * 17 + n_sz) % 10000)
                    sig = _gen_sys(sname, int(n_sz), s_tr)
                    if math.isfinite(snr):
                        sig = sig + np.random.default_rng(s_tr + 1).normal(0.0, 10.0 ** (-snr / 20.0), int(n_sz))
                    for mi in max_iters:
                        for tol in tol_ffts:
                            rng_s = np.random.default_rng(s_tr + 2)
                            _, diag = generate_surrogate_iaaft_adaptive(
                                sig, rng_s, max_iter=int(mi), tol_fft=float(tol), return_projections=False
                            )
                            results.append({
                                "system": sname,
                                "n": int(n_sz),
                                "snr_db": snr if math.isfinite(snr) else "clean",
                                "seed": s_tr,
                                "max_iter": int(mi),
                                "tol_fft": float(tol),
                                "n_iterations": diag.n_iterations,
                                "stop_reason": diag.stop_reason,
                                "eps_fft_final": diag.eps_fft_final,
                                "eps_fft_best": diag.eps_fft_best,
                                "eps_fft_centered": diag.eps_fft_centered_final,
                                "eps_band_low": diag.eps_fft_band_low,
                                "eps_band_mid": diag.eps_fft_band_mid,
                                "eps_band_high": diag.eps_fft_band_high,
                                "eps_rank_spectrum": diag.eps_rank_spectrum,
                            })

    df_res = pd.DataFrame(results)
    summary = (
        df_res.groupby(["system", "n", "snr_db", "max_iter", "tol_fft"], dropna=False)
        .agg(
            eps_fft_mean=("eps_fft_final", "mean"),
            eps_fft_centered_mean=("eps_fft_centered", "mean"),
            mean_iters=("n_iterations", "mean"),
        )
        .reset_index()
    )
    return {"n_configs": len(results), "raw": results, "summary": summary.to_dict(orient="records")}


TRAJECTORY_STATUS_TAXONOMY = (
    "ok", "constant", "all_zero", "insufficient_data", "non_finite", "fragmented", "not_applicable", "error"
)


def _trajectory_diagnostics(traj: np.ndarray) -> Dict[str, Any]:
    n = int(traj.size)
    fin = np.isfinite(traj)
    n_fin = int(fin.sum())
    out: Dict[str, Any] = {
        "n_points": n,
        "n_finite": n_fin,
        "finite_fraction": float(n_fin / max(n, 1)),
        "finite_mask": fin.astype(np.int8).tolist(),
        "longest_contiguous_run": 0,
        "n_gaps": 0,
        "is_contiguous": bool(n_fin == n),
    }
    if n_fin == 0:
        out["status"] = "non_finite"
        return out
    vals = traj[fin]
    best = cur = gaps = 0
    seen = False
    for ok in fin:
        if ok:
            cur += 1
            best = max(best, cur)
            seen = True
        else:
            if seen:
                gaps += 1
            cur = 0
    out["longest_contiguous_run"] = int(best)
    out["n_gaps"] = int(gaps)
    if n_fin < 8:
        out["status"] = "insufficient_data"
    elif np.all(vals == 0.0):
        out["status"] = "all_zero"
    elif float(np.std(vals)) <= 1e-12:
        out["status"] = "constant"
    elif n_fin < n:
        out["status"] = "fragmented"
    else:
        out["status"] = "ok"
    return out


def _longest_finite_run(traj: np.ndarray) -> np.ndarray:
    fin = np.isfinite(traj)
    best_a = best_b = 0
    a = -1
    for i in range(traj.size + 1):
        ok = i < traj.size and bool(fin[i])
        if ok and a < 0:
            a = i
        elif not ok and a >= 0:
            if i - a > best_b - best_a:
                best_a, best_b = a, i
            a = -1
    return traj[best_a:best_b] if best_b > best_a else np.array([], dtype=float)


def apply_four_noise_tests_per_estimator(
    series: np.ndarray,
    window: int = 60,
    step: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """P1-B v8.10.4: 4 tests originaux sur les 29 trajectoires brutes avec statuts granulaires."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    win = max(20, min(int(window), max(20, n // 3)))
    stp = max(1, int(step))
    if n < win + stp:
        return {"status": "insufficient_data", "n_estimators": 0, "per_estimator": {}}

    centers = list(range(0, n - win + 1, stp))
    trajectories: Dict[str, List[float]] = {nm: [] for nm in orch.agents}
    for pos in centers:
        ctx = SharedSignalContext(x[pos : pos + win])
        for nm, agent in orch.agents.items():
            r = agent.run(ctx)
            val = r.value if r.status in ("ok", "out_of_expected_range") else float("nan")
            trajectories[nm].append(val)

    per_estimator: Dict[str, Dict[str, Any]] = {}
    n_computable = 0
    for nm in orch.agents:
        traj = np.asarray(trajectories[nm], dtype=np.float64)
        diag = _trajectory_diagnostics(traj)
        st = diag["status"]
        entry: Dict[str, Any] = {
            "status": st,
            "trajectory": traj.tolist(),
            "centers": centers,
            "diagnostics": diag,
            "tests": None,
            "tests_contiguous_control": None,
            "compaction_warning": None,
        }
        if st in ("ok", "fragmented", "constant", "all_zero"):
            entry["tests"] = _four_noise_tests(traj, seed=seed + sum(ord(c) for c in nm))
            if st == "fragmented":
                entry["compaction_warning"] = "historical steps compact non-finite points; see tests_contiguous_control."
                run = _longest_finite_run(traj)
                if run.size >= 8:
                    entry["tests_contiguous_control"] = _four_noise_tests(run, seed=seed + sum(ord(c) for c in nm) + 7)
            n_computable += 1
        per_estimator[nm] = entry

    return {
        "status": "ok",
        "n_estimators": len(orch.agents),
        "n_computable": n_computable,
        "window": win,
        "step": stp,
        "n_centers": len(centers),
        "status_taxonomy": list(TRAJECTORY_STATUS_TAXONOMY),
        "per_estimator": per_estimator,
    }


def monte_carlo_29_agents_integral(
    series: np.ndarray,
    n_paths: int = 200,
    seed: int = 42,
    tau_strategy: str = "fixed",
) -> Dict[str, Any]:
    """P1-C v8.10.4: Monte-Carlo intégral avec export complet values_matrix, status_matrix, tau_used et q025..q975."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    fin = x[np.isfinite(x)]
    if len(fin) < 20:
        return {"status": "insufficient_data", "n_paths": 0}

    dif = np.diff(fin)
    scale = float(1.4826 * np.median(np.abs(dif - np.median(dif))) / math.sqrt(2.0)) if len(dif) else 0.0
    if not math.isfinite(scale):
        scale = 0.0

    agent_names = list(orch.agents.keys())
    records: List[Dict[str, Any]] = []
    values_matrix = np.full((n_paths, len(agent_names)), np.nan, dtype=np.float64)
    status_matrix: List[List[str]] = []

    for k in range(n_paths):
        path_seed = int(np.random.SeedSequence([int(seed), 77000, k]).generate_state(1)[0])
        rng_k = np.random.default_rng(path_seed)
        perturbed = x.copy()
        if scale > 0.0:
            mask = np.isfinite(x)
            perturbed[mask] += rng_k.normal(0.0, scale, size=int(mask.sum()))
        hv_k = orch.analyze(perturbed, n_surrogates=0, tau_strategy=tau_strategy, seed=path_seed)
        row_st = []
        for j, nm in enumerate(agent_names):
            r = hv_k.results[nm]
            values_matrix[k, j] = r.value
            row_st.append(r.status)
        status_matrix.append(row_st)
        records.append({
            "path_index": k,
            "seed": path_seed,
            "noise_scale": scale,
            "tau_strategy": tau_strategy,
            "tau_used": int(hv_k.tau_used),
        })

    per_agent: Dict[str, Dict[str, Any]] = {}
    for j, nm in enumerate(agent_names):
        col = values_matrix[:, j]
        f = col[np.isfinite(col)]
        sts = [status_matrix[k][j] for k in range(n_paths)]
        per_agent[nm] = {
            "n_valid": int(len(f)),
            "n_total": int(n_paths),
            "valid_fraction": float(len(f) / max(n_paths, 1)),
            "mean": float(np.mean(f)) if len(f) else float("nan"),
            "std": float(np.std(f, ddof=1)) if len(f) > 1 else float("nan"),
            "median": float(np.median(f)) if len(f) else float("nan"),
            "q025": float(np.quantile(f, 0.025)) if len(f) else float("nan"),
            "q05": float(np.quantile(f, 0.05)) if len(f) else float("nan"),
            "q95": float(np.quantile(f, 0.95)) if len(f) else float("nan"),
            "q975": float(np.quantile(f, 0.975)) if len(f) else float("nan"),
            "interval_semantics": "empirical dispersion under input perturbation; not a confidence interval",
            "n_status_ok": sum(1 for s in sts if s in ("ok", "out_of_expected_range")),
            "n_status_out_of_range": sum(1 for s in sts if s == "out_of_expected_range"),
            "n_status_error": sum(1 for s in sts if s == "error"),
            "n_status_degenerate": sum(1 for s in sts if s == "degenerate"),
        }

    return {
        "status": "ok",
        "n_paths": n_paths,
        "seed": int(seed),
        "noise_scale_mad_diff": scale,
        "tau_strategy": tau_strategy,
        "draw_order_is_not_time": True,
        "mc_distribution_is_not_iaaft_null": True,
        "per_agent": per_agent,
        "records": records,
        "agent_names": agent_names,
        "values_matrix": values_matrix.tolist(),
        "status_matrix": status_matrix,
        "shape": [int(n_paths), int(len(agent_names))],
    }


def calibrate_pre_post_iaaft(
    target: np.ndarray,
    split_idx: int,
    n_surrogates: int = 99,
    seed: int = 42,
    tau_strategy: str = "fixed",
    alpha: float = 0.03,
    observed_detector: str = "level_shift",
    window_used: Optional[int] = None,
    min_group: int = 4,
) -> Dict[str, Any]:
    """P1-D v8.10.6: 3 protocoles distincts avec symétrie stricte détecteur/transformation/fenêtre."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(target, dtype=np.float64).ravel()
    n = len(x)
    si = int(split_idx)
    if si < 30 or si > n - 30:
        return {"status": "invalid_split", "split_idx": si}

    def _gap(arr: np.ndarray, cut: int) -> float:
        a = orch.analyze(arr[:cut], n_surrogates=0, tau_strategy=tau_strategy)
        b = orch.analyze(arr[cut:], n_surrogates=0, tau_strategy=tau_strategy)
        if math.isfinite(a.tension_gap) and math.isfinite(b.tension_gap):
            return float(b.tension_gap - a.tension_gap)
        return float("nan")

    delta_obs = _gap(x, si)
    hv_pre = orch.analyze(x[:si], n_surrogates=n_surrogates, surrogate_mode="iaaft", seed=seed, tau_strategy=tau_strategy, alpha=alpha)
    hv_post = orch.analyze(x[si:], n_surrogates=n_surrogates, surrogate_mode="iaaft", seed=seed + 1, tau_strategy=tau_strategy, alpha=alpha)

    rng_i = np.random.default_rng(seed + 2)
    deltas_fixed: List[float] = []
    deltas_rescan: List[float] = []
    rescanned_cuts: List[Optional[int]] = []
    mg = max(2, int(min_group))
    w_scan = int(window_used) if (window_used is not None and int(window_used) >= mg) else max(8, min(80, n // 5))
    w_scan = int(max(mg, min(w_scan, max(mg, n // 3))))
    axis_idx = np.arange(n, dtype=float)
    for _ in range(n_surrogates):
        fs = generate_surrogate(x, mode="iaaft", rng=rng_i)
        deltas_fixed.append(_gap(fs, si))
        cut_s: Optional[int] = None
        if observed_detector == "slope_break":
            w_s = int(max(8, min(w_scan, n // 3)))
            idx_s, _, ts_s = _local_linear_stats_vec(fs, w_s, control=axis_idx)
            cut_s = int(idx_s[int(np.argmax(np.abs(ts_s)))]) if len(ts_s) else None
        elif observed_detector == "detrended_jump":
            w_j = int(max(6, min(w_scan, n // 3)))
            idx_j, dj_s, _ = _local_linear_stats_vec(fs, w_j, control=axis_idx)
            cut_s = int(idx_j[int(np.argmax(np.abs(dj_s)))]) if len(dj_s) else None
        elif observed_detector == "volatility_shift":
            vy_s = _volatility_deviation_series(fs)
            w_v = int(max(mg, min(w_scan, max(mg, len(vy_s) // 3))))
            _, idx_v = _scan_max_d(axis_idx[1:], vy_s, window=w_v, min_group=mg)
            cut_s = int(min(n - 1, int(idx_v) + 1)) if idx_v is not None else None
        elif observed_detector == "deseasonalized_shift":
            des_s = _deseasonalize_fft_dominant(fs)
            y_des_s = des_s[0] if des_s is not None else fs
            _, cut_s = _scan_max_d(axis_idx, y_des_s, window=w_scan, min_group=mg)
        else:
            _, cut_s = _scan_max_d(axis_idx, fs, window=w_scan, min_group=mg)
        if cut_s is not None and 30 <= int(cut_s) <= n - 30:
            rescanned_cuts.append(int(cut_s))
            deltas_rescan.append(_gap(fs, int(cut_s)))
        else:
            rescanned_cuts.append(None)
            deltas_rescan.append(float("nan"))

    def _summ(vals: List[float]) -> Dict[str, Any]:
        a = np.asarray([v for v in vals if math.isfinite(v)], dtype=float)
        if a.size == 0:
            return {"n_valid": 0, "p_two_sided": None}
        p = float((1.0 + np.sum(np.abs(a) >= abs(delta_obs))) / (a.size + 1.0)) if math.isfinite(delta_obs) else None
        return {
            "n_valid": int(a.size),
            "null_mean": float(np.mean(a)),
            "null_std": float(np.std(a, ddof=1)) if a.size > 1 else float("nan"),
            "null_q025": float(np.quantile(a, 0.025)),
            "null_q975": float(np.quantile(a, 0.975)),
            "p_two_sided": p,
            "p_min_effective": 1.0 / (a.size + 1.0),
            "null_deltas": vals,
        }

    return {
        "status": "ok",
        "split_idx_observed": si,
        "observed_detector": observed_detector,
        "window_used": w_scan,
        "min_group": mg,
        "delta_observed": delta_obs,
        "n_surrogates": n_surrogates,
        "alpha": float(alpha),
        "conditional_segment_null": {
            "pre": {"regime_signature": hv_pre.regime_signature, "p_maxT_global": hv_pre.p_maxT_global, "tension_gap": hv_pre.tension_gap},
            "post": {"regime_signature": hv_post.regime_signature, "p_maxT_global": hv_post.p_maxT_global, "tension_gap": hv_post.tension_gap},
        },
        "full_signal_fixed_split_null": _summ(deltas_fixed),
        "full_signal_rescanned_split_null": {**_summ(deltas_rescan), "rescanned_split_indices": rescanned_cuts},
    }


def rotate_all_control_target_pairs(
    df: pd.DataFrame,
    mode: str = "fast",
    seed: int = 42,
    tau_strategy: str = "fixed",
) -> Dict[str, Any]:
    """v8.10.4: Rotation exhaustive des k(k-1) couples contrôle x cible (self-target interdit)."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    k = len(numeric)
    if k < 2:
        return {"status": "insufficient_columns", "n_columns": k, "n_pairs": 0}
    cfg = UniversalConfig(mode=mode, seed=seed, verbose=False, tau_strategy=tau_strategy)
    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ulog_rotation_") as td:
        for ctrl in numeric:
            for tgt in numeric:
                if ctrl == tgt:
                    continue
                res = analyze(df, control=ctrl, target=tgt, config=cfg, output_dir=str(Path(td) / f"{ctrl}__{tgt}"))
                vo2 = res.get("holographic_vo2", {}).get("full", {})
                results.append({
                    "control": ctrl,
                    "target": tgt,
                    "grade": res.get("grade", {}).get("grade"),
                    "detector": res.get("scan", {}).get("detector"),
                    "T0": res.get("scan", {}).get("control_value"),
                    "d_sat": vo2.get("d_sat"),
                    "d_div": vo2.get("d_div"),
                    "tension_gap": vo2.get("tension_gap"),
                    "control_monotone": res.get("universal_contract", {}).get("control_monotone"),
                    "agent_signatures": vo2.get("agents", {}),
                })
    return {
        "status": "ok",
        "n_columns": k,
        "n_pairs": k * (k - 1),
        "n_pairs_evaluated": len(results),
        "pairs": results,
    }


def zscore_by_cohort(x: np.ndarray, split_idx: Optional[int] = None) -> Dict[str, Any]:
    """v8.10.5: Normalisation par cohorte préservant strictement les NaN."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    bounds = [(0, n)] if split_idx is None else [(0, int(split_idx)), (int(split_idx), n)]
    z = np.full_like(arr, np.nan)
    cohorts: List[Dict[str, Any]] = []
    for k, (a, b) in enumerate(bounds):
        seg = arr[a:b]
        fin_mask = np.isfinite(seg)
        n_fin = int(fin_mask.sum())
        if n_fin == 0:
            st = "non_finite"
            mu, sd = float("nan"), float("nan")
        elif n_fin == 1:
            st = "single_observation"
            mu, sd = float(seg[fin_mask][0]), float("nan")
            z[a:b][fin_mask] = 0.0
        else:
            mu = float(np.mean(seg[fin_mask]))
            sd = float(np.std(seg[fin_mask], ddof=1))
            if sd <= 1e-12:
                st = "constant"
                z[a:b][fin_mask] = 0.0
            else:
                st = "ok"
                z[a:b][fin_mask] = (seg[fin_mask] - mu) / sd
        cohorts.append({
            "cohort": k, "start": a, "end": b,
            "n_finite": n_fin, "n_nan": int((b - a) - n_fin),
            "mu": mu, "sigma": sd, "status": st,
        })
    return {"z": z, "raw": arr, "cohorts": cohorts, "threshold_scan_performed_on": "raw", "nan_policy": "preserved_as_nan"}


def compare_raw_vs_zscore(
    series: np.ndarray,
    split_idx: Optional[int] = None,
    seed: int = 42,
    tau_strategy: str = "fixed",
) -> Dict[str, Any]:
    """v8.10.4: Comparaison brut vs z-score indépendant par cohorte."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    zc = zscore_by_cohort(x, split_idx=split_idx)
    z_all = zc["z"]
    cohorts = (
        {"pre": (0, int(split_idx)), "post": (int(split_idx), n)}
        if (split_idx is not None and 20 <= int(split_idx) <= n - 20)
        else {"full": (0, n)}
    )
    out_coh: Dict[str, Any] = {}
    for idx_c, (cname, (a, b)) in enumerate(cohorts.items()):
        hv_raw = orch.analyze(x[a:b], n_surrogates=0, tau_strategy=tau_strategy, seed=seed)
        hv_z = orch.analyze(z_all[a:b], n_surrogates=0, tau_strategy=tau_strategy, seed=seed)
        out_coh[cname] = {
            "n_points": b - a,
            "zscore_status": zc["cohorts"][idx_c]["status"],
            "raw": {"d_sat": hv_raw.d_sat, "d_div": hv_raw.d_div, "tension_gap": hv_raw.tension_gap},
            "zscore": {"d_sat": hv_z.d_sat, "d_div": hv_z.d_div, "tension_gap": hv_z.tension_gap},
            "agent_signatures_raw": {nm: hv_raw.results[nm].value for nm in orch.agents},
            "agent_signatures_z": {nm: hv_z.results[nm].value for nm in orch.agents},
        }
    return {"status": "ok", "n": n, "split_idx": split_idx, "cohorts": out_coh}


def _parquet_engine_available() -> Optional[str]:
    """Return installed Parquet engine name ('pyarrow' or 'fastparquet'), or None."""
    import importlib.util as _ilu
    for eng in ("pyarrow", "fastparquet"):
        if _ilu.find_spec(eng) is not None:
            return eng
    return None


def export_results_parquet(result: Dict[str, Any], output_dir: Any) -> Dict[str, Any]:
    """v8.10.7: Export préparatoire P2 au format Parquet (avec repli CSV propre si pyarrow absent)."""
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    engine = _parquet_engine_available()
    paths: Dict[str, Any] = {
        "status": "ok" if engine is not None else "parquet_engine_unavailable",
        "parquet_engine": engine,
    }
    manifest = {
        "version": result.get("version"),
        "seed": result.get("config", {}).get("seed"),
        "n": result.get("universal_contract", {}).get("n"),
        "values_hash": result.get("manifest", {}).get("values_hash_sha256"),
        "parquet_engine": engine,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paths["manifest"] = outdir / "manifest.json"
    agents_data = result.get("holographic_vo2", {}).get("full", {}).get("agents", {})
    if agents_data:
        df_est = pd.DataFrame([
            {"agent": nm, "class": a.get("class"), "value": a.get("value"), "status": a.get("status"), "p_vs_null": a.get("p_vs_null")}
            for nm, a in agents_data.items()
        ])
        if engine is not None:
            p_est = outdir / "estimator_results.parquet"
            df_est.to_parquet(p_est, index=False, engine=engine)
        else:
            p_est = outdir / "estimator_results.csv"
            df_est.to_csv(p_est, index=False)
        paths["estimator_results"] = p_est
    mc = result.get("p1_integration", {}).get("monte_carlo_integral", {})
    if mc.get("status") == "ok" and "values_matrix" in mc:
        df_mc = pd.DataFrame(np.asarray(mc["values_matrix"]), columns=mc.get("agent_names"))
        if engine is not None:
            p_mc = outdir / "monte_carlo_paths.parquet"
            df_mc.to_parquet(p_mc, index=False, engine=engine)
        else:
            p_mc = outdir / "monte_carlo_paths.csv"
            df_mc.to_csv(p_mc, index=False)
        paths["monte_carlo_paths"] = p_mc
    return paths



