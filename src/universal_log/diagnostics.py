"""Optional segmented estimator validation suite (rolling trajectories, Step 1-4 tests, MC)."""

from __future__ import annotations

# --- internal package imports ---
from .data import _finite
from .detection import _f1_f2
from .estimators import ESTIMATORS, UNIQUE_ESTIMATORS, apply_estimators, est_hurst_rs
# --- end internal package imports ---

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np



def _rolling_estimator_trajectories(
    series: Any,
    window: int,
    step: int = 5,
    coordinate: Any = None,
    return_coordinates: bool = False,
) -> Any:
    """Compute sliding-window estimator trajectories without NaN imputation."""
    x = np.asarray(series, dtype=float)
    c = np.arange(len(x), dtype=float) if coordinate is None else np.asarray(coordinate, dtype=float)
    if len(c) != len(x):
        raise ValueError("coordinate must have the same length as series")
    if window < 8 or len(x) < window:
        empty = {name: np.array([], dtype=float) for name, _, _ in ESTIMATORS}
        return (empty, np.array([], dtype=float)) if return_coordinates else empty

    rows: List[Dict[str, float]] = []
    centers: List[float] = []
    for i in range(0, len(x) - window + 1, max(1, step)):
        rows.append(apply_estimators(x[i : i + window]))
        cc = c[i : i + window]
        centers.append(float(np.nanmean(cc)) if np.isfinite(cc).any() else float("nan"))

    trajectories = {
        name: np.asarray([r.get(name, np.nan) for r in rows], dtype=float)
        for name, _, _ in ESTIMATORS
    }
    centers_arr = np.asarray(centers, dtype=float)
    return (trajectories, centers_arr) if return_coordinates else trajectories


def _step1_white_noise_q5(y: Any, seed: int = 42, n_perm: int = 199) -> Dict[str, Any]:
    yf = _finite(y)
    if len(yf) < 8 or np.std(yf) == 0.0:
        return {"status": "insufficient_or_constant", "statistic": float("nan"), "p_value": float("nan")}
    obs = float(np.corrcoef(yf[:-1], yf[1:])[0, 1])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        z = rng.permutation(yf)
        null.append(float(np.corrcoef(z[:-1], z[1:])[0, 1]))
    lo, hi = np.quantile(null, [0.025, 0.975])
    return {
        "status": "ok",
        "statistic": obs,
        "null_q025": float(lo),
        "null_q975": float(hi),
        "p_value": float((1 + sum(abs(v) >= abs(obs) for v in null)) / (n_perm + 1)),
        "flag": bool(obs < lo or obs > hi),
        "definition": "provisional Q5: lag-1 autocorrelation against permutation null",
    }


def _step2_local_volatility(y: Any) -> Dict[str, Any]:
    yf = _finite(y)
    if len(yf) < 8 or np.std(yf, ddof=1) == 0.0:
        return {"status": "insufficient_or_constant", "ratio": float("nan"), "flag": None}
    w = max(3, len(yf) // 4)
    local = [np.std(yf[i : i + w], ddof=1) for i in range(0, len(yf) - w + 1, max(1, w // 2))]
    ratio = float(np.max(local) / np.std(yf, ddof=1)) if local else float("nan")
    return {
        "status": "ok",
        "ratio": ratio,
        "flag": bool(ratio > 1.5),
        "definition": "max local std / global std; provisional threshold 1.5",
    }


def _step3_hurst_drift(y: Any) -> Dict[str, Any]:
    yf = _finite(y)
    if len(yf) < 20 or np.std(yf) == 0.0:
        return {"status": "insufficient_or_constant", "hurst": float("nan"), "drift": float("nan")}
    h = est_hurst_rs(yf)
    t = np.arange(len(yf), dtype=float)
    drift = float(np.polyfit(t, yf, 1)[0])
    return {
        "status": "ok" if math.isfinite(h) else "insufficient",
        "hurst_rs": h,
        "linear_drift": drift,
        "definition": "Hurst R/S + linear slope; provisional joint diagnostic",
    }


def _step4_fft_spectral(y: Any) -> Dict[str, Any]:
    yf = _finite(y)
    if len(yf) < 16 or np.std(yf) == 0.0:
        return {
            "status": "insufficient_or_constant",
            "spectral_entropy": float("nan"),
            "dominant_fraction": float("nan"),
        }
    p = np.abs(np.fft.rfft(yf - np.mean(yf))) ** 2
    if len(p) > 0:
        p[0] = 0.0
    p = p[p > 0.0]
    if len(p) < 2:
        return {
            "status": "insufficient",
            "spectral_entropy": float("nan"),
            "dominant_fraction": float("nan"),
        }
    q = p / np.sum(p)
    ent = float(-np.sum(q * np.log(q)) / math.log(len(q)))
    dom = float(np.max(q))
    return {
        "status": "ok",
        "spectral_entropy": ent,
        "dominant_fraction": dom,
        "definition": "FFT spectral entropy + dominant power fraction",
    }


def _four_noise_tests(y: Any, seed: int = 42) -> Dict[str, Any]:
    """Run Steps 1-4 noise diagnostics on a single estimator trajectory."""
    return {
        "step1_white_noise_q5": _step1_white_noise_q5(y, seed),
        "step2_local_volatility": _step2_local_volatility(y),
        "step3_hurst_drift": _step3_hurst_drift(y),
        "step4_fft_spectral": _step4_fft_spectral(y),
    }


def monte_carlo_estimators(
    series: Any,
    n_paths: int = 200,
    seed: int = 42,
    window: int = 80,
) -> Dict[str, Any]:
    """Uniform input-perturbation Monte Carlo across all 29 estimators."""
    x = np.asarray(series, dtype=float)
    fin = _finite(x)
    if len(fin) < max(20, window // 2):
        return {"status": "insufficient_data", "estimators": {}, "n_paths": 0, "seed": int(seed)}

    dif = np.diff(fin)
    scale = (
        float(1.4826 * np.median(np.abs(dif - np.median(dif))) / math.sqrt(2.0))
        if len(dif)
        else 0.0
    )
    if not math.isfinite(scale):
        scale = 0.0

    results: Dict[str, List[float]] = {name: [] for name, _, _ in ESTIMATORS}
    seeds: List[int] = []
    n_total_paths = max(50, int(n_paths))
    mask = np.isfinite(x)
    n_mask = int(np.sum(mask))

    for k in range(n_total_paths):
        path_seed = int(np.random.SeedSequence([int(seed), k]).generate_state(1)[0])
        seeds.append(path_seed)
        rng = np.random.default_rng(path_seed)
        perturbed = x.copy()
        if scale > 0.0:
            perturbed[mask] = perturbed[mask] + rng.normal(0.0, scale, size=n_mask)
        est = apply_estimators(perturbed)
        for name, _, _ in ESTIMATORS:
            results[name].append(est.get(name, np.nan))

    out: Dict[str, Any] = {}
    for name, vals in results.items():
        a = np.asarray(vals, dtype=float)
        f = a[np.isfinite(a)]
        out[name] = {
            "mean": float(np.mean(f)) if len(f) else float("nan"),
            "std": float(np.std(f, ddof=1)) if len(f) > 1 else float("nan"),
            "median": float(np.median(f)) if len(f) else float("nan"),
            "q05": float(np.quantile(f, 0.05)) if len(f) else float("nan"),
            "q95": float(np.quantile(f, 0.95)) if len(f) else float("nan"),
            "valid_fraction": float(len(f) / len(a)),
            "n_valid": int(len(f)),
            "n_total": int(len(a)),
        }

    return {
        "status": "ok",
        "method": "uniform input-perturbation MC; segmented cohorts",
        "n_paths": len(seeds),
        "seed": int(seed),
        "noise_scale_mad_diff": scale,
        "weighting": "equal weight per Monte Carlo path",
        "estimators": out,
        "draw_order_is_not_time": True,
    }


def _cohort_validation(
    series: Any,
    seed: int,
    n_mc_paths: int,
    window: int,
    coordinate: Any = None,
    gaussian_sigma: float = 2.0,
) -> Dict[str, Any]:
    x = np.asarray(series, dtype=float)
    n = len(x)
    coord = np.arange(n, dtype=float) if coordinate is None else np.asarray(coordinate, dtype=float)
    win = max(20, min(int(window), max(20, n // 3)))
    step = max(1, win // 6)

    mc = monte_carlo_estimators(x, n_paths=n_mc_paths, seed=seed, window=win)
    trajs, centers = _rolling_estimator_trajectories(
        x, win, step=step, coordinate=coord, return_coordinates=True
    )
    by_est: Dict[str, Any] = {}
    for i, (name, _, _) in enumerate(ESTIMATORS):
        tr = trajs[name]
        tests = _four_noise_tests(tr, seed + 1009 * i)
        deriv = _f1_f2(tr, centers, gaussian_sigma=gaussian_sigma)
        by_est[name] = {
            "n_trajectory_points": int(len(tr)),
            "tests": tests,
            "f1_f2_summary": {
                "status": deriv.get("status"),
                "f1_mean": deriv.get("f1_mean"),
                "f2_mean": deriv.get("f2_mean"),
            },
        }
    return {
        "status": "ok" if n >= win else "insufficient_data",
        "n": int(n),
        "window": int(win),
        "step": int(step),
        "per_estimator": by_est,
        "monte_carlo": mc,
    }


def estimator_validation_suite(
    series: Any,
    seed: int = 42,
    n_mc_paths: int = 200,
    control: Any = None,
    threshold_idx: Optional[int] = None,
    gaussian_sigma: float = 2.0,
) -> Dict[str, Any]:
    """Three-cohort segmented validation (initial, pre-threshold, post-threshold)."""
    x = np.asarray(series, dtype=float)
    n = len(x)
    c = np.arange(n, dtype=float) if control is None else np.asarray(control, dtype=float)
    if len(c) != n:
        raise ValueError("control must have the same length as series")

    cut = int(threshold_idx) if (threshold_idx is not None and 0 < int(threshold_idx) < n) else None
    if cut is None:
        cohorts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {"initial": (x, c)}
    else:
        cohorts = {
            "initial": (x, c),
            "pre_threshold": (x[:cut], c[:cut]),
            "post_threshold": (x[cut:], c[cut:]),
        }

    win = max(20, min(128, n // 5))
    stages: Dict[str, Any] = {}
    for stage, (sx, sc) in cohorts.items():
        stages[stage] = _cohort_validation(
            sx, seed, n_mc_paths, win, coordinate=sc, gaussian_sigma=gaussian_sigma
        )
        stages[stage]["raw_target_f1_f2"] = _f1_f2(sx, sc, gaussian_sigma=gaussian_sigma)

    comparison: Dict[str, Any] = {"status": "not_applicable"}
    predictive_mc: Dict[str, Any] = {
        "status": "not_applicable",
        "interpretation": "no valid threshold or insufficient pre/post cohorts",
    }

    if cut is not None and "pre_threshold" in stages and "post_threshold" in stages:
        comparison = {"status": "ok", "per_estimator": {}}
        for name, _, _ in ESTIMATORS:
            a = stages["pre_threshold"]["monte_carlo"].get("estimators", {}).get(name, {})
            b = stages["post_threshold"]["monte_carlo"].get("estimators", {}).get(name, {})
            ma, mb = a.get("median", float("nan")), b.get("median", float("nan"))
            comparison["per_estimator"][name] = {
                "pre_mc_median": ma,
                "post_mc_median": mb,
                "delta_post_minus_pre": float(mb - ma)
                if math.isfinite(ma) and math.isfinite(mb)
                else float("nan"),
            }

        pre = stages["pre_threshold"]["monte_carlo"].get("estimators", {})
        post_obs = apply_estimators(x[cut:])
        checks: Dict[str, Any] = {}
        n_tested, n_inside = 0, 0
        for name, _, _ in ESTIMATORS:
            p = pre.get(name, {})
            obs = post_obs.get(name, float("nan"))
            lo, hi = p.get("q05", float("nan")), p.get("q95", float("nan"))
            valid = math.isfinite(obs) and math.isfinite(lo) and math.isfinite(hi)
            inside = bool(valid and lo <= obs <= hi)
            checks[name] = {
                "post_observed": obs,
                "pre_mc_q05": lo,
                "pre_mc_q95": hi,
                "inside_pre_mc_interval": inside,
                "status": "ok" if valid else "insufficient",
            }
            if valid:
                n_tested += 1
                n_inside += int(inside)
        predictive_mc = {
            "status": "ok" if n_tested else "insufficient_data",
            "method": "pre-threshold MC interval vs post-threshold observed estimate",
            "n_estimators_tested": n_tested,
            "n_inside_90pct_interval": n_inside,
            "empirical_coverage": float(n_inside / n_tested) if n_tested else float("nan"),
            "per_estimator": checks,
            "warning": "retrospective pre/post check, not an independent prospective forecast",
        }

    return {
        "status": "segmented_validation_protocol",
        "n_estimators_named": len(ESTIMATORS),
        "n_unique_callables": len(UNIQUE_ESTIMATORS),
        "threshold_idx": cut,
        "stages": stages,
        "pre_post_comparison": comparison,
        "predictive_mc_check": predictive_mc,
        "f1_f2_specification": {
            "F1": "gradient(y_smooth, p_coord)",
            "F2": "gradient(F1, p_coord)",
            "smoothing": "Gaussian",
            "gaussian_sigma": float(gaussian_sigma),
        },
    }

