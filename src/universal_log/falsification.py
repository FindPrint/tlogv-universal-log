"""Falsification suite, walk-forward validation, and conservative evidence grading."""

from __future__ import annotations

# --- internal package imports ---
from .config import PHI, PI, UniversalConfig
from .data import UniversalDataset, _safe_float
from .stats import cohen_d, permutation_p_value
from .detection import _block_permute_batch, _deseasonalize_fft_dominant, _local_linear_stats_batch, _local_linear_stats_vec, _normalized_control_axis, _scan_max_d, _sliding_cohen_d_batch, _volatility_deviation_series, scan_corrected_p, scan_threshold, within_regime_ar1
# --- end internal package imports ---

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd



def _simulate_ar1(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate a stationary Gaussian AR(1) series with matched lag-1 autocorrelation."""
    x = np.empty(n, dtype=float)
    denom = math.sqrt(max(1.0 - phi * phi, 0.05))
    x[0] = rng.normal(0.0, sigma / denom)
    eps = rng.normal(0.0, sigma, size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def _simulate_ar1_batch(b: int, n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate ``b`` stationary Gaussian AR(1) series of length ``n`` via vectorized NumPy."""
    denom = math.sqrt(max(1.0 - phi * phi, 0.05))
    out = rng.normal(0.0, sigma, size=(int(b), int(n)))
    out[:, 0] = rng.normal(0.0, sigma / denom, size=int(b))
    if abs(phi) >= 1e-12:
        p = float(phi)
        for i in range(1, int(n)):
            out[:, i] += p * out[:, i - 1]
    return out


def _simulate_arima110(n: int, phi_dy: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate an integrated ARIMA(1,1,0) smooth momentum series matching delta autocorrelation."""
    burn = 50
    dy = np.zeros(n + burn, dtype=float)
    eps = rng.normal(0.0, 1.0, size=n + burn)
    p = max(-0.90, min(0.90, float(phi_dy)))
    for i in range(1, n + burn):
        dy[i] = p * dy[i - 1] + eps[i]
    return np.cumsum(dy[burn:])


def _simulate_arima110_batch(b: int, n: int, phi_dy: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate ``b`` integrated ARIMA(1,1,0) series of length ``n`` via vectorized NumPy."""
    burn = 50
    total = int(n) + burn
    p = max(-0.90, min(0.90, float(phi_dy)))
    dy = rng.normal(0.0, 1.0, size=(int(b), total))
    dy[:, 0] = 0.0
    if abs(p) >= 1e-12:
        for i in range(1, total):
            dy[:, i] += p * dy[:, i - 1]
    return np.cumsum(dy[:, burn:], axis=1)


def _simulate_rw(n: int, y0: float, sigma_dy: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate an integrated ARIMA(0,1,0) additive random walk matched in origin and step scale."""
    sd = float(sigma_dy) if (math.isfinite(sigma_dy) and sigma_dy > 0.0) else 1.0
    return float(y0) + np.cumsum(rng.normal(0.0, sd, size=n))


def _simulate_rw_batch(b: int, n: int, y0: float, sigma_dy: float, rng: np.random.Generator) -> np.ndarray:
    """Simulate ``b`` integrated ARIMA(0,1,0) random walks of length ``n``."""
    sd = float(sigma_dy) if (math.isfinite(sigma_dy) and sigma_dy > 0.0) else 1.0
    return float(y0) + np.cumsum(rng.normal(0.0, sd, size=(int(b), int(n))), axis=1)


def _volatility_deviation_batch(Y_raw: np.ndarray) -> np.ndarray:
    """Vectorized batch equivalent of ``_volatility_deviation_series`` on ``(B, n)``."""
    dy = np.diff(Y_raw, axis=1)
    sd_y = np.std(Y_raw, axis=1, keepdims=True)
    sd_y = np.where(sd_y > 0.0, sd_y, 1.0)
    denom = np.maximum(0.5 * (np.abs(Y_raw[:, :-1]) + np.abs(Y_raw[:, 1:])), sd_y)
    rel = dy / denom
    return np.abs(rel - np.median(rel, axis=1, keepdims=True))


def _kendall_bias_corrected_phi(phi_within: float, cut_idx: int, n: int) -> float:
    """First-order Kendall (1954) / Marriott-Pope (1954) finite-sample bias correction.

    Demeaning each half around an in-sample split biases positive lag-1 autocorrelation
    downward by roughly -(1 + 3*phi)/m, where m is the shorter regime half length.
    """
    if not math.isfinite(phi_within) or phi_within <= 0.0:
        return float(phi_within) if math.isfinite(phi_within) else 0.0
    m = max(10.0, float(min(max(cut_idx, 1), max(n - cut_idx, 1))))
    phi_corr = (m * float(phi_within) + 1.0) / max(m - 3.0, 1.0)
    return float(min(0.99, max(float(phi_within), phi_corr)))


def _local_linear_at_cut(
    y: np.ndarray,
    idx: int,
    w: int,
    detector: str,
    control: Optional[np.ndarray] = None,
) -> float:
    """Evaluate exact matched slope_break or detrended_jump effect metric at a fixed cut on physical x."""
    if idx < w or idx + w > len(y) or w < 4:
        return float("nan")
    if control is not None and len(control) == len(y) and np.all(np.isfinite(control)) and float(np.ptp(control)) > 0.0:
        xm = float(np.mean(control))
        xs = float(np.std(control))
        u = (np.asarray(control, dtype=float) - xm) / (xs if xs > 1e-12 else 1.0)
    else:
        u = np.arange(len(y), dtype=float)
    ul = u[idx - w : idx]
    ur = u[idx : idx + w]
    ul_m, ur_m = float(np.mean(ul)), float(np.mean(ur))
    dl = float(np.sum((ul - ul_m) ** 2))
    dr = float(np.sum((ur - ur_m) ** 2))
    if dl <= 1e-18 or dr <= 1e-18:
        return float("nan")
    yl = y[idx - w : idx]
    yr = y[idx : idx + w]
    bl = float(np.sum((ul - ul_m) * (yl - np.mean(yl))) / dl)
    br = float(np.sum((ur - ur_m) * (yr - np.mean(yr))) / dr)
    al = float(np.mean(yl)) - bl * ul_m
    ar = float(np.mean(yr)) - br * ur_m
    sse = float(np.sum((yl - (al + bl * ul)) ** 2) + np.sum((yr - (ar + br * ur)) ** 2))
    sd = math.sqrt(max(sse / max(2 * w - 4, 1), 1e-18))
    if detector == "slope_break":
        se = sd * math.sqrt((1.0 / dl) + (1.0 / dr))
        return float(((br - bl) / max(se, 1e-18)) / math.sqrt(w))
    u_cut = float(u[idx])
    return float(((ar + br * u_cut) - (al + bl * u_cut)) / sd)


def _scan_active_channel(
    ctrl: np.ndarray,
    y: np.ndarray,
    detector: str,
    window: int,
    min_group: int,
    seed: int,
    n_boot: int = 20,
    n_perm: int = 50,
    compute_scan_p: bool = True,
    n_scan_perm: int = 200,
) -> Dict[str, Any]:
    """Run threshold scan matched to the active detector family (symmetrized falsification null)."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(ctrl, dtype=float)
    n = len(y_arr)
    if detector == "slope_break":
        w_s = int(max(8, min(window, n // 3)))
        if n < 2 * w_s + 2 or not np.all(np.isfinite(y_arr)):
            return {"status": "insufficient_data", "cohen_d": float("nan"), "p_permutation_scan_corrected": float("nan")}
        idx_s, _, ts = _local_linear_stats_vec(y_arr, w_s, control=x_arr)
        if len(ts) == 0:
            return {"status": "no_finite_threshold", "cohen_d": float("nan"), "p_permutation_scan_corrected": float("nan")}
        pos = int(np.argmax(np.abs(ts)))
        best_i = int(idx_s[pos])
        best_d = float(ts[pos] / math.sqrt(w_s))
        p_corr = float("nan")
        if compute_scan_p:
            xs = float(np.std(x_arr)) if float(np.std(x_arr)) > 1e-12 else 1.0
            u_x = (x_arr - float(np.mean(x_arr))) / xs
            res_s = y_arr - np.polyval(np.polyfit(u_x, y_arr, 1), u_x)
            bl_s = int(max(2, min(8, w_s // 4)))
            rng = np.random.default_rng(seed)
            total_s = max(10, int(n_scan_perm))
            chunks_s: List[np.ndarray] = []
            done_s = 0
            while done_s < total_s:
                cur_s = min(256, total_s - done_s)
                rb_mat = _block_permute_batch(res_s, bl_s, cur_s, rng)
                vals_s = _local_linear_stats_batch(rb_mat, w_s, stat="slope", control=x_arr) / math.sqrt(w_s)
                chunks_s.append(vals_s[np.isfinite(vals_s)])
                done_s += cur_s
            null_s = np.concatenate(chunks_s) if chunks_s else np.array([], dtype=float)
            if len(null_s):
                p_corr = (1.0 + float(np.sum(null_s >= abs(best_d)))) / (len(null_s) + 1.0)
        return {
            "status": "ok",
            "idx": best_i,
            "control_value": float(x_arr[best_i]),
            "cohen_d": best_d,
            "p_permutation_scan_corrected": float(p_corr),
            "p_permutation_local": float(p_corr),
        }

    if detector == "detrended_jump":
        w_j = int(max(6, min(window, n // 3)))
        if n < 2 * w_j + 2 or not np.all(np.isfinite(y_arr)):
            return {"status": "insufficient_data", "cohen_d": float("nan"), "p_permutation_scan_corrected": float("nan")}
        idx_j, dj, _ = _local_linear_stats_vec(y_arr, w_j, control=x_arr)
        if len(dj) == 0:
            return {"status": "no_finite_threshold", "cohen_d": float("nan"), "p_permutation_scan_corrected": float("nan")}
        pos = int(np.argmax(np.abs(dj)))
        best_i = int(idx_j[pos])
        best_d = float(dj[pos])
        p_corr = float("nan")
        if compute_scan_p:
            xs = float(np.std(x_arr)) if float(np.std(x_arr)) > 1e-12 else 1.0
            u_x = (x_arr - float(np.mean(x_arr))) / xs
            deg_j = min(3, max(1, n // 30))
            base_j = np.polyval(np.polyfit(u_x, y_arr, deg_j), u_x)
            res_j = y_arr - base_j
            bl_j = int(max(2, min(8, w_j // 4)))
            rng = np.random.default_rng(seed)
            total_j = max(10, int(n_scan_perm))
            chunks_j: List[np.ndarray] = []
            done_j = 0
            while done_j < total_j:
                cur_j = min(256, total_j - done_j)
                rb_mat = _block_permute_batch(res_j, bl_j, cur_j, rng)
                vals_j = _local_linear_stats_batch(base_j[None, :] + rb_mat, w_j, stat="jump", control=x_arr)
                chunks_j.append(vals_j[np.isfinite(vals_j)])
                done_j += cur_j
            null_j = np.concatenate(chunks_j) if chunks_j else np.array([], dtype=float)
            if len(null_j):
                p_corr = (1.0 + float(np.sum(null_j >= abs(best_d)))) / (len(null_j) + 1.0)
        return {
            "status": "ok",
            "idx": best_i,
            "control_value": float(x_arr[best_i]),
            "cohen_d": best_d,
            "p_permutation_scan_corrected": float(p_corr),
            "p_permutation_local": float(p_corr),
        }

    return scan_threshold(
        x_arr,
        y_arr,
        window=window,
        min_group=min_group,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
        compute_scan_p=compute_scan_p,
        n_scan_perm=n_scan_perm,
        n_refined_perm=n_scan_perm,
    )


def falsification_suite(
    ds: UniversalDataset,
    best_scan: Dict[str, Any],
    cfg: UniversalConfig,
) -> Dict[str, Any]:
    """Run rigorous falsification checks against multiple null hypotheses (P5).

    Fixes over v7.1.5:
    - All null scans use the EXACT same primary window ``w_primary`` as ``best_scan``.
    - Independent RNG streams per test (no cross-dataset identical white-noise artifacts).
    - Adds ``ar1_surrogate_null`` so pure random walks / smooth seasonal waves cannot
      masquerade as sharp regime breaks against an i.i.d. permutation null.
    - Tightens ``multi_window`` stability to penalize drift relative to ``0.20 * ptp(control)``.
    """
    target, control = ds.target, ds.control
    idx = best_scan.get("idx") if best_scan.get("status") == "ok" else None
    w_primary = int(
        best_scan.get("window_used")
        or (cfg.window_sizes[0] if cfg.window_sizes else 80)
    )
    n_scan_perm = int(getattr(cfg, "n_scan_permutations", 200))
    rng = np.random.default_rng(cfg.seed)
    out: Dict[str, Any] = {}

    detector = best_scan.get("detector", "level_shift")
    if detector == "volatility_shift" and len(target) >= 4:
        active_target = _volatility_deviation_series(np.asarray(target, dtype=float))
        active_control = np.asarray(control, dtype=float)[1:]
        active_idx = (
            int(max(0, min(len(active_target) - 1, int(idx) - 1)))
            if idx is not None
            else None
        )
    elif detector == "deseasonalized_shift" and len(target) >= 24:
        des = _deseasonalize_fft_dominant(np.asarray(target, dtype=float))
        active_target = des[0] if des is not None else np.asarray(target, dtype=float)
        active_control = np.asarray(control, dtype=float)
        active_idx = idx
    else:
        active_target = np.asarray(target, dtype=float)
        active_control = np.asarray(control, dtype=float)
        active_idx = idx

    # 1. Permuted control / target at fixed split (matched to active detector statistic)
    if active_idx is not None:
        w_eff_cut = int(max(8 if detector == "slope_break" else 6, min(w_primary, len(active_target) // 3)))
        perm_controls: List[float] = []
        for _ in range(30):
            perm_idx = rng.permutation(len(active_target))
            target_perm = active_target[perm_idx]
            if detector in ("slope_break", "detrended_jump"):
                d_p = abs(_local_linear_at_cut(target_perm, int(active_idx), w_eff_cut, detector, control=active_control))
            else:
                d_p = abs(cohen_d(target_perm[:active_idx], target_perm[active_idx:]))
            if math.isfinite(d_p):
                perm_controls.append(d_p)
        out["permuted_control_same_cut"] = {
            "note": "target permuted at fixed cut: |d| must collapse if split reflects real ordering",
            "d_observed": float(best_scan["cohen_d"]),
            "d_permuted_median": float(np.median(perm_controls)) if perm_controls else float("nan"),
        }

    # 2. Monotonic trend diagnostic (Spearman) on the ACTIVE detector series (P0.2 fix)
    #    The relevant series depends on the detector: deseasonalized target for
    #    deseasonalized_shift, volatility-deviation series for volatility_shift, raw otherwise.
    #    Using the raw target here missed strong monotone trends hidden by a seasonal cycle
    #    (e.g. monthly sea ice: raw rho ~ -0.22 but deseasonalized rho ~ -0.89).
    try:
        rho_active = float(
            pd.Series(active_control).corr(pd.Series(active_target), method="spearman")
        )
    except Exception:
        rho_active = float("nan")
    try:
        rho_raw = float(pd.Series(control).corr(pd.Series(target), method="spearman"))
    except Exception:
        rho_raw = float("nan")
    if best_scan.get("status") == "ok":
        best_scan["monotonicity_rho_active"] = rho_active
        best_scan["monotonicity_rho_raw"] = rho_raw
    out["trend_spearman"] = {
        "rho_control_target": rho_active,
        "rho_raw_target": rho_raw,
        "active_series": detector,
        "note": (
            "rho computed on the detector's active target (deseasonalized/volatility when "
            "applicable); |rho| >= 0.85 caps level_shift at C and shape detectors at B"
        ),
    }

    # 3 & 4. Vectorized multi-draw White-Noise & Shuffled-Target nulls (v7.9.0, P3 invariant)
    # Seed strictly from canonical numeric values_hash (never raw CSV header bytes) and evaluate
    # B=100 vectorized draws (empirically ~8 ms, 7.5x lower Monte Carlo SD than B=1).
    hash_key = ds.values_hash or ds.source_hash
    hash_salt = int(hash_key[:8], 16) if hash_key else 0
    n_null_draws = 100
    std_t = float(np.std(active_target)) if float(np.std(active_target)) > 0.0 else 1.0
    mean_t = float(np.mean(active_target)) if len(active_target) else 0.0
    obs_abs_d = abs(float(best_scan.get("cohen_d", float("nan"))))

    def _eval_null_batch(mat: np.ndarray) -> np.ndarray:
        n_act = mat.shape[1]
        if detector == "slope_break":
            w_e = int(max(8, min(w_primary, n_act // 3)))
            if n_act < 2 * w_e + 2:
                return np.array([], dtype=float)
            vals = _local_linear_stats_batch(mat, w_e, stat="slope", control=active_control) / math.sqrt(w_e)
        elif detector == "detrended_jump":
            w_e = int(max(6, min(w_primary, n_act // 3)))
            if n_act < 2 * w_e + 2:
                return np.array([], dtype=float)
            vals = _local_linear_stats_batch(mat, w_e, stat="jump", control=active_control)
        else:
            w_e = int(max(cfg.min_group, min(w_primary, max(cfg.min_group, n_act // 3))))
            if n_act < 2 * w_e + 1:
                return np.array([], dtype=float)
            vals = _sliding_cohen_d_batch(mat, w_e)
        return vals[np.isfinite(vals)]

    rng_wn = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 101, hash_salt]))
    wn_mat = rng_wn.normal(mean_t, std_t, size=(n_null_draws, len(active_target)))
    wn_vals = _eval_null_batch(wn_mat)
    wn_med = float(np.median(wn_vals)) if len(wn_vals) else float("nan")
    wn_p95 = float(np.percentile(wn_vals, 95)) if len(wn_vals) else float("nan")
    wn_p = (
        float((1.0 + np.sum(wn_vals >= obs_abs_d)) / (len(wn_vals) + 1.0))
        if (len(wn_vals) and math.isfinite(obs_abs_d))
        else float("nan")
    )
    out["white_noise_null"] = {
        "cohen_d": wn_med,
        "p95_abs_d": wn_p95,
        "n_draws": int(len(wn_vals)),
        "p_permutation": wn_p,
        "p_permutation_local": wn_p,
        "detector_matched": detector,
        "window_used": w_primary,
        "expected": "low median |d| across 100 matched white-noise scans; otherwise detector invents spurious breaks",
    }

    rng_sh = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 202, hash_salt]))
    sh_mat = rng_sh.permuted(np.broadcast_to(active_target, (n_null_draws, len(active_target))), axis=1)
    sh_vals = _eval_null_batch(sh_mat)
    sh_med = float(np.median(sh_vals)) if len(sh_vals) else float("nan")
    sh_p95 = float(np.percentile(sh_vals, 95)) if len(sh_vals) else float("nan")
    sh_p = (
        float((1.0 + np.sum(sh_vals >= obs_abs_d)) / (len(sh_vals) + 1.0))
        if (len(sh_vals) and math.isfinite(obs_abs_d))
        else float("nan")
    )
    out["shuffled_target_null"] = {
        "cohen_d": sh_med,
        "p95_abs_d": sh_p95,
        "n_draws": int(len(sh_vals)),
        "p_permutation": sh_p,
        "p_permutation_local": sh_p,
        "detector_matched": detector,
        "window_used": w_primary,
    }

    # 5. Autocorrelated surrogate null (AR(1), integrated ARIMA(1,1,0), or raw-to-volatility matched null)
    if active_idx is not None:
        stat_name = "abs_t_stat" if detector == "slope_break" else ("abs_effect_d" if detector == "detrended_jump" else "abs_cohen_d")
        obs_stat = (
            abs(float(best_scan.get("t_stat", 0.0)))
            if detector == "slope_break"
            else abs(float(best_scan.get("cohen_d", 0.0)))
        )
        n_ar_perm = min(200, max(50, n_scan_perm))
        rng_ar = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 303, hash_salt]))
        ar_max: List[float] = []

        if detector == "volatility_shift":
            # Pipeline-matched surrogate (v7.5.0/v7.6.0): simulate raw ds.target process
            # (RW/ARIMA/AR1) and apply _volatility_deviation_series() so denominator drift
            # on unit-root random walks is faithfully reproduced under the null.
            # v7.6.0 applies Kendall/Marriott-Pope finite-sample bias correction and global
            # unit-root check (volatility breaks have no mean-step inflation of global phi).
            raw_y = np.asarray(ds.target, dtype=float)
            raw_cut = int(max(2, min(len(raw_y) - 2, int(active_idx) + 1)))
            phi_within = within_regime_ar1(raw_y, raw_cut, control=np.asarray(ds.control, dtype=float))
            phi_corr = _kendall_bias_corrected_phi(phi_within, raw_cut, len(raw_y))
            phi_raw_global = (
                float(np.corrcoef(raw_y[:-1], raw_y[1:])[0, 1])
                if len(raw_y) >= 10 and np.std(raw_y) > 0.0
                else 0.0
            )
            if not math.isfinite(phi_raw_global):
                phi_raw_global = 0.0
            dy_raw = np.diff(raw_y)
            phi_dy = 0.0
            if len(dy_raw) >= 10 and np.std(dy_raw) > 0.0:
                phi_dy = float(np.corrcoef(dy_raw[:-1], dy_raw[1:])[0, 1])
                if not math.isfinite(phi_dy):
                    phi_dy = 0.0
            use_rw = ((phi_corr >= 0.85) or (phi_raw_global >= 0.95)) and (abs(phi_dy) < 0.25)
            use_arima = (not use_rw) and (phi_corr >= 0.75) and (phi_dy >= 0.25)
            surrogate_model = (
                "vol_arima_0_1_0" if use_rw else ("vol_arima_1_1_0" if use_arima else "vol_ar1")
            )
            phi_sim = 1.0 if use_rw else (float(phi_dy) if use_arima else float(phi_corr))
            y0_raw = float(raw_y[0]) if len(raw_y) else 0.0
            mu_raw = float(np.mean(raw_y)) if len(raw_y) else 0.0
            sd_raw = float(np.std(raw_y)) if float(np.std(raw_y)) > 0.0 else 1.0
            sd_dy = float(np.std(dy_raw)) if (len(dy_raw) and float(np.std(dy_raw)) > 0.0) else 1.0
            if use_rw:
                sim_raw_mat = _simulate_rw_batch(n_ar_perm, len(raw_y), y0_raw, sd_dy, rng_ar)
            elif use_arima:
                sim_raw_mat = _simulate_arima110_batch(n_ar_perm, len(raw_y), phi_dy, rng_ar)
            else:
                sim_raw_mat = mu_raw + _simulate_ar1_batch(n_ar_perm, len(raw_y), phi_sim, sd_raw, rng_ar)
            sim_vol_mat = _volatility_deviation_batch(sim_raw_mat)
            w_vol = int(max(cfg.min_group, min(w_primary, max(cfg.min_group, sim_vol_mat.shape[1] // 3))))
            vals_vol = _sliding_cohen_d_batch(sim_vol_mat, w_vol)
            ar_max = vals_vol[np.isfinite(vals_vol)].tolist()
        else:
            phi_within = within_regime_ar1(active_target, int(active_idx), control=active_control)
            phi_corr = _kendall_bias_corrected_phi(phi_within, int(active_idx), len(active_target))
            dy = np.diff(active_target)
            phi_dy = 0.0
            if len(dy) >= 10 and np.std(dy) > 0.0:
                phi_dy = float(np.corrcoef(dy[:-1], dy[1:])[0, 1])
                if not math.isfinite(phi_dy):
                    phi_dy = 0.0
            use_arima = (phi_corr >= 0.75) and (phi_dy >= 0.25)
            surrogate_model = "arima_1_1_0" if use_arima else "ar1"
            phi_sim = (
                float(phi_dy)
                if use_arima
                else (max(phi_corr, 0.98) if (phi_corr >= 0.80 and abs(phi_dy) < 0.25) else phi_corr)
            )
            w_eff = int(max(8 if detector == "slope_break" else 6, min(w_primary, len(active_target) // 3)))
            sim_mat = (
                _simulate_arima110_batch(n_ar_perm, len(active_target), phi_dy, rng_ar)
                if use_arima
                else _simulate_ar1_batch(n_ar_perm, len(active_target), phi_sim, 1.0, rng_ar)
            )
            if detector == "slope_break":
                vals_ar = _local_linear_stats_batch(sim_mat, w_eff, stat="slope", control=active_control)
            elif detector == "detrended_jump":
                vals_ar = _local_linear_stats_batch(sim_mat, w_eff, stat="jump", control=active_control)
            else:
                w_ar = int(max(cfg.min_group, min(w_primary, max(cfg.min_group, len(active_target) // 3))))
                vals_ar = _sliding_cohen_d_batch(sim_mat, w_ar)
            ar_max = vals_ar[np.isfinite(vals_ar)].tolist()
        p_ar1 = (
            (1.0 + float(np.sum(np.asarray(ar_max) >= obs_stat))) / (len(ar_max) + 1.0)
            if ar_max
            else float("nan")
        )
        out["ar1_surrogate_null"] = {
            "phi_within": float(phi_within),
            "phi_within_model": "two_lines_x",
            "phi_within_kendall": float(phi_corr),
            "phi_diff1": float(phi_dy),
            "phi_simulated": float(phi_sim),
            "surrogate_model": surrogate_model,
            "statistic_tested": stat_name,
            "observed_stat": float(obs_stat),
            "p_ar1_scan_corrected": float(p_ar1),
            "ar1_null_p95": float(np.percentile(ar_max, 95)) if ar_max else float("nan"),
            "ar1_null_p95_abs_d": float(np.percentile(ar_max, 95)) if ar_max else float("nan"),
            "note": f"tests whether observed scan statistic exceeds a matched {surrogate_model.upper()} surrogate without break",
        }

    # 6. Split-half diagnostic matched to active detector (same relative window proportion)
    half = len(active_target) // 2
    w_half = max(cfg.min_group, min(w_primary, max(cfg.min_group, half // 3)))
    h1 = _scan_active_channel(
        active_control[:half],
        active_target[:half],
        detector=detector,
        window=w_half,
        min_group=cfg.min_group,
        seed=cfg.seed + 3,
        n_boot=20,
        n_perm=50,
        compute_scan_p=True,
        n_scan_perm=min(100, n_scan_perm),
    )
    h2 = _scan_active_channel(
        active_control[half:],
        active_target[half:],
        detector=detector,
        window=w_half,
        min_group=cfg.min_group,
        seed=cfg.seed + 4,
        n_boot=20,
        n_perm=50,
        compute_scan_p=True,
        n_scan_perm=min(100, n_scan_perm),
    )
    d1 = _safe_float(h1.get("cohen_d"))
    d2 = _safe_float(h2.get("cohen_d"))
    p1_h = _safe_float(h1.get("p_permutation_scan_corrected"))
    p2_h = _safe_float(h2.get("p_permutation_scan_corrected"))
    opposite_sig = (
        math.isfinite(d1)
        and math.isfinite(d2)
        and (d1 * d2 < 0.0)
        and math.isfinite(p1_h)
        and math.isfinite(p2_h)
        and p1_h <= 0.05
        and p2_h <= 0.05
    )
    out["split_half"] = {
        "half1_idx": h1.get("idx"),
        "half1_d": d1,
        "half1_p_scan_corrected": p1_h,
        "half2_idx": h2.get("idx"),
        "half2_d": d2,
        "half2_p_scan_corrected": p2_h,
        "opposite_significant_halves": bool(opposite_sig),
        "agreement": "opposite strong splits in both halves suggest wandering/non-stationary drift rather than one stable threshold",
    }

    # 7. Multi-window stability (penalized wrt 20% of control span so random picks don't score 0.9+)
    scans: List[float] = []
    for w in cfg.window_sizes:
        if detector == "detrended_jump" and np.all(np.isfinite(target)) and len(target) >= 2 * max(6, w) + 2:
            w_eff = int(max(6, min(w, len(target) // 3)))
            idx_j, dj, _ = _local_linear_stats_vec(np.asarray(target, dtype=float), w_eff, control=control)
            if len(dj):
                best_i = int(idx_j[int(np.argmax(np.abs(dj)))])
                scans.append(float(control[best_i]))
        elif detector == "slope_break" and np.all(np.isfinite(target)) and len(target) >= 2 * max(8, w) + 2:
            w_eff = int(max(8, min(w, len(target) // 3)))
            idx_s, _, ts = _local_linear_stats_vec(np.asarray(target, dtype=float), w_eff, control=control)
            if len(ts):
                best_is = int(idx_s[int(np.argmax(np.abs(ts)))])
                scans.append(float(control[best_is]))
        else:
            s = scan_threshold(
                active_control,
                active_target,
                window=w,
                min_group=cfg.min_group,
                n_boot=20,
                n_perm=50,
                seed=cfg.seed,
                compute_scan_p=False,
            )
            if s.get("status") == "ok":
                scans.append(float(s["control_value"]))
    ctrl_span = float(np.ptp(control)) if float(np.ptp(control)) > 0.0 else 1.0
    if len(scans) >= 2:
        stab = max(0.0, 1.0 - float(np.std(scans)) / (0.20 * ctrl_span))
    else:
        stab = 0.0
    out["multi_window"] = {
        "threshold_values": scans,
        "std_thresholds": float(np.std(scans)) if len(scans) >= 2 else float("nan"),
        "stability": float(stab),
        "n_windows": len(scans),
        "note": (
            "single valid window = stability NOT proven (0.0)"
            if len(scans) < 2
            else "stability measured against 20% of control span"
        ),
    }

    # 8. Multi-seed permutation stability
    ps = [
        permutation_p_value(active_target[:active_idx], active_target[active_idx:], n_perm=100, seed=cfg.seed + i)
        if active_idx is not None
        else float("nan")
        for i in range(5)
    ]
    out["multi_seed_p"] = {
        "p_values": ps,
        "p_max": float(np.nanmax(ps)) if len(ps) else float("nan"),
    }

    # 9. Optional harmonic ablation test (P4)
    if cfg.harmonic_ablation and idx is not None:
        harm_ds: List[float] = []
        for trial in range(10):
            r = np.random.default_rng(cfg.seed + 100 + trial)
            mask = r.random(len(target)) < cfg.harmonic_prob
            jitter = np.zeros_like(target)
            scale_j = 0.05 * std_t * (PHI if trial % 2 == 0 else PI)
            jitter[mask] = r.normal(0.0, scale_j, size=int(np.sum(mask)))
            hs = scan_threshold(
                control,
                target + jitter,
                window=w_primary,
                min_group=cfg.min_group,
                n_boot=20,
                n_perm=50,
                seed=cfg.seed + 100 + trial,
                compute_scan_p=False,
            )
            harm_ds.append(_safe_float(hs.get("cohen_d")))
        out["harmonic_ablation"] = {
            "cohen_d_with_harmonic_jitter_median": float(np.nanmedian(harm_ds))
            if harm_ds
            else float("nan"),
            "cohen_d_observed": float(best_scan["cohen_d"]),
            "interpretation": "if median collapses under mild perturbation, reject threshold",
        }

    return out


def _causal_deseasonalize_prefix(
    y_train: np.ndarray,
    y_test: np.ndarray,
    test_start_idx: int,
    min_dom_frac: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit dominant harmonic seasonal wave strictly on y_train and project onto y_test.

    Guarantees zero future leakage: mutating y_test leaves the returned deseasonalized
    training prefix bit-for-bit identical.
    """
    n_tr = len(y_train)
    if n_tr < 24 or not np.all(np.isfinite(y_train)):
        return y_train.copy(), y_test.copy()
    yc = y_train - float(np.mean(y_train))
    spec = np.fft.rfft(yc)
    power = np.abs(spec) ** 2
    if len(power) <= 5:
        return y_train.copy(), y_test.copy()
    total_ac = float(np.sum(power[1:]))
    if total_ac <= 0.0:
        return y_train.copy(), y_test.copy()
    k_dom = 3 + int(np.argmax(power[3:]))
    med_p = float(np.median(power[3:]))
    cluster_bins = [
        k
        for k in (k_dom - 1, k_dom, k_dom + 1)
        if 3 <= k < len(spec) and (k == k_dom or power[k] > 10.0 * med_p)
    ]
    dom_frac = float(sum(power[k] for k in cluster_bins) / total_ac)
    if dom_frac < min_dom_frac:
        return y_train.copy(), y_test.copy()

    harm_bins: List[int] = []
    for m in (1, 2, 3, 4):
        center = m * k_dom
        for kb in (center - 1, center, center + 1):
            if 3 <= kb < len(spec) and (kb in cluster_bins or (m > 1 and power[kb] > 10.0 * med_p)):
                harm_bins.append(kb)
    harm_bins = sorted(set(harm_bins))
    if not harm_bins:
        return y_train.copy(), y_test.copy()

    t_tr = np.arange(n_tr, dtype=float)
    t_te = np.arange(int(test_start_idx), int(test_start_idx) + len(y_test), dtype=float)
    cols_tr = [np.ones(n_tr, dtype=float)]
    cols_te = [np.ones(len(y_test), dtype=float)]
    for kb in harm_bins:
        omega = 2.0 * math.pi * float(kb) / float(n_tr)
        cols_tr.append(np.cos(omega * t_tr))
        cols_tr.append(np.sin(omega * t_tr))
        cols_te.append(np.cos(omega * t_te))
        cols_te.append(np.sin(omega * t_te))
    x_tr = np.column_stack(cols_tr)
    x_te = np.column_stack(cols_te)
    coef, *_ = np.linalg.lstsq(x_tr, yc, rcond=None)
    # Remove only periodic harmonics (exclude intercept coef[0] so regime mean is preserved)
    seas_tr = x_tr[:, 1:] @ coef[1:]
    seas_te = x_te[:, 1:] @ coef[1:]
    return y_train - seas_tr, y_test - seas_te


def _causal_volatility_prefix(
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit volatility scaling (sd_tr, med_tr) strictly on y_train and transform y_test causally."""
    y_tr = np.asarray(y_train, dtype=float)
    y_te = np.asarray(y_test, dtype=float)
    if len(y_tr) < 4:
        return np.array([], dtype=float), np.array([], dtype=float)
    sd_tr = float(np.std(y_tr))
    if not math.isfinite(sd_tr) or sd_tr <= 0.0:
        sd_tr = 1.0
    dy_tr = np.diff(y_tr)
    denom_tr = np.maximum(0.5 * (np.abs(y_tr[:-1]) + np.abs(y_tr[1:])), sd_tr)
    rel_tr = dy_tr / denom_tr
    med_tr = float(np.median(rel_tr))
    vy_tr = np.abs(rel_tr - med_tr)

    if len(y_te) == 0:
        return vy_tr, np.array([], dtype=float)
    y_bridge = np.concatenate(([y_tr[-1]], y_te))
    dy_te = np.diff(y_bridge)
    denom_te = np.maximum(0.5 * (np.abs(y_bridge[:-1]) + np.abs(y_bridge[1:])), sd_tr)
    rel_te = dy_te / denom_te
    vy_te = np.abs(rel_te - med_tr)
    return vy_tr, vy_te


def _select_prefix_window(train_end: int, cfg: UniversalConfig) -> int:
    """Select walk-forward window size strictly from the past prefix length ``train_end``."""
    max_w = max(int(cfg.min_group), int(train_end) // 3)
    if cfg.use_relative_windows:
        return int(max(int(cfg.min_group), min(80, max_w, max(int(cfg.min_group), int(train_end) // 5))))
    w0 = int(cfg.window_sizes[0]) if cfg.window_sizes else 80
    return int(max(int(cfg.min_group), min(w0, max_w)))


def _select_prefix_detector(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: int,
    cfg: UniversalConfig,
    split_seed: int,
) -> str:
    """Select the structural break channel strictly on the past prefix ``(x_tr, y_tr)``.

    Applies the exact frozen routing thresholds without ever inspecting observations
    at or after ``train_end``.
    """
    if cfg.detection_mode != "auto":
        return "level_shift"

    n_tr = len(y_tr)
    if n_tr < 2 * int(cfg.min_group) + 4 or not np.all(np.isfinite(y_tr)):
        return "level_shift"

    d_raw, idx_raw = _scan_max_d(x_tr, y_tr, window=w_tr, min_group=cfg.min_group)
    if idx_raw is None or not math.isfinite(d_raw):
        return "level_shift"

    phi_raw = within_regime_ar1(y_tr, int(idx_raw), control=x_tr)
    dy = np.diff(y_tr)
    phi_dy = 0.0
    if len(dy) >= 10 and float(np.std(dy)) > 0.0:
        c_dy = float(np.corrcoef(dy[:-1], dy[1:])[0, 1])
        if math.isfinite(c_dy):
            phi_dy = c_dy

    try:
        rho = float(pd.Series(x_tr).corr(pd.Series(y_tr), method="spearman"))
    except Exception:
        rho = 0.0

    # 1. Monotonic piecewise slope break on physical x_tr + quadratic curvature guard
    if math.isfinite(rho) and abs(rho) >= 0.85 and n_tr >= 2 * max(8, w_tr) + 2:
        w_s = int(max(8, min(w_tr, n_tr // 3)))
        idx_s, _, ts = _local_linear_stats_vec(y_tr, w_s, control=x_tr)
        if len(ts) > 0:
            p_s = int(np.argmax(np.abs(ts)))
            best_is = int(idx_s[p_s])
            best_ts = float(ts[p_s])
            if abs(best_ts) >= 4.0:
                u_phys, _ = _normalized_control_axis(n_tr, x_tr)
                y_tr_c = y_tr - float(np.mean(y_tr))
                yhat_lin = np.polyval(np.polyfit(u_phys, y_tr_c, 1), u_phys)
                res_lin = y_tr_c - yhat_lin
                phi_s = within_regime_ar1(y_tr, best_is, control=x_tr)
                if phi_s < 0.45:
                    # Competing smooth quadratic null H0_quad strictly on prefix
                    yhat_q = np.polyval(np.polyfit(u_phys, y_tr_c, 2), u_phys)
                    res_q = y_tr_c - yhat_q
                    sse_quad = float(np.sum(res_q * res_q))
                    u0 = float(u_phys[best_is])
                    design_h = np.column_stack([np.ones(n_tr, dtype=float), u_phys, np.maximum(u_phys - u0, 0.0)])
                    coef_h, *_ = np.linalg.lstsq(design_h, y_tr_c, rcond=None)
                    res_h = y_tr_c - (design_h @ coef_h)
                    sse_hinge = float(np.sum(res_h * res_h))
                    delta_bic_hq = float(
                        n_tr * math.log(max(sse_quad, 1e-18) / max(sse_hinge, 1e-18)) - math.log(max(n_tr, 2))
                    )
                    if delta_bic_hq > 0.0:
                        bl_s = max(4, int(round(math.sqrt(n_tr) / 2.0)))
                        rng_s = np.random.default_rng(np.random.SeedSequence([int(split_seed), 302, n_tr]))
                        rb_lin = _block_permute_batch(res_lin, bl_s, 80, rng_s)
                        s_vals = _local_linear_stats_batch(yhat_lin[None, :] + rb_lin, w_s, stat="slope", control=x_tr)
                        s_vals = s_vals[np.isfinite(s_vals)]
                        p_lin = float((1.0 + np.sum(s_vals >= abs(best_ts))) / (len(s_vals) + 1.0)) if len(s_vals) else 1.0
                        rng_q = np.random.default_rng(np.random.SeedSequence([int(split_seed), 309, n_tr]))
                        rb_q = _block_permute_batch(res_q, bl_s, 80, rng_q)
                        q_vals = _local_linear_stats_batch(yhat_q[None, :] + rb_q, w_s, stat="slope", control=x_tr)
                        q_vals = q_vals[np.isfinite(q_vals)]
                        p_quad = float((1.0 + np.sum(q_vals >= abs(best_ts))) / (len(q_vals) + 1.0)) if len(q_vals) else 1.0
                        if max(p_lin, p_quad) <= 0.05:
                            return "slope_break"

    # 2. Abrupt jump masked by strong oscillation / autocorrelation
    if phi_raw >= 0.55 and phi_dy <= -0.15 and n_tr >= 2 * max(6, w_tr) + 2:
        w_j = int(max(6, min(w_tr, n_tr // 3)))
        idx_j, dj, _ = _local_linear_stats_vec(y_tr, w_j, control=x_tr)
        if len(dj) > 0:
            p_j = int(np.argmax(np.abs(dj)))
            best_dj = float(dj[p_j])
            best_tj = abs(best_dj) * math.sqrt(w_j / 2.0)
            if abs(best_dj) >= 2.0 and best_tj >= 4.0:
                u_phys, _ = _normalized_control_axis(n_tr, x_tr)
                yhat_lin = np.polyval(np.polyfit(u_phys, y_tr, 1), u_phys)
                res_lin = y_tr - yhat_lin
                bl_j = max(4, int(round(math.sqrt(n_tr) / 2.0)))
                rng_j = np.random.default_rng(np.random.SeedSequence([int(split_seed), 301, n_tr]))
                rb_j = _block_permute_batch(res_lin, bl_j, 80, rng_j)
                j_vals = _local_linear_stats_batch(yhat_lin[None, :] + rb_j, w_j, stat="jump", control=x_tr)
                j_vals = j_vals[np.isfinite(j_vals)]
                p_j_val = float((1.0 + np.sum(j_vals >= abs(best_dj))) / (len(j_vals) + 1.0)) if len(j_vals) else 1.0
                if p_j_val <= 0.05:
                    return "detrended_jump"

    # 3. Unit-root random walk with dispersion / volatility regime shift
    if phi_raw >= 0.70 and abs(phi_dy) <= 0.25 and n_tr >= 2 * max(8, w_tr) + 4:
        vy_tr, _ = _causal_volatility_prefix(y_tr, y_tr[:0])
        if len(vy_tr) >= 2 * int(cfg.min_group) + 2:
            w_v = int(max(int(cfg.min_group), min(w_tr, len(vy_tr) // 3)))
            d_v, idx_v = _scan_max_d(x_tr[1:], vy_tr, window=w_v, min_group=cfg.min_group)
            if idx_v is not None and math.isfinite(d_v) and abs(d_v) >= 0.50:
                p_v, _, _ = scan_corrected_p(
                    x_tr[1:], vy_tr, window=w_v, min_group=cfg.min_group, n_perm=80, seed=int(split_seed) + 307
                )
                if math.isfinite(p_v) and p_v <= 0.05:
                    return "volatility_shift"

    # 4. Dominant periodic / seasonal cycle masking underlying shift
    if n_tr >= 24:
        deseas = _deseasonalize_fft_dominant(y_tr)
        if deseas is not None:
            y_des, dom_frac, _, _ = deseas
            if dom_frac >= 0.50:
                w_d = int(max(int(cfg.min_group), min(w_tr, n_tr // 3)))
                d_des, idx_des = _scan_max_d(x_tr, y_des, window=w_d, min_group=cfg.min_group)
                if (
                    idx_des is not None
                    and math.isfinite(d_des)
                    and abs(d_des) >= max(0.80, 1.50 * abs(d_raw))
                ):
                    p_des, _, _ = scan_corrected_p(
                        x_tr, y_des, window=w_d, min_group=cfg.min_group, n_perm=80, seed=int(split_seed) + 311
                    )
                    if math.isfinite(p_des) and p_des <= 0.05:
                        return "deseasonalized_shift"

    return "level_shift"


def walk_forward(
    ds: UniversalDataset,
    best_scan: Dict[str, Any],
    cfg: UniversalConfig,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Strictly causal expanding-window persistence validation (v7.9.1).

    In every expanding split ``s``, the window size (``window_train``), structural
    detector channel (``detector_train``), channel preprocessing (harmonic
    deseasonalization or volatility scaling), and threshold are selected and fit
    STRICTLY on the past prefix ``[:train_end]``, then projected onto the unseen
    future block ``[test_start:test_end]``. Never reads ``best_scan['detector']``
    or ``best_scan['window_used']`` from the full series.

    Guarantee: for two series of equal length ``n`` that are identical up to index
    ``cutoff``, mutating only observations ``>= cutoff`` leaves ``detector_train``,
    ``window_train``, and decisions bit-for-bit identical on every split finished
    before ``cutoff`` (and leaves training selection/fit identical on the split
    whose ``train_end <= cutoff``).

    Reports ``persistence_rate`` (fraction of voted splits whose future regime aligns
    with the post-break side learned on the past prefix), while retaining ``mean_f1``
    as a documented backward-compatible alias.
    """
    n = ds.n
    if n < 2 * int(cfg.min_group) + 8:
        return {"status": "no_threshold"}

    edges = np.linspace(0, n, n_splits + 1).astype(int)
    successes, trials, abstentions = 0, 0, 0
    details: List[Dict[str, Any]] = []

    for s in range(n_splits - 1):
        train_end = int(edges[s + 1])
        test_a, test_b = int(edges[s + 1]), int(edges[s + 2])
        if test_b - test_a < 8 or train_end < 2 * int(cfg.min_group) + 4:
            continue

        raw_ctrl_tr = np.asarray(ds.control[:train_end], dtype=float)
        raw_ctrl_te = np.asarray(ds.control[test_a:test_b], dtype=float)
        raw_tr = np.asarray(ds.target[:train_end], dtype=float)
        raw_te = np.asarray(ds.target[test_a:test_b], dtype=float)

        w_tr = _select_prefix_window(train_end, cfg)
        split_seed = int(cfg.seed) + 1009 * (s + 1)
        det_s = _select_prefix_detector(raw_ctrl_tr, raw_tr, w_tr, cfg, split_seed=split_seed)
        base_meta = {
            "split": int(s),
            "train_end": int(train_end),
            "test_start": int(test_a),
            "test_end": int(test_b),
            "detector_train": det_s,
            "window_train": int(w_tr),
        }

        if det_s == "slope_break":
            w_sb = max(8, min(w_tr, train_end // 3))
            idx_s, _, ts = _local_linear_stats_vec(raw_tr, w_sb, control=raw_ctrl_tr)
            if len(ts) == 0:
                continue
            pos = int(np.argmax(np.abs(ts)))
            t_max = float(ts[pos])
            d_eq = float(t_max / math.sqrt(w_sb))
            if abs(t_max) < 3.0:
                abstentions += 1
                details.append({**base_meta, "abstained": True, "t_train": t_max, "d_train": d_eq})
                continue
            cut_tr = int(idx_s[pos])
            x_pre = raw_ctrl_tr[:cut_tr]
            x_post = raw_ctrl_tr[cut_tr:train_end]
            x_test = raw_ctrl_te
            if (
                len(x_pre) < 4
                or len(x_post) < 4
                or float(np.ptp(x_pre)) <= 0.0
                or float(np.ptp(x_post)) <= 0.0
                or float(np.ptp(x_test)) <= 0.0
            ):
                continue
            b_pre = float(np.polyfit(x_pre - float(np.mean(x_pre)), raw_tr[:cut_tr], 1)[0])
            b_post = float(np.polyfit(x_post - float(np.mean(x_post)), raw_tr[cut_tr:train_end], 1)[0])
            b_test = float(np.polyfit(x_test - float(np.mean(x_test)), raw_te, 1)[0])
            ok = abs(b_test - b_post) < abs(b_test - b_pre)
            successes += int(ok)
            trials += 1
            details.append(
                {
                    **base_meta,
                    "t_train": t_max,
                    "d_train": d_eq,
                    "b_pre": b_pre,
                    "b_post": b_post,
                    "b_test": b_test,
                    "success": bool(ok),
                    "case": "slope_continuation",
                }
            )
            continue

        # Strictly causal prefix preprocessing per split
        if det_s == "volatility_shift" and len(raw_tr) >= 4:
            train_y, test_y = _causal_volatility_prefix(raw_tr, raw_te)
            train_ctrl = raw_ctrl_tr[1:]
            test_ctrl = raw_ctrl_te
        elif det_s == "deseasonalized_shift" and len(raw_tr) >= 24:
            train_y, test_y = _causal_deseasonalize_prefix(raw_tr, raw_te, test_start_idx=test_a)
            train_ctrl = raw_ctrl_tr
            test_ctrl = raw_ctrl_te
        else:
            train_y, test_y = raw_tr, raw_te
            train_ctrl = raw_ctrl_tr
            test_ctrl = raw_ctrl_te

        if len(train_y) < 2 * int(cfg.min_group) + 4 or len(test_y) < 8:
            continue

        if det_s == "detrended_jump":
            w_dj = max(6, min(w_tr, len(train_y) // 3))
            idx_j, dj, _ = _local_linear_stats_vec(train_y, w_dj, control=train_ctrl)
            if len(dj) == 0:
                continue
            pos = int(np.argmax(np.abs(dj)))
            d_train = float(dj[pos])
            if abs(d_train) < 2.0:
                abstentions += 1
                details.append({**base_meta, "abstained": True, "d_train": d_train})
                continue
            cut_tr = int(idx_j[pos])
            thr = float(train_ctrl[cut_tr])
            train_scan = {"status": "ok", "control_value": thr, "cohen_d": d_train}
        else:
            train_scan = scan_threshold(
                train_ctrl,
                train_y,
                window=w_tr,
                min_group=cfg.min_group,
                n_boot=20,
                n_perm=50,
                seed=int(cfg.seed) + s,
                compute_scan_p=False,
            )
            if train_scan.get("status") != "ok":
                continue
            if abs(train_scan.get("cohen_d", 0.0)) < 0.5:
                abstentions += 1
                details.append(
                    {
                        **base_meta,
                        "abstained": True,
                        "d_train": float(train_scan.get("cohen_d", 0.0)),
                    }
                )
                continue

        thr = float(train_scan["control_value"])
        d_train = float(train_scan["cohen_d"])
        train_pre = train_y[train_ctrl <= thr]
        train_post = train_y[train_ctrl > thr]
        mask_post = test_ctrl > thr

        if int(np.sum(mask_post)) >= 4 and int(np.sum(~mask_post)) >= 4:
            d_test = cohen_d(test_y[~mask_post], test_y[mask_post])
            ok = math.isfinite(d_test) and (d_test * d_train > 0.0) and abs(d_test) > 0.5
            successes += int(ok)
            trials += 1
            details.append(
                {
                    **base_meta,
                    "d_train": d_train,
                    "d_test": float(d_test),
                    "success": bool(ok),
                    "case": "both_sides",
                }
            )
        elif int(np.sum(mask_post)) >= 4:
            if len(train_pre) < 4 or len(train_post) < 4:
                continue
            d_vs_pre = cohen_d(train_pre, test_y)
            d_vs_post = cohen_d(train_post, test_y)
            ok = (
                math.isfinite(d_vs_pre)
                and math.isfinite(d_vs_post)
                and abs(d_vs_post) < abs(d_vs_pre)
                and abs(d_vs_pre) > 0.5
            )
            successes += int(ok)
            trials += 1
            details.append(
                {
                    **base_meta,
                    "d_train": d_train,
                    "d_test_future_vs_pre": float(d_vs_pre),
                    "d_test_future_vs_post": float(d_vs_post),
                    "success": bool(ok),
                    "case": "future_all_post",
                }
            )
        elif int(np.sum(~mask_post)) >= 4:
            if len(train_pre) < 4 or len(train_post) < 4:
                continue
            d_vs_pre = cohen_d(train_pre, test_y)
            d_vs_post = cohen_d(train_post, test_y)
            ok = (
                math.isfinite(d_vs_pre)
                and math.isfinite(d_vs_post)
                and abs(d_vs_pre) < abs(d_vs_post)
                and abs(d_vs_post) > 0.5
            )
            successes += int(ok)
            trials += 1
            details.append(
                {
                    **base_meta,
                    "d_train": d_train,
                    "d_test_future_vs_pre": float(d_vs_pre),
                    "d_test_future_vs_post": float(d_vs_post),
                    "success": bool(ok),
                    "case": "future_all_pre",
                }
            )

    total = trials + abstentions
    metric_def = (
        "strictly causal expanding-window regime-persistence rate across voted splits "
        "(window, detector, preprocessing, and threshold selected strictly on [:train_end]; "
        "mean_f1 retained as backward-compatible alias; not event-matched breakpoint F1)"
    )
    scope_fields = {
        "strictly_causal": True,
        "detector_selection_scope": "past_prefix_only",
        "window_selection_scope": "past_prefix_only",
        "detectors_selected_by_split": [d.get("detector_train") for d in details],
        "causal_scope": (
            "strictly causal end-to-end: per-split window, detector channel, preprocessing, "
            "and threshold are selected and fit strictly on the past prefix [:train_end]"
        ),
    }
    if trials == 0:
        return {
            "status": "insufficient_splits",
            "persistence_rate": 0.0,
            "persistence_rate_conservative": 0.0,
            "n_voted": 0,
            "n_abstained": int(abstentions),
            "causal_prefix_preprocessing": True,
            **scope_fields,
            "metric_definition": metric_def,
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_f1": 0.0,
            "mean_f1_conservative": 0.0,
            "n_splits_used": 0,
            "n_abstentions": int(abstentions),
            "n_splits_total": int(total),
            "successes": 0,
            "details": details,
        }

    rate = successes / trials
    rate_cons = successes / total if total > 0 else 0.0
    return {
        "status": "ok",
        "persistence_rate": float(rate),
        "persistence_rate_conservative": float(rate_cons),
        "n_voted": int(trials),
        "n_abstained": int(abstentions),
        "causal_prefix_preprocessing": True,
        **scope_fields,
        "metric_definition": metric_def,
        "mean_precision": float(rate),
        "mean_recall": float(rate),
        "mean_f1": float(rate),
        "mean_f1_conservative": float(rate_cons),
        "n_splits_used": int(trials),
        "n_abstentions": int(abstentions),
        "n_splits_total": int(total),
        "successes": int(successes),
        "details": details,
    }


def grade_evidence(
    best_scan: Dict[str, Any],
    falsif: Dict[str, Any],
    wf: Dict[str, Any],
    cfg: UniversalConfig,
) -> Dict[str, Any]:
    """Assign conservative evidence grade A/B/C/D for threshold existence (never prediction proof)."""
    rules = cfg.grade_rules
    if best_scan.get("status") != "ok":
        return {
            "grade": "D",
            "verdict": "no evidence — no finite threshold found",
            "reasons": ["scan produced no finite threshold"],
            "checks": {},
            "n_checks_passed": 0,
        }

    reasons: List[str] = []
    detector = best_scan.get("detector", "level_shift")

    ok_d = abs(best_scan["cohen_d"]) >= rules["min_cohen_d"]
    p_perm = best_scan.get("p_channel_adjusted", best_scan.get("p_scan_null"))
    null_model = str(best_scan.get("null_model", "target_permutation_scan"))
    n_fam = best_scan.get("n_channels_family")
    p_desc = (
        f"p[{null_model}; holm_m={n_fam}]"
        if (isinstance(n_fam, int) and n_fam > 1 and best_scan.get("p_channel_adjusted") is not None)
        else f"p[{null_model}]"
    )
    ok_p = p_perm is not None and math.isfinite(p_perm) and p_perm <= rules["max_p_perm"]

    stab = falsif.get("multi_window", {}).get("stability", 0.0)
    ok_stab = stab >= rules["min_stability"]

    wf_f1 = wf.get("mean_f1", 0.0) if isinstance(wf, dict) else 0.0
    wf_votes = wf.get("n_splits_used", 0) if isinstance(wf, dict) else 0
    ok_wf = (wf_f1 >= rules["min_walkforward_f1"]) and (wf_votes >= 2)

    if not ok_d:
        reasons.append(f"|effect_d|={abs(best_scan['cohen_d']):.2f} < {rules['min_cohen_d']}")
    if not ok_p:
        reasons.append(f"{p_desc}={p_perm} > {rules['max_p_perm']}")
    if not ok_stab:
        reasons.append(f"multi-window stability={stab:.2f} < {rules['min_stability']}")
    if not ok_wf:
        if wf_votes < 2:
            abst = wf.get("n_abstentions", 0) if isinstance(wf, dict) else 0
            reasons.append(f"walk-forward: only {wf_votes} voted split(s), need >= 2 (abstentions={abst})")
        else:
            reasons.append(f"walk-forward F1={wf_f1:.2f} < {rules['min_walkforward_f1']}")

    # White noise null check
    wn = falsif.get("white_noise_null", {})
    ok_white = True
    if math.isfinite(wn.get("cohen_d", float("nan"))) and math.isfinite(best_scan.get("cohen_d", float("nan"))):
        ok_white = abs(wn["cohen_d"]) < 0.5 * abs(best_scan["cohen_d"])
        if not ok_white:
            reasons.append("white-noise null achieved comparable |d| — non-specific detector")

    # Permuted control at fixed cut check
    pc = falsif.get("permuted_control_same_cut", {})
    ok_perm_ctrl = True
    if math.isfinite(pc.get("d_permuted_median", float("nan"))):
        ok_perm_ctrl = abs(pc["d_permuted_median"]) < 0.5 * abs(best_scan["cohen_d"])
        if not ok_perm_ctrl:
            reasons.append("permuted control did not collapse effect size")

    # Shuffled target null check
    sh = falsif.get("shuffled_target_null", {})
    ok_shuffled = True
    if math.isfinite(sh.get("cohen_d", float("nan"))):
        ok_shuffled = abs(sh["cohen_d"]) < 0.5 * abs(best_scan["cohen_d"])
        if not ok_shuffled:
            reasons.append("shuffled-target null produced comparable |d|")

    # Autocorrelated surrogate null check across ALL detectors and trends (AR(1) or ARIMA(1,1,0))
    rho = falsif.get("trend_spearman", {}).get("rho_control_target", float("nan"))
    is_strong_monotone = math.isfinite(rho) and abs(rho) >= 0.85
    ar1 = falsif.get("ar1_surrogate_null", {})
    ok_ar1 = True
    p_ar1 = ar1.get("p_ar1_scan_corrected", float("nan"))
    if math.isfinite(p_ar1):
        phi_sim = float(ar1.get("phi_simulated", 0.0))
        phi_within_ar = float(ar1.get("phi_within", phi_sim))
        surr_model = str(ar1.get("surrogate_model", "ar1"))
        triggered = (phi_within_ar >= 0.65) or (phi_sim >= 0.65) or (surr_model == "arima_1_1_0")
        if triggered and p_ar1 > rules["max_p_perm"]:
            ok_ar1 = False
            reasons.append(
                f"{surr_model.upper()} surrogate null failed ({detector}, phi={phi_sim:.2f}, p_ar1={p_ar1:.3f} > {rules['max_p_perm']}) — break may be autocorrelation/random-walk artifact"
            )

    # Split-half opposite significant signs check
    shalf = falsif.get("split_half", {})
    opp_sig = bool(shalf.get("opposite_significant_halves", False))
    if opp_sig:
        reasons.append("split-half produced opposite significant effects — non-stationary drift suspected")

    checks_list = [ok_d, ok_p, ok_stab, ok_wf, ok_white]
    n_ok = sum(checks_list)
    grade = "A" if n_ok == 5 and not reasons else ("B" if n_ok >= 4 else ("C" if n_ok == 3 else "D"))

    # Hard statistical caps:
    # 1) If scan-corrected null test fails, cap at D.
    if not ok_p:
        grade = "D"

    # 2) Strong monotonic trend cap (Spearman |rho| >= 0.85):
    #    level_shift on a smooth monotone axis -> cap at C (a mean split on a trend is not evidence)
    #    other detectors (slope_break, detrended_jump, etc.) -> cap at B (they measure shape changes)
    if is_strong_monotone:
        reasons.append(
            f"strong monotonic trend Spearman rho={rho:.2f} (detector={detector}) — break threshold may reflect smooth trend rather than discrete shift"
        )
        if detector == "level_shift":
            if grade in ("A", "B"):
                grade = "C"
        else:
            if grade == "A":
                grade = "B"

    # 3) Hard cap at C if multi-window stability or walk-forward fails (never call unstable/unvalidated break Grade B)
    if (not ok_stab or not ok_wf) and grade in ("A", "B"):
        grade = "C"

    # 4) Non-specific null or AR/random-walk failure or collapsing permutation control: cap at C
    if (not ok_white or not ok_perm_ctrl or not ok_shuffled or not ok_ar1 or opp_sig) and grade in ("A", "B"):
        grade = "C"

    # 5) Compound falsification failure -> Grade D (no evidence):
    #    - Failing the autocorrelated surrogate alongside instability, WF failure, white-noise failure, or split-half reversal
    #    - Multi-window instability combined with opposite significant split halves (non-stationary wandering drift)
    compound_ar = (not ok_ar1) and (not ok_stab or not ok_wf or not ok_white or opp_sig)
    compound_drift = (not ok_stab) and opp_sig
    if (compound_ar or compound_drift) and grade != "D":
        reasons.append(
            "compound falsification failure (autocorrelated/wandering non-stationary drift) — downgraded to Grade D"
        )
        grade = "D"

    if detector == "deseasonalized_shift" and is_strong_monotone and grade == "B":
        reasons.append(
            "boundary case: FFT deseasonalization followed by a mean shift on a strongly monotonic series "
            "is the border between a regime change and a trend with its seasonal cycle removed; "
            "Grade B names that border and is not a stronger claim"
        )

    verdict = {
        "A": "strong evidence (under this protocol — independent replication required)",
        "B": "moderate evidence",
        "C": "weak evidence — do not base decisions on this threshold",
        "D": "no evidence — do not announce a threshold",
    }[grade]

    return {
        "grade": grade,
        "verdict": verdict,
        "reasons": reasons,
        "checks": {
            "cohen_d_ok": ok_d,
            "p_perm_ok": ok_p,
            "stability_ok": ok_stab,
            "walkforward_ok": ok_wf,
            "white_null_ok": ok_white,
            "perm_control_ok": ok_perm_ctrl,
            "shuffled_null_ok": ok_shuffled,
            "ar1_surrogate_ok": ok_ar1,
            "split_half_consistent": not opp_sig,
        },
        "n_checks_passed": int(n_ok),
    }


def _holm_adjust(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down multiplicity adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(
        range(m),
        key=lambda i: float(p_values[i]) if math.isfinite(float(p_values[i])) else 1.0,
    )
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        p = float(p_values[idx]) if math.isfinite(float(p_values[idx])) else 1.0
        val = min(1.0, (m - rank) * p)
        running = max(running, val)
        adj[idx] = float(running)
    return adj


def _marriott_pope_detrend_phi(phi_within: float, cut_idx: int, n: int) -> float:
    """First-order Marriott & Pope (1954) bias correction for linearly detrended halves.

    Linearly detrending each half of length m biases positive lag-1 autocorrelation
    downward by approximately -(2 + 4*phi)/m, twice the demeaning-only bias.
    """
    if not math.isfinite(phi_within) or phi_within <= 0.0:
        return float(phi_within) if math.isfinite(phi_within) else 0.0
    m = max(12.0, float(min(max(cut_idx, 1), max(n - cut_idx, 1))))
    phi_corr = (m * float(phi_within) + 2.0) / max(m - 4.0, 1.0)
    return float(min(0.99, max(float(phi_within), phi_corr)))


def detect_multi_regime(
    control: Any,
    target: Any,
    min_group: int = 4,
    min_seg_len: Optional[int] = None,
    min_cohen_d: float = 1.00,
    alpha: float = 0.05,
    max_breaks: int = 4,
    n_perm: int = 250,
    n_surrogates: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Calibrated falsified multi-regime detector (v7.7.0).

    Two-pass domain-free algorithm (P1-P7):
    1. Pass 1 (Candidate Proposal): Top-down binary segmentation proposing up to
       ``max_breaks`` interior splits passing local scan-corrected permutation tests
       and minimum effect size ``min_cohen_d``.
    2. Pass 2 (Iterative Adjacent-Regime Surrogate Pruning): Each candidate breakpoint
       ``c_j`` is evaluated strictly on its isolated two-regime span ``[c_{j-1}, c_{j+1})``
       (uncontaminated by neighboring breaks) using:
       - scan-corrected permutation null,
       - Kendall/Marriott-Pope bias-corrected AR(1) or integrated ARIMA(1,1,0) surrogate null,
       - smooth monotonic-trend continuity guard (``|rho| >= 0.85`` without local jump),
       - Holm-Bonferroni multiplicity correction across all candidate splits.
       The single worst failing split is pruned iteratively until every remaining
       breakpoint survives all falsification gates simultaneously.
    """
    x_raw = np.asarray(control, dtype=float)
    y_raw = np.asarray(target, dtype=float)
    good = np.isfinite(x_raw) & np.isfinite(y_raw)
    x = x_raw[good]
    y = y_raw[good]
    n = len(y)

    seg_min = (
        int(max(2 * min_group + 2, min_seg_len))
        if min_seg_len is not None
        else int(max(24, min(60, n // 8)))
    )
    if n < 2 * seg_min or int(max_breaks) < 1:
        return {
            "status": "insufficient_data",
            "verdict": "no_multi_regime_evidence",
            "n_breaks": 0,
            "n_regimes": 1,
            "min_seg_len": seg_min,
            "n_candidates_proposed": 0,
            "n_candidates_pruned": 0,
            "breakpoints": [],
            "regimes": [],
        }

    # Pass 1: Top-down candidate proposal via binary segmentation
    candidates: List[int] = []
    queue: List[Tuple[int, int]] = [(0, n)]
    prop_step = 0
    n_perm_prop = int(max(80, min(150, n_perm)))

    while queue and len(candidates) < int(max_breaks):
        queue.sort(key=lambda seg: seg[1] - seg[0], reverse=True)
        lo, hi = queue.pop(0)
        seg_len = hi - lo
        if seg_len < 2 * seg_min:
            continue
        w_prop = int(max(min_group * 2, min(seg_len // 5, 50)))
        if seg_len < 2 * w_prop + 2:
            continue

        x_seg, y_seg = x[lo:hi], y[lo:hi]
        d_seg, local_idx = _scan_max_d(x_seg, y_seg, window=w_prop, min_group=min_group)
        if local_idx is None or not math.isfinite(d_seg) or abs(d_seg) < float(min_cohen_d):
            continue
        if local_idx < seg_min or (seg_len - local_idx) < seg_min:
            continue

        rng_p = np.random.default_rng(np.random.SeedSequence([int(seed), 7700, prop_step, lo, hi]))
        prop_step += 1
        p_scan_prop, _, _ = scan_corrected_p(
            x_seg, y_seg, window=w_prop, min_group=min_group, n_perm=n_perm_prop, rng=rng_p
        )
        if not math.isfinite(p_scan_prop) or p_scan_prop > float(alpha):
            continue

        g_idx = int(lo + local_idx)
        candidates.append(g_idx)
        if g_idx - lo >= 2 * seg_min:
            queue.append((lo, g_idx))
        if hi - g_idx >= 2 * seg_min:
            queue.append((g_idx, hi))

    active_cuts = sorted(set(candidates))
    n_proposed = len(active_cuts)
    n_pruned = 0
    final_evals: List[Dict[str, Any]] = []

    # Pass 2: Iterative local adjacent-regime surrogate falsification + backward pruning
    prune_round = 0
    while active_cuts:
        bounds = [0] + active_cuts + [n]
        evals: List[Dict[str, Any]] = []
        k_active = len(active_cuts)

        for j, cut_global in enumerate(active_cuts):
            b_lo, b_hi = bounds[j], bounds[j + 2]
            x_span = x[b_lo:b_hi]
            y_span = y[b_lo:b_hi]
            m_span = len(y_span)
            cut_local = int(cut_global - b_lo)
            w_loc = int(max(min_group * 2, min(cut_local, m_span - cut_local, max(min_group * 2, m_span // 5), 60)))

            pre_w = y_span[cut_local - w_loc : cut_local]
            post_w = y_span[cut_local : cut_local + w_loc]
            d_loc = float(cohen_d(pre_w, post_w))

            rng_scan = np.random.default_rng(
                np.random.SeedSequence([int(seed), 7701, prune_round, j, cut_global])
            )
            p_scan_loc, _, _ = scan_corrected_p(
                x_span, y_span, window=w_loc, min_group=min_group, n_perm=int(n_perm), rng=rng_scan
            )

            # Local Marriott-Pope (1954) detrended bias-corrected AR(1) / ARIMA(1,1,0) surrogate
            phi_w = within_regime_ar1(y_span, cut_local, control=x_span)
            phi_corr = _marriott_pope_detrend_phi(phi_w, cut_local, m_span)
            dy_span = np.diff(y_span)
            phi_dy = 0.0
            if len(dy_span) >= 10 and float(np.std(dy_span)) > 0.0:
                val_dy = float(np.corrcoef(dy_span[:-1], dy_span[1:])[0, 1])
                if math.isfinite(val_dy):
                    phi_dy = val_dy

            use_arima = (phi_corr >= 0.75) and (phi_dy >= 0.25)
            surr_model = "arima_1_1_0" if use_arima else "ar1"
            phi_sim = (
                float(phi_dy)
                if use_arima
                else (max(phi_corr, 0.98) if (phi_corr >= 0.78 and abs(phi_dy) < 0.25) else phi_corr)
            )
            rng_surr = np.random.default_rng(
                np.random.SeedSequence([int(seed), 7702, prune_round, j, cut_global])
            )
            sim_mat = (
                _simulate_arima110_batch(int(n_surrogates), m_span, phi_dy, rng_surr)
                if use_arima
                else _simulate_ar1_batch(int(n_surrogates), m_span, phi_sim, 1.0, rng_surr)
            )
            sim_vals = _sliding_cohen_d_batch(sim_mat, w_loc)
            sim_vals = sim_vals[np.isfinite(sim_vals)]
            p_surr_loc = (
                (1.0 + float(np.sum(sim_vals >= abs(d_loc)))) / (len(sim_vals) + 1.0)
                if len(sim_vals) and math.isfinite(d_loc)
                else 1.0
            )

            # Smooth monotonic trend continuity guard aligned with frozen jump_min_abs_d = 2.0
            try:
                rho_span = float(pd.Series(x_span).corr(pd.Series(y_span), method="spearman"))
            except Exception:
                rho_span = float("nan")
            smooth_artifact = False
            d_jump_loc = float("nan")
            if math.isfinite(rho_span) and abs(rho_span) >= 0.80:
                w_jmp = int(max(6, min(w_loc, cut_local, m_span - cut_local)))
                d_jump_loc = abs(_local_linear_at_cut(y_span, cut_local, w_jmp, "detrended_jump"))
                if not math.isfinite(d_jump_loc) or d_jump_loc < 2.00:
                    smooth_artifact = True

            evals.append(
                {
                    "idx": int(cut_global),
                    "control_value": float(x[cut_global]),
                    "cohen_d": d_loc,
                    "window_used": w_loc,
                    "span_start_idx": int(b_lo),
                    "span_end_idx": int(b_hi),
                    "p_scan": float(p_scan_loc) if math.isfinite(p_scan_loc) else 1.0,
                    "surrogate_model": surr_model,
                    "phi_within_marriott_pope": float(phi_corr),
                    "phi_simulated": float(phi_sim),
                    "p_surrogate": float(p_surr_loc),
                    "spearman_rho_span": float(rho_span) if math.isfinite(rho_span) else None,
                    "local_detrended_jump": float(d_jump_loc) if math.isfinite(d_jump_loc) else None,
                    "smooth_trend_artifact": bool(smooth_artifact),
                }
            )

        # Holm-Bonferroni correction across tested splits (accounting for tree search multiplicity)
        m_mult = max(k_active, n_proposed, prop_step)
        p_scan_holm = _holm_adjust([e["p_scan"] for e in evals])
        p_surr_holm = _holm_adjust([e["p_surrogate"] for e in evals])
        for j, e in enumerate(evals):
            # Scale step-down floor by full Pass 1 candidate tests to prevent post-selection inflation
            e["p_scan_holm"] = float(min(1.0, max(p_scan_holm[j], m_mult * e["p_scan"] if k_active == 1 else p_scan_holm[j])))
            e["p_surrogate_holm"] = float(min(1.0, max(p_surr_holm[j], m_mult * e["p_surrogate"] if k_active == 1 else p_surr_holm[j])))

        failing = [
            j
            for j, e in enumerate(evals)
            if (
                not math.isfinite(e["cohen_d"])
                or abs(e["cohen_d"]) < float(min_cohen_d)
                or e["p_scan_holm"] > float(alpha)
                or e["p_surrogate_holm"] > float(alpha)
                or e["smooth_trend_artifact"]
            )
        ]
        if not failing:
            final_evals = evals
            break

        # Prune the single worst failing breakpoint and re-evaluate merged regimes
        worst_j = max(
            failing,
            key=lambda j: (
                1 if evals[j]["smooth_trend_artifact"] else 0,
                max(evals[j]["p_surrogate_holm"], evals[j]["p_scan_holm"]),
                -abs(evals[j]["cohen_d"]) if math.isfinite(evals[j]["cohen_d"]) else 0.0,
            ),
        )
        active_cuts.pop(worst_j)
        n_pruned += 1
        prune_round += 1

    # Summarize confirmed regimes
    confirmed_cuts = [e["idx"] for e in final_evals]
    reg_bounds = [0] + confirmed_cuts + [n]
    regimes: List[Dict[str, Any]] = []
    for r_idx in range(len(reg_bounds) - 1):
        r_lo, r_hi = reg_bounds[r_idx], reg_bounds[r_idx + 1]
        y_r = y[r_lo:r_hi]
        regimes.append(
            {
                "regime": r_idx + 1,
                "start_idx": int(r_lo),
                "end_idx": int(r_hi),
                "start_control": float(x[r_lo]),
                "end_control": float(x[r_hi - 1]),
                "n": int(r_hi - r_lo),
                "mean": float(np.mean(y_r)),
                "std": float(np.std(y_r, ddof=1)) if len(y_r) > 1 else 0.0,
            }
        )

    n_breaks = len(final_evals)
    if n_breaks >= 2:
        verdict = "multi_regime_confirmed"
    elif n_breaks == 1:
        verdict = "single_regime_confirmed"
    else:
        verdict = "no_multi_regime_evidence"

    return {
        "status": "ok",
        "verdict": verdict,
        "n_breaks": n_breaks,
        "n_regimes": len(regimes),
        "min_seg_len": seg_min,
        "alpha": float(alpha),
        "min_cohen_d": float(min_cohen_d),
        "n_candidates_proposed": int(n_proposed),
        "n_candidates_pruned": int(n_pruned),
        "breakpoints": final_evals,
        "regimes": regimes,
    }

