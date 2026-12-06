"""Main analysis pipeline: analyze(), auto-channel selection, and report generation."""

from __future__ import annotations

# --- internal package imports ---
from .config import MODE_PRESETS, UniversalConfig, VERSION, VERSION_MASTER, log_message
from .data import UniversalDataset, load_universal_dataset
from .stats import bootstrap_ci_cohen_d, cohen_d, permutation_p_value
from .agents import HolographicVector, MultiAgentOrchestrator
from .detection import _deseasonalize_fft_dominant, _local_linear_stats_vec, _scan_max_d, _volatility_deviation_series, cascade_5_thresholds, detect_control_folding_risk, detect_multiple_thresholds, scan_multivariate_channels, scan_structural_channels, scan_threshold, scan_vo2_tension_shift, within_regime_ar1
from .estimators import apply_estimators
from .diagnostics import _four_noise_tests, estimator_validation_suite
from .falsification import detect_multi_regime, falsification_suite, grade_evidence, walk_forward
from .levels import level_universal
from .report_html import render_html_report
# --- end internal package imports ---

import copy
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not-installed"


def _pandas_major_minor() -> Tuple[int, int]:
    """Return numeric (major, minor) of installed pandas for CSV parser compatibility."""
    parts = pd.__version__.split(".")
    nums: List[int] = []
    for p in parts[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 2:
        nums.append(0)
    return nums[0], nums[1]



DEFAULT_ROUTING_GATES: Dict[str, float] = {
    "slope_min_abs_rho": 0.85,
    "slope_max_phi_within": 0.45,
    "slope_min_abs_t": 4.0,
    "jump_min_phi_raw": 0.55,
    "jump_max_phi_dy": -0.15,
    "jump_min_abs_d": 2.0,
    "jump_min_t": 4.0,
    "vol_min_phi_raw": 0.70,
    "vol_max_abs_phi_dy": 0.25,
    "vol_min_abs_d": 0.50,
    "deseas_min_dom_frac": 0.50,
    "deseas_min_abs_d": 0.80,
    "deseas_min_ratio": 1.50,
}


def _auto_select_primary_scan(
    ds: UniversalDataset,
    level_scan: Dict[str, Any],
    structural: Dict[str, Any],
    cfg: UniversalConfig,
    gates: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Select the most structurally appropriate break detector without domain priors."""
    if cfg.detection_mode != "auto" or level_scan.get("status") != "ok":
        if level_scan.get("status") == "ok":
            out_m = dict(level_scan)
            out_m.setdefault("stat_kind", "mean")
            out_m.setdefault("pre_stat", level_scan.get("mean_pre"))
            out_m.setdefault("post_stat", level_scan.get("mean_post"))
            return out_m
        return level_scan

    g = dict(DEFAULT_ROUTING_GATES)
    if gates:
        g.update(gates)

    y = ds.target
    x = ds.control
    n = ds.n
    idx_raw = int(level_scan["idx"])
    phi_raw = within_regime_ar1(y, idx_raw, control=x)

    dy = np.diff(y)
    phi_dy = 0.0
    if len(dy) >= 10 and np.std(dy) > 0.0:
        phi_dy = float(np.corrcoef(dy[:-1], dy[1:])[0, 1])
        if not math.isfinite(phi_dy):
            phi_dy = 0.0

    try:
        rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    except Exception:
        rho = 0.0

    # 1. Monotonic piecewise slope break (e.g. slope change without level jump, on physical x)
    sb = structural.get("slope_break", {})
    if (
        math.isfinite(rho)
        and abs(rho) >= g["slope_min_abs_rho"]
        and sb.get("status") == "ok"
        and sb.get("phi_within", 1.0) < g["slope_max_phi_within"]
        and sb.get("p_channel_raw", sb.get("p_residual_block_perm_scan", 1.0)) <= 0.05
        and not sb.get("smooth_curvature_preferred", False)
        and abs(sb.get("t_stat", 0.0)) >= g["slope_min_abs_t"]
    ):
        idx_s = int(sb["idx"])
        w_s = int(sb["window_used"])
        xl = np.asarray(x[idx_s - w_s : idx_s], dtype=float)
        xr = np.asarray(x[idx_s : idx_s + w_s], dtype=float)
        pre_y = y[idx_s - w_s : idx_s]
        post_y = y[idx_s : idx_s + w_s]
        xl_m, xr_m = float(np.mean(xl)), float(np.mean(xr))
        dl_x = float(np.sum((xl - xl_m) ** 2))
        dr_x = float(np.sum((xr - xr_m) ** 2))
        if dl_x > 1e-18 and dr_x > 1e-18:
            pre_b = float(np.sum((xl - xl_m) * (pre_y - np.mean(pre_y))) / dl_x)
            post_b = float(np.sum((xr - xr_m) * (post_y - np.mean(post_y))) / dr_x)
            pre_a = float(np.mean(pre_y)) - pre_b * xl_m
            post_a = float(np.mean(post_y)) - post_b * xr_m
            res_l = pre_y - (pre_a + pre_b * xl)
            res_r = post_y - (post_a + post_b * xr)
            rng_sb = np.random.default_rng(cfg.seed)
            boot_vals = []
            xl_c, xr_c = xl - xl_m, xr - xr_m
            inv_x = math.sqrt((1.0 / dl_x) + (1.0 / dr_x))
            for _ in range(int(cfg.n_bootstrap)):
                yb_l = (pre_a + pre_b * xl) + rng_sb.choice(res_l, size=w_s, replace=True)
                yb_r = (post_a + post_b * xr) + rng_sb.choice(res_r, size=w_s, replace=True)
                bl_b = float(np.sum(xl_c * (yb_l - np.mean(yb_l))) / dl_x)
                br_b = float(np.sum(xr_c * (yb_r - np.mean(yb_r))) / dr_x)
                al_b = float(np.mean(yb_l)) - bl_b * xl_m
                ar_b = float(np.mean(yb_r)) - br_b * xr_m
                sse_b = float(
                    np.sum((yb_l - (al_b + bl_b * xl)) ** 2)
                    + np.sum((yb_r - (ar_b + br_b * xr)) ** 2)
                )
                sd_b = math.sqrt(max(sse_b / max(2 * w_s - 4, 1), 1e-18))
                t_b = (br_b - bl_b) / max(sd_b * inv_x, 1e-18)
                boot_vals.append(t_b / math.sqrt(w_s))
            pre_s, post_s = pre_b, post_b
        else:
            pre_s, post_s = float("nan"), float("nan")
            boot_vals = []
        d_eq = float(sb["cohen_d_equiv"])
        lo_d, hi_d = np.percentile(boot_vals, [2.5, 97.5]) if len(boot_vals) >= 10 else (d_eq, d_eq)
        p_sb = float(sb.get("p_channel_raw", sb["p_residual_block_perm_scan"]))
        return {
            "status": "ok",
            "detector": "slope_break",
            "stat_kind": "slope_per_control_unit",
            "slope_units": f"per_unit_{ds.control_name}",
            "pre_stat": pre_s,
            "post_stat": post_s,
            "slope_pre": pre_s,
            "slope_post": post_s,
            "delta_bic_hinge_vs_quad": sb.get("delta_bic_hinge_vs_quad"),
            "p_quadratic_null": sb.get("p_quadratic_null"),
            "idx": idx_s,
            "control_value": float(x[idx_s]),
            "cohen_d": d_eq,
            "t_stat": float(sb["t_stat"]),
            "n_pre": w_s,
            "n_post": w_s,
            "mean_pre": float(np.mean(pre_y)),
            "mean_post": float(np.mean(post_y)),
            "window_used": w_s,
            "window": w_s,
            "cohen_d_ci_low": float(lo_d) if math.isfinite(lo_d) else d_eq,
            "cohen_d_ci_high": float(hi_d) if math.isfinite(hi_d) else d_eq,
            "null_model": sb.get("null_model", "residual_block_permutation_scan_with_quadratic_guard"),
            "null_block_len": sb.get("null_block_len"),
            "p_residual_block_perm_scan": float(sb["p_residual_block_perm_scan"]),
            "p_screen": sb.get("p_screen"),
            "p_refined": sb.get("p_refined"),
            "n_scan_perm_used": sb.get("n_scan_perm_used"),
            "p_scan_null": p_sb,
            "p_channel_raw": p_sb,
            "p_permutation": p_sb,
            "p_permutation_local": p_sb,
            "p_permutation_global": p_sb,
            "p_permutation_scan_corrected": None,
            "cohen_d_global": d_eq,
            "selection_reason": "monotonic trend with piecewise-linear slope break on physical control axis (surpasses smooth quadratic curvature null)",
        }

    # 2. Abrupt discontinuity masked by smooth non-random-walk cycle/trend
    dj = structural.get("detrended_jump", {})
    w_sm = int(level_scan.get("window_used", max(6, n // 10)))
    if (
        phi_raw >= g["jump_min_phi_raw"]
        and phi_dy < g["jump_max_phi_dy"]
        and dj.get("status") == "ok"
        and abs(dj.get("effect_d", 0.0)) >= g["jump_min_abs_d"]
        and dj.get("t_stat", 0.0) >= g["jump_min_t"]
        and dj.get("p_residual_block_perm_scan", 1.0) <= 0.05
        and abs(int(dj["idx"]) - idx_raw) > max(4, w_sm // 2)
    ):
        idx_j = int(dj["idx"])
        w_j = int(dj["window_used"])
        t_arr = np.arange(w_j, dtype=float)
        tc_j = t_arr - float(np.mean(t_arr))
        denom_j = float(np.sum(tc_j * tc_j))
        yl = y[idx_j - w_j : idx_j]
        yr = y[idx_j : idx_j + w_j]
        bl, al = np.polyfit(t_arr, yl, 1)
        br, ar = np.polyfit(t_arr, yr, 1)
        rl = yl - (al + bl * t_arr)
        rr = yr - (ar + br * t_arr)
        # Bootstrap exact same OLS boundary-jump/sd estimator (no mixed ddof variance mismatch)
        rng_dj = np.random.default_rng(cfg.seed)
        boot_dj: List[float] = []
        for _ in range(int(cfg.n_bootstrap)):
            yl_b = (al + bl * t_arr) + rng_dj.choice(rl, size=w_j, replace=True)
            yr_b = (ar + br * t_arr) + rng_dj.choice(rr, size=w_j, replace=True)
            bl_b = float(np.sum(tc_j * (yl_b - np.mean(yl_b))) / denom_j)
            br_b = float(np.sum(tc_j * (yr_b - np.mean(yr_b))) / denom_j)
            al_b = float(np.mean(yl_b)) - bl_b * float(np.mean(t_arr))
            ar_b = float(np.mean(yr_b)) - br_b * float(np.mean(t_arr))
            sse_b = float(
                np.sum((yl_b - (al_b + bl_b * t_arr)) ** 2)
                + np.sum((yr_b - (ar_b + br_b * t_arr)) ** 2)
            )
            sd_b = math.sqrt(max(sse_b / max(2 * w_j - 4, 1), 1e-18))
            boot_dj.append(float((ar_b - (al_b + bl_b * w_j)) / sd_b))
        d_eff_j = float(dj["effect_d"])
        lo_j, hi_j = np.percentile(boot_dj, [2.5, 97.5]) if len(boot_dj) >= 10 else (d_eff_j, d_eff_j)
        p_j_loc = permutation_p_value(rl, rr + float(ar - (al + bl * w_j)), n_perm=cfg.n_permutations, seed=cfg.seed)
        p_dj = float(dj["p_residual_block_perm_scan"])
        pre_ext = float(al + bl * w_j)
        post_ext = float(ar)
        return {
            "status": "ok",
            "detector": "detrended_jump",
            "stat_kind": "extrapolated_boundary_level",
            "pre_stat": pre_ext,
            "post_stat": post_ext,
            "idx": idx_j,
            "control_value": float(x[idx_j]),
            "cohen_d": d_eff_j,
            "t_stat": float(dj["t_stat"]),
            "n_pre": w_j,
            "n_post": w_j,
            "mean_pre": float(np.mean(yl)),
            "mean_post": float(np.mean(yr)),
            "window_used": w_j,
            "window": w_j,
            "cohen_d_ci_low": float(lo_j) if math.isfinite(lo_j) else d_eff_j,
            "cohen_d_ci_high": float(hi_j) if math.isfinite(hi_j) else d_eff_j,
            "null_model": dj.get("null_model", "residual_block_permutation_scan"),
            "null_block_len": dj.get("null_block_len"),
            "p_residual_block_perm_scan": p_dj,
            "p_screen": dj.get("p_screen"),
            "p_refined": dj.get("p_refined"),
            "n_scan_perm_used": dj.get("n_scan_perm_used"),
            "p_scan_null": p_dj,
            "p_channel_raw": p_dj,
            "p_permutation": p_dj,
            "p_permutation_local": float(p_j_loc),
            "p_permutation_global": p_dj,
            "p_permutation_scan_corrected": None,
            "cohen_d_global": d_eff_j,
            "selection_reason": "level shift confounded by smooth background oscillation; abrupt detrended jump detected",
        }

    # 3. Volatility / dispersion regime change when level series is a non-stationary random walk
    vs = structural.get("volatility_shift", {})
    if (
        phi_raw >= g["vol_min_phi_raw"]
        and abs(phi_dy) < g["vol_max_abs_phi_dy"]
        and vs.get("status") == "ok"
        and abs(vs.get("cohen_d", 0.0)) >= g["vol_min_abs_d"]
        and vs.get("p_permutation_scan_corrected", 1.0) <= 0.05
    ):
        idx_v = int(vs["idx"])
        w_v = int(vs["window_used"])
        vy = _volatility_deviation_series(y)
        v_cut = int(vs.get("idx_vy", max(1, min(len(vy) - 1, idx_v - 1))))
        pre_v = vy[max(0, v_cut - w_v) : v_cut]
        post_v = vy[v_cut : min(len(vy), v_cut + w_v)]
        d_v, lo_v, hi_v = bootstrap_ci_cohen_d(pre_v, post_v, n_boot=cfg.n_bootstrap, seed=cfg.seed)
        p_v_loc = permutation_p_value(pre_v, post_v, n_perm=cfg.n_permutations, seed=cfg.seed)
        d_v_glob = cohen_d(vy[:v_cut], vy[v_cut:])
        d_v_win = float(vs["cohen_d"])
        mean_pre_v = float(np.mean(pre_v)) if len(pre_v) else float("nan")
        mean_post_v = float(np.mean(post_v)) if len(post_v) else float("nan")
        p_vol = float(vs["p_permutation_scan_corrected"])
        return {
            "status": "ok",
            "detector": "volatility_shift",
            "stat_kind": "volatility_deviation_mean",
            "pre_stat": mean_pre_v,
            "post_stat": mean_post_v,
            "idx": idx_v,
            "control_value": float(x[idx_v]),
            "cohen_d": d_v_win if not math.isfinite(d_v) else float(d_v),
            "n_pre": int(len(pre_v)),
            "n_post": int(len(post_v)),
            "mean_pre": mean_pre_v,
            "mean_post": mean_post_v,
            "window_used": w_v,
            "window": w_v,
            "cohen_d_ci_low": float(lo_v) if math.isfinite(lo_v) else d_v_win,
            "cohen_d_ci_high": float(hi_v) if math.isfinite(hi_v) else d_v_win,
            "null_model": vs.get("null_model", "target_permutation_scan"),
            "p_screen": vs.get("p_screen"),
            "p_refined": vs.get("p_refined"),
            "n_scan_perm_used": vs.get("n_scan_perm_used"),
            "p_scan_null": p_vol,
            "p_channel_raw": p_vol,
            "p_permutation": p_vol,
            "p_permutation_local": float(p_v_loc),
            "p_permutation_global": p_vol,
            "p_permutation_scan_corrected": p_vol,
            "cohen_d_global": float(d_v_glob) if math.isfinite(d_v_glob) else d_v_win,
            "selection_reason": "level series exhibits unit-root random walk; significant dispersion/volatility shift detected",
        }

    # 4. Dominant periodic/seasonal cycle masking an underlying shift
    ds_chan = structural.get("deseasonalized_shift", {})
    if (
        ds_chan.get("status") == "ok"
        and ds_chan.get("dominant_power_fraction", 0.0) >= g["deseas_min_dom_frac"]
        and ds_chan.get("p_permutation_scan_corrected", 1.0) <= 0.05
        and abs(ds_chan.get("cohen_d", 0.0)) >= max(g["deseas_min_abs_d"], g["deseas_min_ratio"] * abs(level_scan.get("cohen_d", 0.0)))
    ):
        des_out = _deseasonalize_fft_dominant(y)
        if des_out is not None:
            y_des = des_out[0]
            idx_d = int(ds_chan["idx"])
            w_d = int(ds_chan["window_used"])
            pre_d = y_des[max(0, idx_d - w_d) : idx_d]
            post_d = y_des[idx_d : min(n, idx_d + w_d)]
            d_val, lo_d, hi_d = bootstrap_ci_cohen_d(pre_d, post_d, n_boot=cfg.n_bootstrap, seed=cfg.seed)
            p_loc_d = permutation_p_value(pre_d, post_d, n_perm=cfg.n_permutations, seed=cfg.seed)
            d_glob = cohen_d(y_des[:idx_d], y_des[idx_d:])
            p_glob_d = permutation_p_value(y_des[:idx_d], y_des[idx_d:], n_perm=cfg.n_permutations, seed=cfg.seed + 7)
            mean_pre_d = float(np.mean(pre_d))
            mean_post_d = float(np.mean(post_d))
            p_des = float(ds_chan["p_permutation_scan_corrected"])
            return {
                "status": "ok",
                "detector": "deseasonalized_shift",
                "stat_kind": "deseasonalized_mean",
                "pre_stat": mean_pre_d,
                "post_stat": mean_post_d,
                "idx": idx_d,
                "control_value": float(x[idx_d]),
                "cohen_d": float(d_val) if math.isfinite(d_val) else float(ds_chan["cohen_d"]),
                "n_pre": int(len(pre_d)),
                "n_post": int(len(post_d)),
                "mean_pre": mean_pre_d,
                "mean_post": mean_post_d,
                "window_used": w_d,
                "window": w_d,
                "cohen_d_ci_low": float(lo_d) if math.isfinite(lo_d) else float(ds_chan["cohen_d"]),
                "cohen_d_ci_high": float(hi_d) if math.isfinite(hi_d) else float(ds_chan["cohen_d"]),
                "null_model": ds_chan.get("null_model", "target_permutation_scan"),
                "p_screen": ds_chan.get("p_screen"),
                "p_refined": ds_chan.get("p_refined"),
                "n_scan_perm_used": ds_chan.get("n_scan_perm_used"),
                "p_scan_null": p_des,
                "p_channel_raw": p_des,
                "p_permutation": p_des,
                "p_permutation_local": float(p_loc_d),
                "p_permutation_global": float(p_glob_d),
                "p_permutation_scan_corrected": p_des,
                "cohen_d_global": float(d_glob),
                "dominant_power_fraction": float(ds_chan["dominant_power_fraction"]),
                "removed_fft_bins": ds_chan.get("removed_fft_bins", []),
                "selection_reason": "strong periodic cycle masked underlying regime shift; FFT deseasonalization applied",
            }

    # 5. Pure geometric regime shift (Voie 2 tension_gap) when classical 1st/2nd order scans miss it
    vo2_chan = structural.get("vo2_tension_shift", {})
    if (
        vo2_chan.get("status") == "ok"
        and abs(float(vo2_chan.get("cohen_d", 0.0))) >= 1.5
        and float(vo2_chan.get("p_permutation_scan_corrected", 1.0)) <= 0.05
        and float(level_scan.get("p_scan_null", 1.0)) > 0.05
    ):
        idx_vo2 = int(vo2_chan["idx"])
        p_vo2 = float(vo2_chan["p_permutation_scan_corrected"])
        d_vo2 = float(vo2_chan["cohen_d"])
        _w_vo2 = int(vo2_chan.get("window_used", max(30, min(60, n // 5))))
        return {
            "status": "ok",
            "detector": "vo2_tension_shift",
            "stat_kind": "vo2_tension_gap",
            "pre_stat": vo2_chan.get("pre_stat"),
            "post_stat": vo2_chan.get("post_stat"),
            "idx": idx_vo2,
            "control_value": float(x[idx_vo2]),
            "cohen_d": d_vo2,
            "n_pre": idx_vo2,
            "n_post": int(n - idx_vo2),
            "mean_pre": vo2_chan.get("pre_stat"),
            "mean_post": vo2_chan.get("post_stat"),
            "window_used": _w_vo2,
            "window": _w_vo2,
            "cohen_d_ci_low": d_vo2,
            "cohen_d_ci_high": d_vo2,
            "null_model": "target_permutation_scan",
            "p_scan_null": p_vo2,
            "p_channel_raw": p_vo2,
            "p_permutation": p_vo2,
            "p_permutation_local": p_vo2,
            "p_permutation_global": p_vo2,
            "p_permutation_scan_corrected": p_vo2,
            "cohen_d_global": d_vo2,
            "selection_reason": "geometric Voie 2 tension_gap shift detected at near-constant mean/variance",
        }

    out_lvl = dict(level_scan)
    out_lvl["stat_kind"] = "mean"
    out_lvl["pre_stat"] = level_scan.get("mean_pre")
    out_lvl["post_stat"] = level_scan.get("mean_post")
    return out_lvl


def _apply_channel_multiplicity(
    best: Dict[str, Any],
    level_scan: Dict[str, Any],
    structural_scans: Dict[str, Any],
    detection_mode: str,
) -> None:
    """Apply Holm-Bonferroni correction across the family of finite evaluated channels."""
    candidates: List[Tuple[str, Dict[str, Any], float]] = []
    pool: List[Tuple[str, Dict[str, Any]]] = (
        [("level_shift", level_scan)]
        if detection_mode != "auto"
        else [
            ("level_shift", level_scan),
            ("detrended_jump", structural_scans.get("detrended_jump", {})),
            ("slope_break", structural_scans.get("slope_break", {})),
            ("volatility_shift", structural_scans.get("volatility_shift", {})),
            ("deseasonalized_shift", structural_scans.get("deseasonalized_shift", {})),
        ]
    )
    for cname, cdict in pool:
        if isinstance(cdict, dict) and cdict.get("status") == "ok":
            p_raw = cdict.get("p_channel_raw", cdict.get("p_scan_null"))
            if isinstance(p_raw, (int, float)) and math.isfinite(float(p_raw)):
                candidates.append((cname, cdict, float(p_raw)))

    m = len(candidates)
    if m == 0:
        return

    candidates.sort(key=lambda item: item[2])
    method = "single_channel" if m == 1 else "holm_bonferroni"
    running_max = 0.0
    adjusted_by_name: Dict[str, float] = {}
    for rank_idx, (cname, cdict, p_raw) in enumerate(candidates):
        adj = min(1.0, (m - rank_idx) * p_raw)
        running_max = max(running_max, adj)
        cdict["p_channel_raw"] = float(p_raw)
        cdict["p_channel_adjusted"] = float(running_max)
        cdict["n_channels_family"] = int(m)
        cdict["multiplicity_method"] = method
        adjusted_by_name[cname] = float(running_max)

    if best.get("status") == "ok":
        det = str(best.get("detector", "level_shift"))
        p_raw_best = best.get("p_channel_raw", best.get("p_scan_null"))
        best["n_channels_family"] = int(m)
        best["multiplicity_method"] = method
        if det in adjusted_by_name:
            best["p_channel_adjusted"] = adjusted_by_name[det]
        elif isinstance(p_raw_best, (int, float)) and math.isfinite(float(p_raw_best)):
            best["p_channel_adjusted"] = float(min(1.0, m * float(p_raw_best)))
        best["p_channel_raw"] = float(p_raw_best) if p_raw_best is not None else None


def _strict_json(obj: Any) -> Any:
    """Replace non-finite floats with None so results.json is strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _strict_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def analyze(
    df_or_path: Union[pd.DataFrame, str, Path],
    control: Optional[Any] = None,
    target: Optional[Any] = None,
    fluxes: Optional[Sequence[Any]] = None,
    config: Optional[UniversalConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run full domain-agnostic threshold detection, falsification, and L1..L7 diagnostics."""
    cfg = copy.deepcopy(config) if config is not None else UniversalConfig()
    defaults = UniversalConfig()
    if cfg.mode in MODE_PRESETS:
        for k, v in MODE_PRESETS[cfg.mode].items():
            if k == "window_sizes":
                continue
            if hasattr(cfg, k) and getattr(cfg, k) == getattr(defaults, k):
                setattr(cfg, k, v)
    cfg.output_dir = str(output_dir or cfg.output_dir)
    t_start = time.time()

    # Load input
    if isinstance(df_or_path, (str, Path)):
        path = Path(df_or_path)
        src_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""
        src_name = str(path)
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path)
        elif suffix == ".json":
            df = pd.read_json(path)
        else:
            if _pandas_major_minor() < (3, 1):
                df = pd.read_csv(path, float_precision="round_trip")
            else:
                df = pd.read_csv(path)
    else:
        df = df_or_path
        src_hash = hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).values.tobytes()
        ).hexdigest()
        src_name = "dataframe"

    ds = load_universal_dataset(
        df,
        control=control,
        target=target,
        fluxes=fluxes,
        source_name=src_name,
        source_hash=src_hash,
    )

    if cfg.use_relative_windows:
        ws = sorted(
            {
                max(cfg.min_group * 2, ds.n // 10),
                max(cfg.min_group * 2, ds.n // 5),
                max(cfg.min_group * 2, ds.n // 3),
            }
        )
        ws = [w for w in ws if w < ds.n // 2]
        if ws:
            cfg.window_sizes = ws

    log_message(
        cfg,
        f"[UNIVERSAL_LOG] n={ds.n} control={ds.control_name} target={ds.target_name} "
        f"fluxes={len(ds.flux_names)} windows={cfg.window_sizes} mode={cfg.mode}",
    )
    if ds.n < cfg.min_length:
        log_message(
            cfg,
            f"[WARNING] n={ds.n} < min_length={cfg.min_length}: exploratory results only.",
        )

    # Exploratory 29 complexity estimators (opt-in via run_complexity_diagnostics=True)
    if cfg.run_complexity_diagnostics:
        est_by_flux: Dict[str, Any] = {
            name: apply_estimators(ds.fluxes[name]) for name in ds.flux_names
        }
    else:
        est_by_flux = {
            "status": "disabled_by_default",
            "exploratory": True,
            "note": "enable with run_complexity_diagnostics=True or --complexity-diagnostics",
        }

    # Primary level-shift scan + multi-channel structural scans
    w_sm = cfg.window_sizes[0] if cfg.window_sizes else 80
    w_lg = cfg.window_sizes[-1] if cfg.window_sizes else max(w_sm, ds.n // 3)
    level_scan = scan_threshold(
        ds.control,
        ds.target,
        window=w_sm,
        min_group=cfg.min_group,
        seed=cfg.seed,
        n_boot=cfg.n_bootstrap,
        n_perm=cfg.n_permutations,
        n_scan_perm=cfg.n_scan_permutations,
        compute_scan_p=True,
        n_refined_perm=int(cfg.n_scan_refined_permutations),
    )
    structural_scans = scan_structural_channels(
        ds.control,
        ds.target,
        w_small=w_sm,
        w_large=w_lg,
        min_group=cfg.min_group,
        n_perm=int(cfg.n_scan_permutations),
        seed=cfg.seed,
        n_refined_perm=int(cfg.n_scan_refined_permutations),
    )
    structural_scans["vo2_tension_shift"] = (
        scan_vo2_tension_shift(ds.control, ds.target, window=max(30, min(60, ds.n // 5)), min_group=cfg.min_group, seed=cfg.seed)
        if (cfg.detection_mode == "auto" and ds.n >= 120)
        else {"status": "skipped", "detector": "vo2_tension_shift"}
    )
    best = _auto_select_primary_scan(
        ds,
        level_scan,
        structural_scans,
        cfg,
        gates=getattr(cfg, "routing_gates", None),
    )
    _apply_channel_multiplicity(best, level_scan, structural_scans, cfg.detection_mode)
    multivariate_scan = scan_multivariate_channels(
        ds.control,
        ds.fluxes,
        window=w_sm,
        min_group=cfg.min_group,
        n_perm=min(200, cfg.n_scan_permutations),
        seed=cfg.seed,
    )
    if best.get("detector") == "volatility_shift" and ds.n >= 4:
        mt_ctrl = ds.control[1:]
        mt_tgt = _volatility_deviation_series(ds.target)
    elif best.get("detector") == "deseasonalized_shift" and ds.n >= 24:
        des_mt = _deseasonalize_fft_dominant(ds.target)
        mt_ctrl = ds.control
        mt_tgt = des_mt[0] if des_mt is not None else ds.target
    else:
        mt_ctrl, mt_tgt = ds.control, ds.target
    multi_thresholds = detect_multiple_thresholds(
        mt_ctrl,
        mt_tgt,
        min_group=cfg.min_group,
        n_perm=min(150, cfg.n_scan_permutations),
        seed=cfg.seed,
    )
    if getattr(cfg, "run_multi_regime", True):
        multi_regime = detect_multi_regime(
            mt_ctrl,
            mt_tgt,
            min_group=cfg.min_group,
            max_breaks=int(getattr(cfg, "multi_regime_max_breaks", 4)),
            n_perm=max(200, min(250, cfg.n_scan_permutations)),
            n_surrogates=max(250, min(300, cfg.n_scan_permutations + 100)),
            seed=cfg.seed,
        )
    else:
        multi_regime = {"status": "disabled", "verdict": "disabled", "n_breaks": 0, "n_regimes": 1, "breakpoints": [], "regimes": []}

    cascade = (
        cascade_5_thresholds(ds.control, ds.target, best["idx"], seed=cfg.seed)
        if best.get("status") == "ok"
        else {"status": "no_threshold"}
    )

    # Optional segmented MC + trajectory validation suite
    if cfg.run_estimator_validation:
        cut_idx = best.get("idx") if best.get("status") == "ok" else None
        validation_by_flux = {
            name: estimator_validation_suite(
                ds.fluxes[name],
                seed=cfg.seed,
                n_mc_paths=cfg.n_mc_paths,
                control=ds.control,
                threshold_idx=cut_idx,
            )
            for name in ds.flux_names
        }
    else:
        validation_by_flux = {
            "status": "skipped_by_default",
            "note": "enable with run_estimator_validation=True or --full-validation",
        }

    # Falsification + walk-forward + L1..L7 + conservative grading
    falsif = falsification_suite(ds, best, cfg)
    wf = walk_forward(ds, best, cfg)
    levels = level_universal(ds, best, cascade, est_by_flux, cfg, falsif=falsif)
    grade = grade_evidence(best, falsif, wf, cfg)

    # Column-rename invariance check (P3)
    rename_ok: Optional[bool] = None
    try:
        df_ren = df.rename(columns={c: f"X{i}" for i, c in enumerate(df.columns)})
        cols_list = list(df.columns)
        ctrl_r = f"X{cols_list.index(ds.control_name)}" if ds.control_name in cols_list else None
        tgt_r = f"X{cols_list.index(ds.target_name)}" if ds.target_name in cols_list else None
        if ctrl_r and tgt_r:
            ds_r = load_universal_dataset(df_ren, control=ctrl_r, target=tgt_r)
            best_r = scan_threshold(
                ds_r.control,
                ds_r.target,
                window=w_sm,
                min_group=cfg.min_group,
                n_boot=20,
                n_perm=50,
                seed=cfg.seed,
                compute_scan_p=False,
            )
            rename_ok = bool(
                level_scan.get("status") == "ok"
                and best_r.get("status") == "ok"
                and abs(level_scan["cohen_d"] - best_r["cohen_d"]) < 1e-9
            )
            det_name = best.get("detector", "level_shift")
            if rename_ok and best.get("status") == "ok" and det_name != "level_shift":
                w_act = int(best.get("window_used", w_sm))
                if det_name == "slope_break":
                    _, _, ts_r = _local_linear_stats_vec(ds_r.target, w_act, control=ds_r.control)
                    val_r = float(ts_r[int(np.argmax(np.abs(ts_r)))] / math.sqrt(w_act)) if len(ts_r) else float("nan")
                    rename_ok = math.isfinite(val_r) and abs(float(best["cohen_d"]) - val_r) < 1e-9
                elif det_name == "detrended_jump":
                    _, dj_r, _ = _local_linear_stats_vec(ds_r.target, w_act, control=ds_r.control)
                    val_r = float(dj_r[int(np.argmax(np.abs(dj_r)))]) if len(dj_r) else float("nan")
                    rename_ok = math.isfinite(val_r) and abs(float(best["cohen_d"]) - val_r) < 1e-9
                elif det_name == "volatility_shift":
                    vy_r = _volatility_deviation_series(ds_r.target)
                    dv_r, iv_r = _scan_max_d(ds_r.control[1:], vy_r, window=w_act, min_group=cfg.min_group)
                    rename_ok = iv_r is not None and math.isfinite(dv_r) and abs(float(ds_r.control[min(ds_r.n - 1, iv_r + 1)]) - float(best["control_value"])) < 1e-9
                elif det_name == "deseasonalized_shift":
                    des_r = _deseasonalize_fft_dominant(ds_r.target)
                    if des_r is not None:
                        dd_r, id_r = _scan_max_d(ds_r.control, des_r[0], window=w_act, min_group=cfg.min_group)
                        rename_ok = id_r is not None and math.isfinite(dd_r) and abs(float(ds_r.control[id_r]) - float(best["control_value"])) < 1e-9
                    else:
                        rename_ok = False
    except Exception:
        rename_ok = False

    elapsed = float(time.time() - t_start)
    # v8.9.0: Triangulation Holographique Voie 2 (29 Agents) sur full / pre / post
    holographic_vo2: Dict[str, Any] = {"status": "skipped"}
    try:
        _orch_vo2 = MultiAgentOrchestrator(max_workers=2)
        _n_surr_vo2 = 99 if (cfg.mode == "full" and ds.n <= 1200) else 0
        def _vec_to_dict(hv: "HolographicVector") -> Dict[str, Any]:
            return {
                "n_points": hv.n_points,
                "n_input": hv.n_input,
                "n_dropped_nonfinite": hv.n_dropped_nonfinite,
                "nan_policy": hv.nan_policy,
                "tau_used": hv.tau_used,
                "tau_strategy": hv.tau_strategy,
                "d_sat": hv.d_sat,
                "d_crit": hv.d_crit,
                "d_div": hv.d_div,
                "d_null_score": hv.d_null_score,
                "tension_gap": hv.tension_gap,
                "tlog_sat": hv.tlog_sat,
                "tlog_crit": hv.tlog_crit,
                "tlog_div": hv.tlog_div,
                "regime_signature": hv.regime_signature,
                "p_maxT_global": hv.p_maxT_global,
                "p_maxT_by_agent": hv.p_maxT_by_agent,
                "M_maxT_obs": hv.M_maxT_obs,
                "M_maxT_null95": hv.M_maxT_null95,
                "maxT_driver_agent": hv.maxT_driver_agent,
                "ok_agents": sum(1 for r in hv.results.values() if r.status in ("ok", "out_of_expected_range")),
                "out_of_range_agents": [r.name for r in hv.results.values() if r.status == "out_of_expected_range"],
                "agents": {
                    nm: {
                        "class": r.tlog_class.value,
                        "value": r.value,
                        "status": r.status,
                        "z_vs_null": r.z_vs_null,
                        "p_vs_null": r.p_vs_null,
                        "p_vs_null_sym": r.p_vs_null_sym,
                        "null_mean": r.null_mean,
                        "null_std": r.null_std,
                        "n_surrogates_requested": r.n_surrogates_requested,
                        "n_surrogates_valid": r.n_surrogates_valid,
                        "n_surrogates_out_of_range": r.n_surrogates_out_of_range,
                        "n_surrogates_failed": r.n_surrogates_failed,
                        "p_min_effective": r.p_min_effective,
                    }
                    for nm, r in hv.results.items()
                },
            }
        _hv_full = _orch_vo2.analyze(ds.target, n_surrogates=_n_surr_vo2, surrogate_mode="iaaft", seed=cfg.seed, tau_strategy=cfg.tau_strategy)
        _vo2_full = _vec_to_dict(_hv_full)
        _split_idx = best.get("idx")
        _vo2_pre = None
        _vo2_post = None
        if isinstance(_split_idx, (int, np.integer)) and 30 <= int(_split_idx) <= ds.n - 30:
            _si = int(_split_idx)
            _vo2_pre = _vec_to_dict(_orch_vo2.analyze(ds.target[:_si], n_surrogates=0, tau_strategy=cfg.tau_strategy))
            _vo2_post = _vec_to_dict(_orch_vo2.analyze(ds.target[_si:], n_surrogates=0, tau_strategy=cfg.tau_strategy))
        holographic_vo2 = {
            "status": "ok",
            "n_surrogates": _n_surr_vo2,
            "four_noise_tests": _four_noise_tests(ds.target, seed=cfg.seed),
            "full": _vo2_full,
            "pre": _vo2_pre,
            "post": _vo2_post,
            "delta_tension_gap": (
                float(_vo2_post["tension_gap"] - _vo2_pre["tension_gap"])
                if (_vo2_pre and _vo2_post and math.isfinite(_vo2_pre["tension_gap"]) and math.isfinite(_vo2_post["tension_gap"]))
                else float("nan")
            ),
        }
    except Exception as _exc_vo2:
        holographic_vo2 = {"status": "error", "error": str(_exc_vo2)}

    p1_integration: Dict[str, Any] = {"status": "skipped"}
    if cfg.run_estimator_validation:
        try:
            if __package__:
                from .convergence import (
                    apply_four_noise_tests_per_estimator as _apply_four_noise,
                    calibrate_pre_post_iaaft as _cal_pre_post,
                    monte_carlo_29_agents_integral as _mc_29_int,
                )
            else:
                _apply_four_noise = apply_four_noise_tests_per_estimator  # noqa: F821
                _mc_29_int = monte_carlo_29_agents_integral  # noqa: F821
                _cal_pre_post = calibrate_pre_post_iaaft  # noqa: F821
            _p1b = _apply_four_noise(ds.target, window=max(40, min(128, ds.n // 5)), step=5, seed=cfg.seed)
            _n_exec_mc = min(int(cfg.n_mc_paths), int(cfg.mc_integral_max_paths))
            _p1c = _mc_29_int(ds.target, n_paths=_n_exec_mc, seed=cfg.seed, tau_strategy=cfg.tau_strategy)
            _p1c["n_paths_requested"] = int(cfg.n_mc_paths)
            _p1c["n_paths_executed"] = _n_exec_mc
            _p1c["cap_applied"] = int(cfg.n_mc_paths) > int(cfg.mc_integral_max_paths)
            _sp1 = best.get("idx") if best.get("status") == "ok" else None
            _det_p1 = str(best.get("detector", "level_shift"))
            _p1d = (
                _cal_pre_post(
                    ds.target,
                    int(_sp1),
                    n_surrogates=max(_n_surr_vo2, 39),
                    seed=cfg.seed,
                    tau_strategy=cfg.tau_strategy,
                    observed_detector=_det_p1,
                    window_used=best.get("window_used"),
                    min_group=cfg.min_group,
                )
                if (_sp1 is not None and 30 <= int(_sp1) <= ds.n - 30)
                else {"status": "no_valid_split"}
            )
            p1_integration = {"status": "ok", "four_noise_tests_per_estimator": _p1b, "monte_carlo_integral": _p1c, "pre_post_calibration": _p1d}
        except Exception as _exc_p1:
            p1_integration = {"status": "error", "error": str(_exc_p1)}

    if __package__:
        from .roles import build_user_guidance as _build_guidance
    else:
        _build_guidance = build_user_guidance  # noqa: F821
    user_guidance = _build_guidance(ds, best, grade, falsif, wf, holographic_vo2)
    l5_info = levels.get("L5_complexity", {})
    t_log_target = l5_info.get(
        "t_log",
        {"status": "not_computed", "calibrated": False, "t_log": float("nan")},
    )

    # v8.12.0 diagnostics: Theorem 2 Branch-Folding risk & quantized tie-order risk
    if ds.control_name in df.columns:
        c_raw_diag = pd.to_numeric(df[ds.control_name], errors="coerce").to_numpy(dtype=float)
        if ds.row_ids_sorted is not None and len(ds.row_ids_sorted) == ds.n:
            retained_raw = c_raw_diag[np.sort(ds.row_ids_sorted)]
        else:
            retained_raw = c_raw_diag[np.isfinite(c_raw_diag)]
    else:
        retained_raw = ds.control
    control_folding_diag = detect_control_folding_risk(
        retained_raw,
        row_ids_sorted=ds.row_ids_sorted,
        detected_t0=best.get("control_value") if best.get("status") == "ok" else None,
    )
    ctrl_unique_ratio = float(len(np.unique(ds.control))) / float(max(ds.n, 1))
    tie_order_diag = {
        "control_unique_ratio": ctrl_unique_ratio,
        "tie_order_risk": bool(ctrl_unique_ratio < 0.60),
        "threshold": 0.60,
        "warning": (
            f"Quantized control axis (unique_ratio={ctrl_unique_ratio:.3f} < 0.60): "
            "within-tie ordering depends on raw table order; verify with tie-block consensus."
            if ctrl_unique_ratio < 0.60
            else None
        ),
    }

    result: Dict[str, Any] = {
        "version": VERSION,
        "version_master": VERSION_MASTER,
        "universal_contract": {
            "control": ds.control_name,
            "target": ds.target_name,
            "fluxes": ds.flux_names,
            "n": ds.n,
            "dropped_rows": ds.dropped_rows,
            "control_monotone": ds.control_monotone,
            "control_source": ds.metadata.get("control_source", "explicit"),
            "axis_regularity": ds.metadata.get("axis_regularity", "unknown"),
            "dt_median": ds.metadata.get("dt_median"),
            "dt_cv": ds.metadata.get("dt_cv"),
            "dt_max_min_ratio": ds.metadata.get("dt_max_min_ratio"),
            "slope_units": ds.metadata.get("slope_units", f"per_unit_{ds.control_name}"),
            "length_policy": {
                "n": ds.n,
                "min_length": int(cfg.min_length),
                "below_min_length": bool(ds.n < cfg.min_length),
                "policy": "exploratory_warning_propagated",
            },
            "note": "No domain lexicon, no hand weights. Output is invariant to column naming (P3).",
        },
        "config": cfg.to_dict(),
        "scan": best,
        "level_shift_scan": level_scan,
        "structural_scans": structural_scans,
        "multivariate_scan": multivariate_scan,
        "multi_thresholds": multi_thresholds,
        "multi_regime": multi_regime,
        "cascade": cascade,
        "levels": levels,
        "falsification": falsif,
        "walk_forward": wf,
        "grade": grade,
        "estimators_by_flux": est_by_flux,
        "estimator_validation_by_flux": validation_by_flux,
        "prediction_metadata": {
            "question_id": None,
            "protocol_id": None,
            "note": "Populate explicitly before cross-study predict_universal() aggregation.",
        },
        "t_log_target": t_log_target,
        "holographic_vo2": holographic_vo2,
        "control_folding_diagnostic": control_folding_diag,
        "tie_order_diagnostic": tie_order_diag,
        "user_guidance": user_guidance,
        "p1_integration": p1_integration,
        "invariance_rename_test": {
            "passed": rename_ok,
            "definition": "renaming columns must leave numerical outputs invariant (P3)",
        },
        "manifest": {
            "data_hash_sha256": src_hash,
            "values_hash_sha256": ds.values_hash,
            "data_source": src_name,
            "code_version": VERSION,
            "seed": cfg.seed,
            "mode": cfg.mode,
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": _pkg_version("scipy"),
            "elapsed_seconds": elapsed,
            "reproducibility": "identical numeric values + identical seed + identical version = identical grade and statistics",
        },
    }

    # Write outputs. NaN/Inf become null so the file is strict JSON (parseable by json.loads).
    outdir = Path(cfg.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "results.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(result), f, indent=2, ensure_ascii=False, allow_nan=False)

    rows: List[Dict[str, Any]] = []
    if best.get("status") == "ok":
        rows.append(
            {
                "threshold": "T0_central",
                "detector": best.get("detector", "level_shift"),
                "stat_kind": best.get("stat_kind", "mean"),
                "pre_stat": best.get("pre_stat"),
                "post_stat": best.get("post_stat"),
                "control_value": best["control_value"],
                "cohen_d": best["cohen_d"],
                "ci_low": best.get("cohen_d_ci_low"),
                "ci_high": best.get("cohen_d_ci_high"),
                "null_model": best.get("null_model"),
                "p_screen": best.get("p_screen"),
                "p_refined": best.get("p_refined"),
                "n_scan_perm_used": best.get("n_scan_perm_used"),
                "p_channel_raw": best.get("p_channel_raw", best.get("p_scan_null")),
                "p_channel_adjusted": best.get("p_channel_adjusted"),
                "n_channels_family": best.get("n_channels_family"),
                "p_permutation": best.get("p_permutation"),
                "axis_regularity": ds.metadata.get("axis_regularity", "unknown"),
                "below_min_length": bool(ds.n < cfg.min_length),
            }
        )
    if isinstance(cascade, dict):
        for k in ["T_minus2", "T_minus1", "T_plus1", "T_plus2"]:
            v = cascade.get(k, {})
            rows.append(
                {
                    "threshold": k,
                    "detector": best.get("detector", "level_shift"),
                    "stat_kind": None,
                    "pre_stat": None,
                    "post_stat": None,
                    "control_value": v.get("control_value"),
                    "cohen_d": None,
                    "ci_low": None,
                    "ci_high": None,
                    "null_model": None,
                    "p_screen": None,
                    "p_refined": None,
                    "n_scan_perm_used": None,
                    "p_channel_raw": None,
                    "p_channel_adjusted": None,
                    "n_channels_family": None,
                    "p_permutation": None,
                }
            )
    pd.DataFrame(rows).to_csv(outdir / "thresholds.csv", index=False)

    lines: List[str] = [
        f"UNIVERSAL_LOG {VERSION} — Universal Threshold & Falsification Report",
        f"Control: {ds.control_name} | Target: {ds.target_name} | n = {ds.n} | Fluxes: {len(ds.flux_names)}",
        f"Grade: {grade['grade']} — {grade['verdict']}",
    ]
    if grade.get("reasons"):
        lines.append("Reasons: " + "; ".join(grade["reasons"]))
    if best.get("status") == "ok":
        p_raw_val = best.get("p_channel_raw", best.get("p_scan_null"))
        p_adj_val = best.get("p_channel_adjusted", p_raw_val)
        n_fam_val = best.get("n_channels_family", 1)
        null_name = best.get("null_model", "target_permutation_scan")
        p_scr_val = best.get("p_screen")
        p_ref_val = best.get("p_refined")
        p_scr_str = f"{p_scr_val:.4f}" if isinstance(p_scr_val, (int, float)) and math.isfinite(p_scr_val) else "N/A"
        p_ref_str = f"{p_ref_val:.4f}" if isinstance(p_ref_val, (int, float)) and math.isfinite(p_ref_val) else "N/A"
        stat_kind = best.get("stat_kind", "mean")
        if stat_kind == "slope_per_control_unit":
            stat_label = f"slope ({best.get('slope_units', ds.metadata.get('slope_units', 'per_control_unit'))})"
        elif stat_kind == "slope_per_step":
            stat_label = "slope per step"
        else:
            stat_label = stat_kind
        pre_s_val = best.get("pre_stat")
        post_s_val = best.get("post_stat")
        lines.append(
            f"Threshold T0 ({best.get('detector', 'level_shift')}): {ds.control_name} = {best['control_value']:.4g} | "
            f"effect_d = {best['cohen_d']:.3f} CI95% [{best.get('cohen_d_ci_low'):.3f}, {best.get('cohen_d_ci_high'):.3f}] | "
            f"p_screen = {p_scr_str} | p_refined = {p_ref_str} | p_raw[{null_name}] = {p_raw_val:.4f} | p_holm(m={n_fam_val}) = {p_adj_val:.4f}"
        )
        lines.append(
            f"Pre/Post ({stat_label}): pre_stat = {pre_s_val:.4g} | post_stat = {post_s_val:.4g}"
            if (pre_s_val is not None and post_s_val is not None and math.isfinite(float(pre_s_val)) and math.isfinite(float(post_s_val)))
            else f"Pre/Post ({stat_label}): N/A"
        )
        lines.append(
            f"Direction L1: {levels['L1_direction'].get('direction')} | "
            f"Regime L3: {levels['L3_regime'].get('state')} | "
            f"Signal L4: {levels['L4_signal'].get('level')} | "
            f"p_channel_adjusted = {p_adj_val}"
        )
        if l5_info.get("status") == "ok":
            contrast = l5_info.get("contrast", {})
            dim_items = [(k, v) for k, v in contrast.items() if v.get("is_dimension_estimator") and math.isfinite(v.get("delta", float("nan")))]
            if dim_items:
                lines.append(f"L5 roughness contrast around T0 ({l5_info.get('n_left')}/{l5_info.get('n_right')} pts, {len(dim_items)} dimension estimators):")
                for name, v in sorted(dim_items, key=lambda x: abs(x[1]["delta"]), reverse=True)[:8]:
                    lines.append(f"  {name:24s}: left={v['value_left']:.4f}  right={v['value_right']:.4f}  delta={v['delta']:+.4f}")
            # Also show T_log if full exploratory diagnostics were run
            if l5_info.get("t_log") and l5_info["t_log"].get("calibrated"):
                lines.append(
                    f"T_log (exploratory diagnostic only): t={t_log_target.get('t_log')} | "
                    f"d_median={t_log_target.get('d_median')} | "
                    f"d_null={t_log_target.get('d_null_median')} | p={t_log_target.get('p_permutation')}"
                )
            inter = levels.get("L7_interactions", {})
            if isinstance(inter, dict) and inter.get("status") == "ok":
                summ = inter.get("summary", {})
                lines.append(
                    f"L7 interactions (exploratory): {summ.get('total_complementary_pairs')} complementary pairs, "
                    f"{summ.get('n_segments')} segments"
                )
        elif l5_info.get("status") == "insufficient_data":
            lines.append("L5 roughness contrast: insufficient data (segments too short)")
    else:
        lines.append("No finite threshold found — do not announce a threshold.")

    # Structural scans summary (all channels explicitly shown with null model & raw/Holm p)
    sb = structural_scans.get("slope_break", {})
    dj = structural_scans.get("detrended_jump", {})
    vs = structural_scans.get("volatility_shift", {})
    ds_s = structural_scans.get("deseasonalized_shift", {})
    lines.append(
        "Evaluated channels (m="
        f"{best.get('n_channels_family', '?')}): "
        f"level={level_scan.get('control_value', 'N/A')} (d={level_scan.get('cohen_d', float('nan')):.2f}, p_adj={level_scan.get('p_channel_adjusted', float('nan')):.4f}) | "
        f"jump={dj.get('control_value', 'N/A')} (d={dj.get('effect_d', float('nan')):.2f}, p_adj={dj.get('p_channel_adjusted', float('nan')):.4f}) | "
        f"slope={sb.get('control_value', 'N/A')} (t={sb.get('t_stat', float('nan')):.2f}, p_adj={sb.get('p_channel_adjusted', float('nan')):.4f}) | "
        f"vol={vs.get('control_value', 'N/A')} (d={vs.get('cohen_d', float('nan')):.2f}, p_adj={vs.get('p_channel_adjusted', float('nan')):.4f}) | "
        f"deseas={ds_s.get('control_value', 'N/A')} (d={ds_s.get('cohen_d', float('nan')):.2f}, p_adj={ds_s.get('p_channel_adjusted', float('nan')):.4f})"
    )
    if multivariate_scan.get("status") == "ok":
        lines.append(
            f"Multivariate composite: {ds.control_name} = {multivariate_scan['control_value']:.4g} | "
            f"composite_d = {multivariate_scan['composite_effect']:.3f} | "
            f"p_perm = {multivariate_scan['p_permutation_scan_corrected']:.4f} | "
            f"p_surr = {multivariate_scan.get('p_multivariate_surrogate', float('nan')):.4f} | "
            f"verdict = {multivariate_scan.get('verdict', 'N/A')}"
        )
    if multi_regime.get("status") == "ok":
        mr_bps = multi_regime.get("breakpoints", [])
        mr_vals = ", ".join(f"{b['control_value']:.4g} (d={b['cohen_d']:+.2f}, p_surr={b['p_surrogate_holm']:.4f})" for b in mr_bps)
        lines.append(
            f"Multi-regime (v7.7.0+): {multi_regime.get('verdict')} ({multi_regime.get('n_breaks', 0)} breaks, "
            f"{multi_regime.get('n_regimes', 1)} regimes): [{mr_vals}]"
        )
    if multi_thresholds.get("n_thresholds", 0) > 1:
        mt_vals = ", ".join(f"{t['control_value']:.4g}" for t in multi_thresholds["thresholds"])
        lines.append(f"Multi-threshold segmentation ({multi_thresholds['n_thresholds']} breaks): [{mt_vals}]")
    lines.append(
        f"Walk-forward persistence (strictly causal, past-only detector/window/refit): {wf.get('persistence_rate', wf.get('mean_f1'))} "
        f"(voted={wf.get('n_voted', wf.get('n_splits_used', 0))}, abstained={wf.get('n_abstained', wf.get('n_abstentions', 0))}, "
        f"conservative={wf.get('persistence_rate_conservative', wf.get('mean_f1_conservative'))}) | "
        f"Multi-window stability: {falsif.get('multi_window', {}).get('stability')}"
    )
    lines.append(f"Rename invariance: {rename_ok} (P3)")
    lines.append(
        f"Axis regularity: {ds.metadata.get('axis_regularity', 'unknown')} "
        f"(dt_cv={ds.metadata.get('dt_cv', float('nan')):.3f}, "
        f"dt_ratio={ds.metadata.get('dt_max_min_ratio', float('nan')):.2f}, "
        f"slope_units={ds.metadata.get('slope_units')})"
    )
    if ds.n < cfg.min_length:
        lines.append(
            f"Length warning: n={ds.n} < min_length={cfg.min_length} (exploratory sample size)"
        )
    lines.append(
        f"Manifest: sha256={src_hash[:16]}... values_sha256={ds.values_hash[:16]}... seed={cfg.seed} mode={cfg.mode} elapsed={elapsed:.2f}s"
    )
    lines.append("Limits: detection + falsification only. Independent replication required before action.")

    report_text = "\n".join(lines)
    (outdir / "report.txt").write_text(report_text, encoding="utf-8")
    is_transformed = best.get("detector") in ("volatility_shift", "deseasonalized_shift")
    html_report = render_html_report(
        result,
        ds.control,
        ds.target,
        active_control=mt_ctrl if is_transformed else None,
        active_target=mt_tgt if is_transformed else None,
    )
    (outdir / "report.html").write_text(html_report, encoding="utf-8")
    log_message(cfg, report_text)
    return result

