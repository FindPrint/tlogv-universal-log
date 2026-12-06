"""Universal Levels L1..L7 and segmented estimator interaction maps."""

from __future__ import annotations

# --- internal package imports ---
from .config import UniversalConfig
from .data import UniversalDataset
from .stats import bootstrap_ci_cohen_d, cohen_d, stability_weight
from .detection import _scan_max_d
from .estimators import ESTIMATORS, UNIQUE_ESTIMATORS, apply_dimension_estimators, apply_estimators, compute_tlog
# --- end internal package imports ---

import math
from typing import Any, Dict, List, Optional

import numpy as np



def _plan_pre_holdout_segments(
    ds: UniversalDataset,
    cfg: UniversalConfig,
    win_len: int,
) -> tuple[int, Optional[int], List[Dict[str, Any]]]:
    """Freeze L7 segment boundaries strictly BEFORE inspecting the held-out last segment (v7.9.1).

    1. Reserves ``[holdout_start, n)`` deterministically from ``n`` and ``win_len`` alone.
    2. Scans ``train_t0_idx`` strictly inside ``[0, holdout_start)``.
    3. Partitions ``[0, holdout_start)`` into >= 2 training segments anchored on ``train_t0_idx``
       whenever feasible, then appends the single held-out segment ``[holdout_start, n)``.
    """
    n = ds.n
    min_seg = win_len + 10  # >= 3 sliding windows at step=5
    if n < 3 * min_seg:
        min_seg = max(max(10, cfg.min_group), n // 3)
    holdout_len = max(min_seg, n // 5)
    holdout_start = n - holdout_len
    if holdout_start < max(2 * min_seg, 2 * int(cfg.min_group) + 4):
        holdout_start = max(2 * int(cfg.min_group) + 4, int(round(0.75 * n)))
    if holdout_start >= n - max(10, cfg.min_group):
        return 0, None, []

    # Scan training threshold STRICTLY on [0, holdout_start) — zero peek into [holdout_start, n)
    w_scan = max(int(cfg.min_group), min(80, holdout_start // 5))
    _, idx_tr = _scan_max_d(
        ds.control[:holdout_start],
        ds.target[:holdout_start],
        window=w_scan,
        min_group=cfg.min_group,
    )
    train_t0_idx: Optional[int] = int(idx_tr) if idx_tr is not None else None

    eff_min_tr = min(min_seg, holdout_start // 2)
    train_cuts: List[int] = []
    if (
        train_t0_idx is not None
        and eff_min_tr <= train_t0_idx <= holdout_start - eff_min_tr
    ):
        left_len = train_t0_idx
        right_len = holdout_start - train_t0_idx
        if left_len >= 2 * eff_min_tr:
            k_l = min(2, left_len // eff_min_tr)
            for j in range(1, k_l):
                train_cuts.append(int(round(j * left_len / k_l)))
        train_cuts.append(train_t0_idx)
        if right_len >= 2 * eff_min_tr:
            k_r = min(2, right_len // eff_min_tr)
            for j in range(1, k_r):
                train_cuts.append(train_t0_idx + int(round(j * right_len / k_r)))
    else:
        k_tr = max(2, min(4, holdout_start // max(1, eff_min_tr)))
        for j in range(1, k_tr):
            train_cuts.append(int(round(j * holdout_start / k_tr)))

    bounds = [0] + sorted(set(c for c in train_cuts if 0 < c < holdout_start)) + [holdout_start, n]
    last_s = len(bounds) - 2
    segments: List[Dict[str, Any]] = []
    for s in range(len(bounds) - 1):
        a, b = int(bounds[s]), int(bounds[s + 1])
        if b <= a:
            continue
        if train_t0_idx is None:
            pos = "post_T0" if s == last_s else "pre_T0"
        elif b <= train_t0_idx:
            pos = "pre_T0"
        elif a >= train_t0_idx:
            pos = "post_T0"
        else:
            pos = "at_T0"
        segments.append(
            {
                "segment": s,
                "start_idx": a,
                "end_idx": b,
                "length": b - a,
                "control_start": float(ds.control[a]),
                "control_end": float(ds.control[b - 1]),
                "position": pos,
                "is_heldout": bool(s == last_s),
            }
        )
    return int(holdout_start), train_t0_idx, segments


def compute_interactions(
    ds: UniversalDataset,
    cascade: Dict[str, Any],
    cfg: UniversalConfig,
) -> Dict[str, Any]:
    """Compute L7 convergence and divergence with strictly pre-holdout boundaries and motif selection (v7.9.1)."""
    n = ds.n
    if n < 3 * max(10, int(cfg.min_group)):
        return {
            "status": "insufficient_data",
            "segments": [],
            "per_flux": {},
            "segment_boundary_scope": "pre_holdout_prefix_only",
            "motif_selection_scope": "pre_holdout_segments_only",
            "summary": {
                "n_segments": 0,
                "n_fluxes": 0,
                "total_complementary_pairs": 0,
                "definition": "series too short for pre-holdout L7 segmentation",
            },
        }

    win_len = min(128, max(40, n // 12))
    holdout_start, train_t0_idx, segments = _plan_pre_holdout_segments(ds, cfg, win_len=win_len)
    if len(segments) < 3:
        return {
            "status": "insufficient_data",
            "segments": [],
            "per_flux": {},
            "segment_boundary_scope": "pre_holdout_prefix_only",
            "motif_selection_scope": "pre_holdout_segments_only",
            "summary": {
                "n_segments": len(segments),
                "n_fluxes": 0,
                "total_complementary_pairs": 0,
                "definition": "insufficient segments for pre-holdout L7 grid",
            },
        }

    n_segs = len(segments)
    last_idx = n_segs - 1
    per_flux: Dict[str, Any] = {}
    total_pairs = 0

    for fname in ds.flux_names:
        series = ds.fluxes[fname]
        # Phase 1: Compute estimator windows strictly on TRAINING segments [0 .. last_idx - 1]
        #          WITHOUT touching series[holdout_start:]!
        train_est_per_seg: List[Dict[str, float]] = []
        train_win_vals: List[List[Dict[str, float]]] = []
        for s_idx in range(last_idx):
            seg = segments[s_idx]
            seg_series = series[seg["start_idx"] : seg["end_idx"]]
            if len(seg_series) < win_len:
                train_est_per_seg.append({name: float("nan") for name, _, _ in UNIQUE_ESTIMATORS})
                train_win_vals.append([])
                continue
            windows = [seg_series[i : i + win_len] for i in range(0, len(seg_series) - win_len + 1, 5)]
            per_win = [apply_estimators(win) for win in windows]
            med: Dict[str, float] = {}
            for name, _, _ in UNIQUE_ESTIMATORS:
                vals = [d.get(name, float("nan")) for d in per_win]
                vals = [v for v in vals if math.isfinite(v)]
                med[name] = float(np.median(vals)) if vals else float("nan")
            train_est_per_seg.append(med)
            train_win_vals.append(per_win)

        # Phase 2: Compute training-only informativeness, training peaks, and candidate pairs
        #          strictly from segments[0 .. last_idx - 1] BEFORE opening the last segment!
        train_profiles: Dict[str, Dict[str, Any]] = {}
        for name, _, _ in UNIQUE_ESTIMATORS:
            tr_vals = [train_est_per_seg[s].get(name, float("nan")) for s in range(last_idx)]
            tr_finite = [v for v in tr_vals if math.isfinite(v)]
            train_only_infos: List[float] = []
            for s_idx in range(last_idx):
                seg_win = [d.get(name, float("nan")) for d in train_win_vals[s_idx]]
                seg_win = [v for v in seg_win if math.isfinite(v)]
                oth_tr: List[float] = []
                for o_idx in range(last_idx):
                    if o_idx == s_idx:
                        continue
                    oth_tr.extend(d.get(name, float("nan")) for d in train_win_vals[o_idx])
                oth_tr = [v for v in oth_tr if math.isfinite(v)]
                if len(seg_win) >= 3 and len(oth_tr) >= 5:
                    d_tr, lo_tr, hi_tr = bootstrap_ci_cohen_d(
                        np.asarray(oth_tr), np.asarray(seg_win), n_boot=100, seed=cfg.seed
                    )
                    if (
                        math.isfinite(d_tr)
                        and math.isfinite(lo_tr)
                        and math.isfinite(hi_tr)
                        and (lo_tr > 0.0 or hi_tr < 0.0)
                    ):
                        train_only_infos.append(abs(d_tr))
                    else:
                        train_only_infos.append(0.0)
                else:
                    train_only_infos.append(float("nan"))

            fin_tr_infos = [x for x in train_only_infos if math.isfinite(x)]
            tr_peak = (
                int(np.nanargmax(np.asarray([x if math.isfinite(x) else -1.0 for x in train_only_infos])))
                if fin_tr_infos
                else None
            )
            tr_peak_val = float(max(fin_tr_infos)) if fin_tr_infos else float("nan")
            pre_vals = [
                tr_vals[s]
                for s in range(last_idx)
                if segments[s]["position"] == "pre_T0" and math.isfinite(tr_vals[s])
            ]
            post_vals = [
                tr_vals[s]
                for s in range(last_idx)
                if segments[s]["position"] == "post_T0" and math.isfinite(tr_vals[s])
            ]
            delta = float(np.mean(post_vals) - np.mean(pre_vals)) if pre_vals and post_vals else float("nan")
            sign = (
                ("up" if delta > 0.0 else ("down" if delta < 0.0 else "flat"))
                if math.isfinite(delta)
                else "unknown"
            )
            train_profiles[name] = {
                "tr_vals": tr_vals,
                "tr_med": float(np.median(tr_finite)) if tr_finite else float("nan"),
                "train_only_informativeness": train_only_infos,
                "peak_segment": tr_peak,
                "peak_informativeness": tr_peak_val,
                "delta_post_minus_pre": delta,
                "sign_post_minus_pre": sign,
            }

        # Freeze candidate complementary pairs strictly on training segments [0 .. last_idx - 1]
        pos_map = {s: seg["position"] for s, seg in enumerate(segments)}
        pairs: List[Dict[str, Any]] = []
        for a_name, a_pr in train_profiles.items():
            if a_pr["peak_segment"] is None:
                continue
            if not math.isfinite(a_pr["peak_informativeness"]) or a_pr["peak_informativeness"] < 0.8:
                continue
            for b_name, b_pr in train_profiles.items():
                if b_name == a_name or b_pr["peak_segment"] is None:
                    continue
                if b_pr["peak_segment"] <= a_pr["peak_segment"]:
                    continue
                if b_pr["peak_segment"] >= last_idx:
                    continue
                if not math.isfinite(b_pr["peak_informativeness"]) or b_pr["peak_informativeness"] < 0.8:
                    continue
                is_pre_post = (
                    pos_map.get(a_pr["peak_segment"]) == "pre_T0"
                    and pos_map.get(b_pr["peak_segment"]) == "post_T0"
                )
                pairs.append(
                    {
                        "estimator_a": a_name,
                        "estimator_b": b_name,
                        "peak_segment_a": int(a_pr["peak_segment"]),
                        "peak_segment_b": int(b_pr["peak_segment"]),
                        "position_a": pos_map.get(a_pr["peak_segment"]),
                        "position_b": pos_map.get(b_pr["peak_segment"]),
                        "informativeness_a": float(a_pr["peak_informativeness"]),
                        "informativeness_b": float(b_pr["peak_informativeness"]),
                        "min_informativeness": float(
                            min(a_pr["peak_informativeness"], b_pr["peak_informativeness"])
                        ),
                        "estimator_pre": a_name if is_pre_post else None,
                        "estimator_post": b_name if is_pre_post else None,
                    }
                )
        pairs = sorted(pairs, key=lambda x: x["min_informativeness"], reverse=True)[:10]
        total_pairs += len(pairs)

        # Phase 3: Open the held-out last segment ONCE to evaluate out-of-sample informativeness
        ho_seg = segments[last_idx]
        ho_series = series[ho_seg["start_idx"] : ho_seg["end_idx"]]
        if len(ho_series) >= win_len:
            ho_windows = [ho_series[i : i + win_len] for i in range(0, len(ho_series) - win_len + 1, 5)]
            ho_per_win = [apply_estimators(win) for win in ho_windows]
            ho_med: Dict[str, float] = {}
            for name, _, _ in UNIQUE_ESTIMATORS:
                h_vals = [d.get(name, float("nan")) for d in ho_per_win]
                h_vals = [v for v in h_vals if math.isfinite(v)]
                ho_med[name] = float(np.median(h_vals)) if h_vals else float("nan")
        else:
            ho_per_win = []
            ho_med = {name: float("nan") for name, _, _ in UNIQUE_ESTIMATORS}

        profiles: Dict[str, Any] = {}
        for name, _, _ in UNIQUE_ESTIMATORS:
            tp = train_profiles[name]
            last_win = [d.get(name, float("nan")) for d in ho_per_win]
            last_win = [v for v in last_win if math.isfinite(v)]
            all_tr_win: List[float] = []
            for o_idx in range(last_idx):
                all_tr_win.extend(d.get(name, float("nan")) for d in train_win_vals[o_idx])
            all_tr_win = [v for v in all_tr_win if math.isfinite(v)]

            heldout_info = float("nan")
            if len(last_win) >= 3 and len(all_tr_win) >= 5:
                d_ho, lo_ho, hi_ho = bootstrap_ci_cohen_d(
                    np.asarray(all_tr_win), np.asarray(last_win), n_boot=100, seed=cfg.seed
                )
                if (
                    math.isfinite(d_ho)
                    and math.isfinite(lo_ho)
                    and math.isfinite(hi_ho)
                    and (lo_ho > 0.0 or hi_ho < 0.0)
                ):
                    heldout_info = abs(d_ho)
                else:
                    heldout_info = 0.0

            vals_all = list(tp["tr_vals"]) + [ho_med.get(name, float("nan"))]
            infos_all = list(tp["train_only_informativeness"]) + [heldout_info]
            profiles[name] = {
                "values_per_segment": vals_all,
                "median_across_segments": tp["tr_med"],
                "informativeness_per_segment": infos_all,
                "train_only_informativeness": list(tp["train_only_informativeness"]),
                "heldout_segment_informativeness": heldout_info,
                "peak_segment": tp["peak_segment"],
                "peak_informativeness": tp["peak_informativeness"],
                "delta_post_minus_pre": tp["delta_post_minus_pre"],
                "sign_post_minus_pre": tp["sign_post_minus_pre"],
            }

        signs = [
            pr["sign_post_minus_pre"]
            for pr in profiles.values()
            if pr["sign_post_minus_pre"] in ("up", "down")
        ]
        n_up = sum(1 for s in signs if s == "up")
        n_down = sum(1 for s in signs if s == "down")
        majority = "up" if (signs and n_up >= n_down) else ("down" if signs else "unknown")
        frac_maj = (max(n_up, n_down) / len(signs)) if signs else 0.0

        peaks = [pr["peak_segment"] for pr in profiles.values() if pr["peak_segment"] is not None]
        n_distinct_peaks = len(set(peaks)) if peaks else 0
        top_div = sorted(
            [
                (name, pr["peak_segment"], pr["peak_informativeness"])
                for name, pr in profiles.items()
                if pr["peak_segment"] is not None and math.isfinite(pr["peak_informativeness"])
            ],
            key=lambda x: x[2],
            reverse=True,
        )[:5]

        per_seg_top: Dict[str, List[Dict[str, Any]]] = {}
        for s in range(n_segs):
            if s < last_idx:
                cand_src = [
                    (name, pr["train_only_informativeness"][s])
                    for name, pr in profiles.items()
                    if len(pr["train_only_informativeness"]) > s
                    and math.isfinite(pr["train_only_informativeness"][s])
                ]
            else:
                cand_src = [
                    (name, pr["heldout_segment_informativeness"])
                    for name, pr in profiles.items()
                    if math.isfinite(pr["heldout_segment_informativeness"])
                ]
            cand = sorted(cand_src, key=lambda x: x[1], reverse=True)[:5]
            per_seg_top[f"segment_{s}"] = [
                {"estimator": nm, "informativeness": float(v)} for nm, v in cand
            ]

        per_flux[fname] = {
            "profiles": profiles,
            "convergence": {
                "n_up": int(n_up),
                "n_down": int(n_down),
                "majority_sign": majority,
                "fraction_majority": float(frac_maj),
                "note": "convergence is a tally, not forced consensus; divergence is also informative",
            },
            "divergence": {
                "n_distinct_peak_segments": int(n_distinct_peaks),
                "top_divergent": [
                    {"estimator": nm, "peak_segment": int(ps), "peak_informativeness": float(v)}
                    for nm, ps, v in top_div
                ],
            },
            "complementary_pairs": pairs,
            "per_segment_top": per_seg_top,
        }

    return {
        "status": "ok",
        "segment_boundary_scope": "pre_holdout_prefix_only",
        "motif_selection_scope": "pre_holdout_segments_only",
        "holdout_start_idx": int(holdout_start),
        "holdout_segment_idx": int(last_idx),
        "train_t0_idx": int(train_t0_idx) if train_t0_idx is not None else None,
        "segments": segments,
        "per_flux": per_flux,
        "summary": {
            "n_segments": len(segments),
            "n_training_segments": int(last_idx),
            "n_fluxes": len(ds.flux_names),
            "n_estimators_distinct": len(UNIQUE_ESTIMATORS),
            "n_estimator_names": len(ESTIMATORS),
            "total_complementary_pairs": int(total_pairs),
            "definition": (
                "pre-holdout segment boundaries and candidate pairs frozen before opening "
                "the held-out final segment; convergence and divergence are complementary lenses"
            ),
        },
    }


def level_universal(
    ds: UniversalDataset,
    best_scan: Dict[str, Any],
    cascade: Dict[str, Any],
    est_by_flux: Dict[str, Dict[str, float]],
    cfg: UniversalConfig,
    falsif: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute domain-agnostic structural levels L1..L7."""
    target, control = ds.target, ds.control
    levels: Dict[str, Any] = {}

    if best_scan.get("status") == "ok":
        d = best_scan["cohen_d"]
        direction = "up" if d > 0.05 else ("down" if d < -0.05 else "flat")
        horizon_dirs: List[float] = []
        for h in cfg.horizons:
            idx_h = int(np.clip(best_scan["idx"] + h, cfg.min_group, len(target) - cfg.min_group - 1))
            dh = cohen_d(target[:idx_h], target[idx_h:])
            if math.isfinite(dh):
                horizon_dirs.append(dh)
        stab = stability_weight(horizon_dirs)
        levels["L1_direction"] = {
            "status": "ok",
            "direction": direction,
            "cohen_d": float(d),
            "ci_low": best_scan.get("cohen_d_ci_low"),
            "ci_high": best_scan.get("cohen_d_ci_high"),
            "p_permutation": best_scan.get("p_permutation"),
            "confidence": float(stab),
            "multi_horizon": {
                "horizons": cfg.horizons,
                "cohen_d_by_horizon": horizon_dirs,
                "stability": float(stab),
            },
            "definition": "direction = sign(empirical post-pre effect). Invariant to column names.",
        }

        # L2 Magnitude: stability reflects multi-horizon consistency rather than trivial singleton 1.0
        mean_pre = best_scan.get("mean_pre", float("nan"))
        mean_post = best_scan.get("mean_post", float("nan"))
        rel_change = (
            float((mean_post - mean_pre) / (abs(mean_pre) if mean_pre != 0.0 else 1.0))
            if math.isfinite(mean_pre) and math.isfinite(mean_post)
            else float("nan")
        )
        levels["L2_magnitude"] = {
            "status": "ok",
            "stat_kind": best_scan.get("stat_kind", "mean"),
            "pre_stat": best_scan.get("pre_stat", mean_pre),
            "post_stat": best_scan.get("post_stat", mean_post),
            "abs_cohen_d": float(abs(d)),
            "mean_pre": mean_pre,
            "mean_post": mean_post,
            "relative_change": rel_change,
            "confidence": float(stab),
        }

        # L3 Regime position relative to threshold
        frac_post = float(np.mean(control > best_scan["control_value"]))
        state = "pre" if frac_post < 0.15 else ("post" if frac_post > 0.85 else "transition")
        mw_stab = (
            falsif.get("multi_window", {}).get("stability", 0.0)
            if isinstance(falsif, dict)
            else 0.0
        )
        levels["L3_regime"] = {
            "status": "ok",
            "state": state,
            "fraction_post_threshold": frac_post,
            "confidence": float(mw_stab),
        }

        # L4 Signal strength
        p_corr = best_scan.get("p_channel_adjusted", best_scan.get("p_scan_null", best_scan.get("p_permutation", float("nan"))))
        sig_level = (
            "strong"
            if abs(d) > 1.0 and p_corr is not None and math.isfinite(p_corr) and p_corr <= 0.05
            else ("moderate" if abs(d) > 0.5 else "weak")
        )
        levels["L4_signal"] = {
            "status": "ok",
            "level": sig_level,
            "abs_cohen_d": float(abs(d)),
            "null_model": best_scan.get("null_model"),
            "p_channel_raw": best_scan.get("p_channel_raw", best_scan.get("p_scan_null")),
            "p_channel_adjusted": best_scan.get("p_channel_adjusted"),
            "n_channels_family": best_scan.get("n_channels_family"),
            "p_scan_null": best_scan.get("p_scan_null"),
            "p_permutation_scan_corrected": best_scan.get("p_permutation_scan_corrected"),
            "p_permutation_local": best_scan.get("p_permutation_local"),
            "p_permutation_global": best_scan.get("p_permutation_global"),
            "definition": "signal strength = |effect| + multiplicity-adjusted null p-value; not a risk score or probability",
        }
    else:
        levels["L1_direction"] = {"status": "insufficient_data"}
        levels["L2_magnitude"] = {"status": "insufficient_data"}
        levels["L3_regime"] = {"status": "insufficient_data"}
        levels["L4_signal"] = {"status": "insufficient_data", "level": "unknown"}

    # L5 Complexity: single-pass before/after T0 dimension roughness contrast (always on default path)
    # Evaluates the 13 unique dimension estimators (same subset displayed in reports/L5 contrast).
    # L7 sliding-window interactions & predict_universal() remain behind --complexity-diagnostics.
    t0_idx: Optional[int] = None
    if best_scan.get("status") == "ok" and best_scan.get("idx") is not None:
        t0_idx = int(best_scan["idx"])

    if t0_idx is not None and t0_idx > 15 and (ds.n - t0_idx) > 15:
        left_seg = ds.target[:t0_idx]
        right_seg = ds.target[t0_idx:]
        est_left = apply_dimension_estimators(left_seg)
        est_right = apply_dimension_estimators(right_seg)
        contrast: Dict[str, Dict[str, Any]] = {}
        for name, _, is_dim in UNIQUE_ESTIMATORS:
            if not is_dim:
                continue
            vl = est_left.get(name, float("nan"))
            vr = est_right.get(name, float("nan"))
            delta = float(vr - vl) if math.isfinite(vl) and math.isfinite(vr) else float("nan")
            contrast[name] = {
                "value_left": float(vl),
                "value_right": float(vr),
                "delta": delta,
                "is_dimension_estimator": True,
            }
        dim_deltas = [v["delta"] for v in contrast.values() if math.isfinite(v["delta"])]
        levels["L5_complexity"] = {
            "status": "ok",
            "exploratory": False,
            "mode": "single_pass_contrast",
            "t0_idx": t0_idx,
            "n_left": len(left_seg),
            "n_right": len(right_seg),
            "n_estimators_evaluated": len(contrast),
            "n_dimension_estimators_finite": len(dim_deltas),
            "contrast": contrast,
            "note": "Single-pass dimension roughness description around T0; does not vote in grade_evidence()",
        }
    else:
        levels["L5_complexity"] = {
            "status": "insufficient_data",
            "exploratory": False,
            "mode": "single_pass_contrast",
            "n_estimators_evaluated": 0,
            "note": "T0 not available or segments too short for roughness contrast",
        }

    if not getattr(cfg, "run_complexity_diagnostics", False):
        levels["L6_prediction"] = {
            "status": "disabled_in_core",
            "note": "prediction lives outside analyze() inside predict_universal() and stays locked unless criteria (including L7 exploratory run) pass",
        }
        levels["L7_interactions"] = {
            "status": "disabled_by_default",
            "exploratory": True,
            "segments": [],
            "per_flux": {},
            "summary": {
                "n_segments": 0,
                "n_fluxes": 0,
                "total_complementary_pairs": 0,
                "note": "Exploratory L7 sliding-window interactions disabled on default path; pass run_complexity_diagnostics=True",
            },
        }
        return levels

    # Preserve single-pass contrast computed above for merging into exploratory L5
    l5_contrast_data = levels.get("L5_complexity", {}).get("contrast")
    l5_n_left = levels.get("L5_complexity", {}).get("n_left")
    l5_n_right = levels.get("L5_complexity", {}).get("n_right")
    l5_n_dim_finite = levels.get("L5_complexity", {}).get("n_dimension_estimators_finite", 0)

    all_est: List[float] = []
    for est in est_by_flux.values():
        if isinstance(est, dict):
            all_est.extend(v for v in est.values() if isinstance(v, (int, float)) and math.isfinite(v))

    tlog = compute_tlog(
        est_by_flux.get(ds.target_name, {}) if isinstance(est_by_flux.get(ds.target_name), dict) else {},
        ds.n,
        series=ds.target,
        n_perm=25,
        seed=cfg.seed + 505,
    )
    alerts: List[str] = []
    if (
        tlog.get("calibrated")
        and math.isfinite(tlog.get("z_score", float("nan")))
        and abs(tlog["z_score"]) > 2.0
        and tlog.get("p_permutation", 1.0) <= 0.10
    ):
        alerts.append("t_log_deviates_from_permutation_null")

    levels["L5_complexity"] = {
        "status": "ok",
        "exploratory": True,
        "mode": "full_exploratory",
        "t_log": tlog,
        "n_estimators_evaluated": len(ESTIMATORS),
        "n_unique_estimators": len(UNIQUE_ESTIMATORS),
        "alerts": alerts,
        "confidence": float(stability_weight(all_est) if all_est else 0.0),
        "note": "Exploratory complexity diagnostic only (opt-in via run_complexity_diagnostics=True); never proof of a threshold",
    }
    if l5_contrast_data is not None:
        levels["L5_complexity"]["contrast"] = l5_contrast_data
        levels["L5_complexity"]["n_left"] = l5_n_left
        levels["L5_complexity"]["n_right"] = l5_n_right
        levels["L5_complexity"]["n_dimension_estimators_finite"] = l5_n_dim_finite

    # L6 Prediction disabled in core analysis
    levels["L6_prediction"] = {
        "status": "disabled_in_core",
        "note": "prediction lives outside analyze() inside predict_universal() and stays locked unless criteria pass",
    }

    # L7 Interactions (exploratory opt-in)
    try:
        l7_res = compute_interactions(ds, cascade, cfg)
        if isinstance(l7_res, dict):
            l7_res["exploratory"] = True
        levels["L7_interactions"] = l7_res
    except Exception as exc:
        levels["L7_interactions"] = {"status": "error", "exploratory": True, "error": str(exc)}

    return levels

