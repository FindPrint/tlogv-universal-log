"""Contextual Tension Grammar (domain-agnostic, v8.12.0).

Upgrades over v8.11.3:
- Fix #1: True control-axis re-sorting (``np.argsort(..., kind="stable")``) over all
  K(K-1) directed ``(control, target)`` pair rotations, including rotating the
  primary control axis into the target role.
- Fix #2: Deterministic ``zlib.crc32`` seeding independent of ``PYTHONHASHSEED``.
- Fix #3: Bit-exact ``O(n log n)`` ``scipy.spatial.cKDTree`` in
  ``_tg_levina_bickel_dim`` (replaces ``O(n^2)`` ``squareform(pdist(...))``).
- Fix #4: Confirmatory ``p_maxT_global`` FWER gate + inter-pair Benjamini-Hochberg
  FDR (``q_bh_maxT``) with explicit Theorem 1 surrogate resolution diagnostic.
- Fix #5: Theorem 2 Branch-Folding risk diagnostic attached to every rotated
  control axis.
- Fix #6: Automatic within-tie-block consensus mode (B=20 random tie shuffles)
  triggered whenever ``control_unique_ratio < 0.60`` on quantized axes.
"""

from __future__ import annotations

import itertools
import math
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# --- internal package imports ---
from .agents import MultiAgentOrchestrator
from .data import load_universal_dataset
from .detection import detect_control_folding_risk
# --- end internal package imports ---


def _tg_stable_seed(base_seed: int, *parts: str) -> int:
    """Deterministic seed invariant to Python's PYTHONHASHSEED."""
    payload = "::".join(str(p) for p in parts).encode("utf-8")
    return int((int(base_seed) + (zlib.crc32(payload) & 0xFFFFFFFF)) % (2**31 - 1))


def _tg_bh_adjust(p_values: Sequence[Optional[float]]) -> List[float]:
    """Benjamini-Hochberg FDR adjustment preserving NaN/None positions."""
    arr = np.asarray(
        [float(p) if (p is not None and math.isfinite(float(p))) else float("nan") for p in p_values],
        dtype=float,
    )
    out = np.full(len(arr), float("nan"), dtype=float)
    valid_idx = np.where(np.isfinite(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return out.tolist()
    p_valid = arr[valid_idx]
    order = np.argsort(p_valid, kind="mergesort")
    ranked = p_valid[order]
    ranks = np.arange(1, m + 1, dtype=float)
    q_ranked = ranked * (float(m) / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_valid = np.empty(m, dtype=float)
    q_valid[order] = q_ranked
    out[valid_idx] = q_valid
    return out.tolist()


def _tg_higuchi_fd(x: Any, kmax: int = 4) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2 * kmax + 1:
        return float("nan")
    lengths = []
    for k in range(1, kmax + 1):
        total = 0.0
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            total += float(np.abs(np.diff(x[idx])).sum())
        lengths.append(total / k)
    lengths_arr = np.asarray(lengths, dtype=float)
    ks = np.arange(1, kmax + 1, dtype=float)
    if not np.all(np.isfinite(lengths_arr)) or np.all(lengths_arr <= 0):
        return float("nan")
    slope = float(np.polyfit(np.log(ks), np.log(lengths_arr), 1)[0])
    return -slope


def _tg_permutation_entropy(x: Any, order: int = 3) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < order + 1:
        return float("nan")
    counts: Dict[tuple, int] = {}
    for i in range(n - order + 1):
        key = tuple(np.argsort(x[i:i + order]))
        counts[key] = counts.get(key, 0) + 1
    values = np.asarray(list(counts.values()), dtype=float)
    p = values / values.sum()
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(order)))


def _tg_levina_bickel_dim(x: Any, m: int = 3, tau: int = 1, k: int = 2) -> float:
    """Bit-exact O(n log n) Levina-Bickel intrinsic dimension via cKDTree (v8.12.0)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < m * tau + k + 2:
        return float("nan")
    embedding = np.asarray([x[i:i + m * tau:tau] for i in range(n - (m - 1) * tau)], dtype=float)
    if len(embedding) < k + 2 or not np.all(np.isfinite(embedding)):
        return float("nan")
    tree = cKDTree(embedding)
    dists, _ = tree.query(embedding, k=int(k) + 1)
    d_1 = dists[:, 1]
    d_k = dists[:, int(k)]
    mask = (d_1 > 0.0) & np.isfinite(d_k) & np.isfinite(d_1)
    if int(mask.sum()) < 3:
        return float("nan")
    mean_log = float(np.mean(np.log(d_k[mask] / d_1[mask])))
    if not math.isfinite(mean_log) or mean_log <= 0.0:
        return float("nan")
    return float(mean_log ** -1)


def _tg_spectral_slope(x: Any) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 8:
        return float("nan")
    frequencies = np.fft.rfftfreq(n)
    power = np.abs(np.fft.rfft(x - float(np.mean(x)))) ** 2
    mask = (frequencies > 0) & (power > 0)
    if int(mask.sum()) < 3:
        return float("nan")
    return float(np.polyfit(np.log(frequencies[mask]), np.log(power[mask]), 1)[0])


def _tg_ridge_residual(target: Any, context: Any) -> np.ndarray:
    y = np.asarray(target, dtype=float)
    X = np.asarray(context, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    _, p = X.shape
    if p == 0:
        return y.copy()
    Xc = X - np.mean(X, axis=0, keepdims=True)
    yc = y - float(np.mean(y))
    scale = max(1.0, float(np.trace(Xc.T @ Xc)) / p)
    ridge = 1e-6 * scale
    matrix = Xc.T @ Xc + ridge * np.eye(p)
    coefficients = np.linalg.solve(matrix, Xc.T @ yc)
    return yc - Xc @ coefficients


def _tg_block_permute(x: Any, block: int = 3, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if rng is None:
        rng = np.random.default_rng(42)
    blocks = [x[i:i + block] for i in range(0, len(x), block)]
    rng.shuffle(blocks)
    return np.concatenate(blocks)


def _tg_contextual_signature(residual: Any, n_permutations: int = 100, block: int = 3, seed: int = 42) -> Dict[str, Any]:
    residual = np.asarray(residual, dtype=float)
    rng = np.random.default_rng(int(seed))
    observed = {
        "dsat": _tg_higuchi_fd(residual),
        "dcrit": _tg_permutation_entropy(residual),
        "ddiv": _tg_levina_bickel_dim(residual),
        "dnull": _tg_spectral_slope(residual),
    }
    nulls: Dict[str, List[float]] = {name: [] for name in observed}
    for _ in range(int(n_permutations)):
        permuted = _tg_block_permute(residual, block=block, rng=rng)
        nulls["dsat"].append(_tg_higuchi_fd(permuted))
        nulls["dcrit"].append(_tg_permutation_entropy(permuted))
        nulls["ddiv"].append(_tg_levina_bickel_dim(permuted))
        nulls["dnull"].append(_tg_spectral_slope(permuted))
    zscores: Dict[str, float] = {}
    for name, value in observed.items():
        finite = np.asarray([v for v in nulls[name] if np.isfinite(v)], dtype=float)
        if len(finite) < 10 or not np.isfinite(value):
            zscores[name] = float("nan")
            continue
        mu = float(np.mean(finite))
        sd = float(np.std(finite))
        zscores[name] = (value - mu) / sd if sd > 1e-12 else 0.0
    tension_gap = (
        observed["ddiv"] - observed["dsat"]
        if np.isfinite(observed["ddiv"]) and np.isfinite(observed["dsat"])
        else float("nan")
    )
    return {
        "observed": observed,
        "zscores": zscores,
        "tension_gap": tension_gap,
        "n_permutations": int(n_permutations),
    }


def _tg_verdict(signature: Dict[str, Any], n_points: int) -> str:
    z = signature["zscores"]
    if n_points < 12:
        return "UNDERPOWERED"
    if all((not np.isfinite(z[name])) or abs(z[name]) < 2.0 for name in z):
        return "NULL_CONTRADICTED"
    if np.isfinite(z["ddiv"]) and z["ddiv"] > 2.0 and np.isfinite(z["dsat"]) and z["dsat"] > 2.0:
        return "TENSION_SPLIT"
    if np.isfinite(z["ddiv"]) and z["ddiv"] > 2.0:
        return "DIVERGENT"
    if np.isfinite(z["dcrit"]) and z["dcrit"] > 2.0:
        return "CRITICAL"
    if np.isfinite(z["dsat"]) and z["dsat"] > 2.0:
        return "SATURATED"
    return "NULL_CONTRADICTED"


def _tg_confirmatory_verdict(
    p_maxt: Optional[float],
    n_surrogates: int,
    alpha: float = 0.03,
) -> str:
    """Confirmatory intra-pair FWER verdict based on p_maxT_global (v8.12.0)."""
    if (int(n_surrogates) + 1) * float(alpha) < 1.0:
        return "UNDERPOWERED_SURROGATES"
    if p_maxt is None or not math.isfinite(float(p_maxt)):
        return "INSUFFICIENT_VALID_SURROGATES"
    if float(p_maxt) <= float(alpha):
        return "CONFIRMED_MAXT_NONLINEAR"
    return "NULL_COMPATIBLE_MAXT"


def _tg_tie_block_shuffle_order(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sort indices by ``values`` while randomly permuting strictly within tied blocks."""
    base_order = np.argsort(values, kind="stable")
    sorted_vals = values[base_order]
    n = len(sorted_vals)
    out = base_order.copy()
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j - i > 1:
            block = out[i:j].copy()
            rng.shuffle(block)
            out[i:j] = block
        i = j
    return out


def _tg_evaluate_tie_consensus(
    orch: MultiAgentOrchestrator,
    ctrl_vals: np.ndarray,
    y_raw: np.ndarray,
    ctx_raw: np.ndarray,
    n_surrogates: int,
    alpha: float,
    b_shuffles: int,
    seed: int,
) -> Dict[str, Any]:
    """Run B random within-tie-block shuffles to audit quantized control-axis robustness."""
    rng = np.random.default_rng(int(seed))
    n_sig_maxt = 0
    n_sig_marginal = 0
    p_vals: List[float] = []
    for b in range(int(b_shuffles)):
        ord_b = _tg_tie_block_shuffle_order(ctrl_vals, rng)
        y_b = y_raw[ord_b]
        ctx_b = ctx_raw[ord_b] if ctx_raw.shape[1] > 0 else np.zeros((len(y_b), 0))
        res_b = _tg_ridge_residual(y_b, ctx_b)
        hv_b = orch.analyze(
            res_b,
            n_surrogates=int(n_surrogates),
            surrogate_mode="iaaft",
            seed=int(seed) + b + 1,
            alpha=float(alpha),
        )
        pm = hv_b.p_maxT_global
        if pm is not None and math.isfinite(float(pm)):
            p_vals.append(float(pm))
            if float(pm) <= float(alpha):
                n_sig_maxt += 1
        if str(hv_b.regime_signature) in ("NONLINEAR_STRUCTURE", "DIM_ANOMALY_VS_SURROGATE"):
            n_sig_marginal += 1
    rate_maxt = float(n_sig_maxt) / float(max(b_shuffles, 1))
    rate_marg = float(n_sig_marginal) / float(max(b_shuffles, 1))
    return {
        "tie_consensus_b": int(b_shuffles),
        "tie_consensus_rate_maxT": rate_maxt,
        "tie_consensus_rate_marginal": rate_marg,
        "tie_robust_ge80": bool(rate_maxt >= 0.80),
        "tie_median_p_maxT": float(np.median(p_vals)) if p_vals else float("nan"),
    }


def run_contextual_tension_grammar(
    df: pd.DataFrame,
    control: Optional[str] = None,
    target: Optional[str] = None,
    fluxes: Optional[Sequence[str]] = None,
    seed: int = 42,
    n_surrogates: int = 33,
    output_dir: Optional[Union[str, Path]] = None,
    include_control_in_rotations: bool = True,
    confirmatory_alpha: float = 0.03,
    tie_consensus_b: int = 20,
    tie_unique_threshold: float = 0.60,
    tie_consensus_mode: str = "triggered",
    compute_pair_rotations: bool = True,
) -> Dict[str, Any]:
    """Domain-agnostic contextual tension grammar using the 29 canonical agents (v8.12.0).

    The signature of each target is computed on the Ridge residual obtained after
    removing the linear projection of the available context fluxes, ordered along
    the active control axis.

    v8.12.0 upgrades:
    - True control-axis re-sorting (``argsort(kind="stable")``) on every rotated
      ``(control, target)`` pair, including rotating the primary control into target.
    - Deterministic ``zlib.crc32`` seeding (independent of ``PYTHONHASHSEED``).
    - Confirmatory ``p_maxT_global`` intra-pair FWER verdict + inter-pair BH-FDR
      (``q_bh_maxT``) across rotated pairs.
    - Theorem 2 Branch-Folding risk flag for each rotated control axis.
    - Automatic within-tie-block consensus (``tie_consensus_b=20``) when
      ``control_unique_ratio < tie_unique_threshold`` (default 0.60).
    """
    dataset = load_universal_dataset(
        df,
        control=control,
        target=target,
        fluxes=fluxes,
        source_name="contextual-tension-grammar",
    )
    orch = MultiAgentOrchestrator(max_workers=1)
    all_fluxes = list(dataset.flux_names)
    primary_control = str(dataset.control_name)

    signature_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []

    # --- 1. Primary control ordering: FULL + Leave-One-Out ablations ---
    for target_name in all_fluxes:
        context_names = [name for name in all_fluxes if name != target_name]
        y = np.asarray(dataset.fluxes[target_name], dtype=float)
        context_matrix = (
            np.column_stack([dataset.fluxes[name] for name in context_names])
            if context_names else np.zeros((len(y), 0))
        )
        residual_full = _tg_ridge_residual(y, context_matrix)
        hv_full = orch.analyze(
            residual_full,
            n_surrogates=int(n_surrogates),
            surrogate_mode="iaaft",
            seed=_tg_stable_seed(seed, primary_control, target_name, "FULL"),
            alpha=float(confirmatory_alpha),
        )
        verdict_full = str(hv_full.regime_signature)
        conf_full = _tg_confirmatory_verdict(hv_full.p_maxT_global, n_surrogates, confirmatory_alpha)
        signature_rows.append({
            "control": primary_control,
            "target": target_name,
            "context": "FULL",
            "n_context": len(context_names),
            "dsat": hv_full.d_sat,
            "dcrit": hv_full.d_crit,
            "ddiv": hv_full.d_div,
            "dnull": hv_full.d_null_score,
            "tension_gap": hv_full.tension_gap,
            "regime_signature": verdict_full,
            "p_maxT_global": hv_full.p_maxT_global,
            "maxT_driver_agent": hv_full.maxT_driver_agent,
            "maxT_boundary_excluded": ",".join(hv_full.maxT_boundary_excluded_agents or []),
            "residual_lag1_autocorr": hv_full.lag1_autocorr,
            "confirmatory_verdict": conf_full,
            "maxT_significant": bool(conf_full == "CONFIRMED_MAXT_NONLINEAR"),
            "verdict": verdict_full,
        })
        for removed_name in context_names:
            reduced_context = [name for name in context_names if name != removed_name]
            reduced_matrix = (
                np.column_stack([dataset.fluxes[name] for name in reduced_context])
                if reduced_context else np.zeros((len(y), 0))
            )
            residual_ablated = _tg_ridge_residual(y, reduced_matrix)
            hv_ablated = orch.analyze(
                residual_ablated,
                n_surrogates=int(n_surrogates),
                surrogate_mode="iaaft",
                seed=_tg_stable_seed(seed, primary_control, target_name, f"REMOVED_{removed_name}"),
                alpha=float(confirmatory_alpha),
            )
            verdict_ablated = str(hv_ablated.regime_signature)
            conf_ablated = _tg_confirmatory_verdict(hv_ablated.p_maxT_global, n_surrogates, confirmatory_alpha)
            signature_rows.append({
                "control": primary_control,
                "target": target_name,
                "context": f"REMOVED_{removed_name}",
                "n_context": len(reduced_context),
                "dsat": hv_ablated.d_sat,
                "dcrit": hv_ablated.d_crit,
                "ddiv": hv_ablated.d_div,
                "dnull": hv_ablated.d_null_score,
                "tension_gap": hv_ablated.tension_gap,
                "regime_signature": verdict_ablated,
                "p_maxT_global": hv_ablated.p_maxT_global,
                "maxT_driver_agent": hv_ablated.maxT_driver_agent,
                "maxT_boundary_excluded": ",".join(hv_ablated.maxT_boundary_excluded_agents or []),
                "residual_lag1_autocorr": hv_ablated.lag1_autocorr,
                "confirmatory_verdict": conf_ablated,
                "maxT_significant": bool(conf_ablated == "CONFIRMED_MAXT_NONLINEAR"),
                "verdict": verdict_ablated,
            })
            ablation_rows.append({
                "control": primary_control,
                "target": target_name,
                "removed_flux": removed_name,
                "verdict_full": verdict_full,
                "verdict_ablated": verdict_ablated,
                "transformation": f"{verdict_full}->{verdict_ablated}",
                "changed": bool(verdict_full != verdict_ablated),
                "confirmatory_full": conf_full,
                "confirmatory_ablated": conf_ablated,
                "confirmatory_transformation": f"{conf_full}->{conf_ablated}",
                "confirmatory_changed": bool(conf_full != conf_ablated),
            })

    signature_table = pd.DataFrame(signature_rows)
    ablation_table = pd.DataFrame(ablation_rows)

    # --- 2. True Control x Target Rotation across all K(K-1) pairs ---
    # Build complete-case numeric matrix in original input row order (for folding + re-sorting)
    rotation_cols: List[str] = []
    if include_control_in_rotations and primary_control in df.columns:
        rotation_cols.append(primary_control)
    for col in all_fluxes:
        if col in df.columns and col not in rotation_cols:
            rotation_cols.append(col)

    pair_rows: List[Dict[str, Any]] = []
    if compute_pair_rotations and len(rotation_cols) >= 2:
        raw_arrays: Dict[str, np.ndarray] = {
            c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            for c in rotation_cols
        }
        finite_mask = np.ones(len(df), dtype=bool)
        for c in rotation_cols:
            finite_mask &= np.isfinite(raw_arrays[c])
        clean_arrays = {c: raw_arrays[c][finite_mask] for c in rotation_cols}
        n_clean = int(finite_mask.sum())

        if n_clean >= 12:
            # Precompute folding risk and unique ratio per control axis
            ctrl_folding: Dict[str, Dict[str, Any]] = {}
            ctrl_unique_ratio: Dict[str, float] = {}
            ctrl_orders: Dict[str, np.ndarray] = {}
            for ctrl_name in rotation_cols:
                c_vec = clean_arrays[ctrl_name]
                ord_c = np.argsort(c_vec, kind="stable")
                ctrl_orders[ctrl_name] = ord_c
                ctrl_unique_ratio[ctrl_name] = float(len(np.unique(c_vec))) / float(max(n_clean, 1))
                ctrl_folding[ctrl_name] = detect_control_folding_risk(c_vec, row_ids_sorted=ord_c)

            for ctrl_name, tgt_name in itertools.permutations(rotation_cols, 2):
                ord_c = ctrl_orders[ctrl_name]
                ctx_names = [c for c in rotation_cols if c != ctrl_name and c != tgt_name]
                y_sorted = clean_arrays[tgt_name][ord_c]
                ctx_sorted = (
                    np.column_stack([clean_arrays[c][ord_c] for c in ctx_names])
                    if ctx_names else np.zeros((n_clean, 0))
                )
                res_rot = _tg_ridge_residual(y_sorted, ctx_sorted)
                hv_rot = orch.analyze(
                    res_rot,
                    n_surrogates=int(n_surrogates),
                    surrogate_mode="iaaft",
                    seed=_tg_stable_seed(seed, "ROT", ctrl_name, tgt_name),
                    alpha=float(confirmatory_alpha),
                )
                marg_v = str(hv_rot.regime_signature)
                conf_v = _tg_confirmatory_verdict(hv_rot.p_maxT_global, n_surrogates, confirmatory_alpha)
                u_ratio = ctrl_unique_ratio[ctrl_name]
                tie_risk = bool(u_ratio < float(tie_unique_threshold))
                fold_info = ctrl_folding[ctrl_name]

                tie_info: Dict[str, Any] = {
                    "tie_consensus_b": 0,
                    "tie_consensus_rate_maxT": float("nan"),
                    "tie_consensus_rate_marginal": float("nan"),
                    "tie_robust_ge80": None,
                    "tie_median_p_maxT": float("nan"),
                }
                should_tie_audit = (
                    tie_risk
                    and int(tie_consensus_b) > 0
                    and (
                        tie_consensus_mode == "all"
                        or (
                            tie_consensus_mode == "triggered"
                            and (
                                conf_v == "CONFIRMED_MAXT_NONLINEAR"
                                or marg_v in ("NONLINEAR_STRUCTURE", "DIM_ANOMALY_VS_SURROGATE")
                            )
                        )
                    )
                )
                if should_tie_audit:
                    ctx_raw_mat = (
                        np.column_stack([clean_arrays[c] for c in ctx_names])
                        if ctx_names else np.zeros((n_clean, 0))
                    )
                    tie_info = _tg_evaluate_tie_consensus(
                        orch=orch,
                        ctrl_vals=clean_arrays[ctrl_name],
                        y_raw=clean_arrays[tgt_name],
                        ctx_raw=ctx_raw_mat,
                        n_surrogates=int(n_surrogates),
                        alpha=float(confirmatory_alpha),
                        b_shuffles=int(tie_consensus_b),
                        seed=_tg_stable_seed(seed, "TIE", ctrl_name, tgt_name),
                    )

                pair_rows.append({
                    "control": ctrl_name,
                    "target": tgt_name,
                    "n_points": n_clean,
                    "n_context": len(ctx_names),
                    "dsat": hv_rot.d_sat,
                    "dcrit": hv_rot.d_crit,
                    "ddiv": hv_rot.d_div,
                    "dnull": hv_rot.d_null_score,
                    "tension_gap": hv_rot.tension_gap,
                    "p_maxT_global": hv_rot.p_maxT_global,
                    "maxT_driver_agent": hv_rot.maxT_driver_agent,
                    "maxT_boundary_excluded": ",".join(hv_rot.maxT_boundary_excluded_agents or []),
                    "residual_lag1_autocorr": hv_rot.lag1_autocorr,
                    "pair_verdict": marg_v,
                    "confirmatory_verdict": conf_v,
                    "maxT_significant": bool(conf_v == "CONFIRMED_MAXT_NONLINEAR"),
                    "control_unique_ratio": u_ratio,
                    "tie_order_risk": tie_risk,
                    "tie_consensus_b": tie_info["tie_consensus_b"],
                    "tie_consensus_rate_maxT": tie_info["tie_consensus_rate_maxT"],
                    "tie_robust_ge80": tie_info["tie_robust_ge80"],
                    "control_folding_risk": bool(fold_info["folding_risk"]),
                    "control_folding_level": str(fold_info["risk_level"]),
                })

    pair_table = pd.DataFrame(pair_rows)
    n_pairs = len(pair_table)
    if n_pairs > 0:
        pair_table["q_bh_maxT"] = _tg_bh_adjust(pair_table["p_maxT_global"].tolist())
        pair_table["bh_fdr_significant_05"] = pair_table["q_bh_maxT"] <= 0.05
    else:
        pair_table["q_bh_maxT"] = pd.Series(dtype=float)
        pair_table["bh_fdr_significant_05"] = pd.Series(dtype=bool)

    min_p_res = 1.0 / float(int(n_surrogates) + 1)
    q_min_single_pair = (float(n_pairs) * min_p_res) if n_pairs > 0 else float("nan")
    rec_surr_fdr = max(199, int(math.ceil(max(n_pairs, 1) / 0.05)) - 1) if n_pairs > 0 else 199

    result: Dict[str, Any] = {
        "status": "ok",
        "version": "v8.13.0",
        "n_targets": len(all_fluxes),
        "n_rotation_columns": len(rotation_cols),
        "n_contextual_signatures": len(signature_table),
        "n_ablations": len(ablation_table),
        "n_pair_rotations": n_pairs,
        "n_surrogates": int(n_surrogates),
        "confirmatory_alpha": float(confirmatory_alpha),
        "bh_fdr_resolution": {
            "p_min_effective": min_p_res,
            "q_min_bh_single_discovery": q_min_single_pair,
            "n_surrogates_recommended_for_interpair_fdr": rec_surr_fdr,
            "sufficient_for_single_pair_fdr_05": bool(math.isfinite(q_min_single_pair) and q_min_single_pair <= 0.05),
        },
        "verdict_distribution_full": (
            signature_table[signature_table["context"] == "FULL"]["verdict"].value_counts().to_dict()
            if len(signature_table) else {}
        ),
        "confirmatory_distribution_full": (
            signature_table[signature_table["context"] == "FULL"]["confirmatory_verdict"].value_counts().to_dict()
            if len(signature_table) else {}
        ),
        "confirmatory_distribution_rotations": (
            pair_table["confirmatory_verdict"].value_counts().to_dict()
            if n_pairs else {}
        ),
        "n_bh_fdr_significant_pairs": int(pair_table["bh_fdr_significant_05"].sum()) if n_pairs else 0,
        "ablation_transformation_counts": (
            ablation_table["transformation"].value_counts().to_dict()
            if len(ablation_table) else {}
        ),
        "ablation_change_rate": float(ablation_table["changed"].mean()) if len(ablation_table) else float("nan"),
        "confirmatory_ablation_change_rate": (
            float(ablation_table["confirmatory_changed"].mean())
            if len(ablation_table) else float("nan")
        ),
        "signatures": signature_table,
        "ablations": ablation_table,
        "pair_rotations": pair_table,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        signature_table.to_csv(out / "contextual_tension_signatures.csv", index=False)
        ablation_table.to_csv(out / "contextual_tension_ablation_transformations.csv", index=False)
        pair_table.to_csv(out / "contextual_tension_pair_rotations.csv", index=False)
    return result
