"""Exhaustive Control x Target Rotation and Remove-One / Add-One Flux Ablation Engine.

Implements three mathematically linked layers built strictly on the unmodified
UNIVERSAL_LOG v8.11.3 canonical monolith:

- Layer A (Exhaustive Control x Target Rotation on FULL):
    All K(K-1) = 56 directed (control, target) pairs evaluated with full
    UNIVERSAL_LOG.analyze() (structural channel routing, falsification suite,
    strictly causal walk-forward, Evidence Grade A-D, multi-regime, Voie 2).
- Layer B (Multivariate Ablation x Control Rotation):
    All 87 (ablation_subset, control) states across FULL, STD_BASELINE,
    ADD_<uncommon>, and REMOVE_<flux> evaluated with scan_multivariate_channels()
    (Cholesky-coupled Marriott-Pope AR(1)/ARIMA(1,1,0) surrogate null).
- Layer C (Contextual Tension Grammar x Exhaustive Ablation x Control-Target Rotation):
    All 502 directed (ablation_subset, control, target) states per system:
    * TRUE control-axis re-ordering (re-sorting along each rotated control c,
      correcting the static-ordering bug identified in the upstream monolith).
    * Deterministic CRC32-based seeding (correcting PYTHONHASHSEED non-determinism
      identified in the upstream monolith).
    * Dual-engine cross-audit:
        - TG-29: Canonical 29-agent MultiAgentOrchestrator with IAAFT surrogates (M=33)
        - TG-4 : 4-anchor block-permutation grammar (n_perm=100, block=3) with
                 mathematically equivalent cKDTree Levina-Bickel acceleration.
"""
from __future__ import annotations

import itertools
import json
import math
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import (
    DATA_PROCESSED_DIR,
    MASTER_SEED,
    N_PERMUTATIONS_TG4,
    N_SURROGATES_TG29,
    TABLES_DIR,
    TG4_BLOCK_SIZE,
    SystemSpec,
    build_ablation_subsets,
)
from .monolith_bridge import limit_blas_threads, load_monolith


def deterministic_seed(base_seed: int, *tokens: str) -> int:
    """Process-independent deterministic seed (replaces Python's salted hash())."""
    payload = "|".join(str(t) for t in tokens).encode("utf-8")
    return int(base_seed) + (zlib.crc32(payload) % 100000)


# ---------------------------------------------------------------------------
# Fast bit-equivalent TG-4 helpers (verified <1e-12 vs monolith _tg_*)
# ---------------------------------------------------------------------------

def tg4_levina_bickel_kdtree(x: np.ndarray, m: int = 3, tau: int = 1, k: int = 2) -> float:
    """O(n log n) cKDTree implementation exact-equivalent to monolith _tg_levina_bickel_dim."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < m * tau + k + 2:
        return float("nan")
    n_emb = n - (m - 1) * tau
    if n_emb < k + 2:
        return float("nan")
    idx = np.arange(n_emb)[:, None] + np.arange(m)[None, :] * tau
    emb = arr[idx]
    tree = cKDTree(emb)
    # Query k+1 nearest neighbors (col 0 is self at distance 0)
    dists, _ = tree.query(emb, k=k + 1)
    d_1 = dists[:, 1]
    d_k = dists[:, k]
    mask = (d_1 > 0.0) & np.isfinite(d_1) & np.isfinite(d_k)
    if int(mask.sum()) < 3:
        return float("nan")
    mean_log = float(np.mean(np.log(d_k[mask] / d_1[mask])))
    if not math.isfinite(mean_log) or mean_log <= 0.0:
        return float("nan")
    return float(1.0 / mean_log)


def tg4_contextual_signature_fast(
    ulog: Any,
    residual: np.ndarray,
    n_permutations: int = N_PERMUTATIONS_TG4,
    block: int = TG4_BLOCK_SIZE,
    seed: int = MASTER_SEED,
) -> Dict[str, Any]:
    """Compute exact 4-anchor block-permutation signature matching monolith _tg_contextual_signature."""
    res = np.asarray(residual, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    obs = {
        "dsat": float(ulog._tg_higuchi_fd(res)),
        "dcrit": float(ulog._tg_permutation_entropy(res)),
        "ddiv": tg4_levina_bickel_kdtree(res),
        "dnull": float(ulog._tg_spectral_slope(res)),
    }
    nulls: Dict[str, List[float]] = {k: [] for k in obs}
    for _ in range(int(n_permutations)):
        perm = ulog._tg_block_permute(res, block=block, rng=rng)
        nulls["dsat"].append(float(ulog._tg_higuchi_fd(perm)))
        nulls["dcrit"].append(float(ulog._tg_permutation_entropy(perm)))
        nulls["ddiv"].append(tg4_levina_bickel_kdtree(perm))
        nulls["dnull"].append(float(ulog._tg_spectral_slope(perm)))

    zscores: Dict[str, float] = {}
    for name, val in obs.items():
        fin = np.asarray([v for v in nulls[name] if math.isfinite(v)], dtype=np.float64)
        if len(fin) < 10 or not math.isfinite(val):
            zscores[name] = float("nan")
            continue
        mu = float(np.mean(fin))
        sd = float(np.std(fin))
        zscores[name] = (val - mu) / sd if sd > 1e-12 else 0.0

    tgap = (
        obs["ddiv"] - obs["dsat"]
        if math.isfinite(obs["ddiv"]) and math.isfinite(obs["dsat"])
        else float("nan")
    )
    sig = {
        "observed": obs,
        "zscores": zscores,
        "tension_gap": tgap,
        "n_permutations": int(n_permutations),
    }
    sig["verdict"] = str(ulog._tg_verdict(sig, len(res)))
    return sig


# ---------------------------------------------------------------------------
# Worker initializers & per-task evaluators
# ---------------------------------------------------------------------------

_WORKER_ULOG: Any = None
_WORKER_ORCH: Any = None


def _init_worker() -> None:
    global _WORKER_ULOG, _WORKER_ORCH
    limit_blas_threads()
    _WORKER_ULOG = load_monolith()
    _WORKER_ORCH = _WORKER_ULOG.MultiAgentOrchestrator(max_workers=1)


def _eval_layer_a_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: run canonical UNIVERSAL_LOG.analyze() on one directed (control, target) pair."""
    ulog = _WORKER_ULOG
    df = pd.read_csv(task["csv_path"])
    ctrl = task["control"]
    tgt = task["target"]
    all_fluxes = task["all_fluxes"]
    flux_cols = [c for c in all_fluxes if c != ctrl]

    cfg = ulog.UniversalConfig(
        mode="fast",
        seed=int(task["seed"]),
        verbose=False,
    )
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="tlogv_la_") as td:
        res = ulog.analyze(
            df,
            control=ctrl,
            target=tgt,
            fluxes=flux_cols,
            config=cfg,
            output_dir=td,
        )
    dt = time.time() - t0

    sc = res.get("scan", {})
    gr = res.get("grade", {})
    wf = res.get("walk_forward", {})
    mr = res.get("multi_regime", {})
    mv = res.get("multivariate_scan", {})
    uc = res.get("universal_contract", {})
    vo2_full = res.get("holographic_vo2", {}).get("full", {})
    vo2_delta = res.get("holographic_vo2", {}).get("delta_tension_gap", float("nan"))
    checks = gr.get("checks", {})
    inv = res.get("invariance_rename_test", {})

    t0_val = sc.get("control_value", float("nan"))
    theo = task["theoretical_critical"]
    if theo is not None and ctrl == task["canonical_control"] and isinstance(t0_val, (int, float)) and math.isfinite(float(t0_val)):
        abs_err = abs(float(t0_val) - float(theo))
        rel_err = abs_err / abs(float(theo))
    else:
        abs_err = float("nan")
        rel_err = float("nan")

    ctrl_vals = pd.to_numeric(df[ctrl], errors="coerce").dropna()
    uniq_ratio = float(ctrl_vals.nunique()) / float(len(ctrl_vals)) if len(ctrl_vals) else float("nan")

    return {
        "system_id": task["system_id"],
        "domain": task["domain"],
        "n_points": int(uc.get("n", len(df))),
        "control": ctrl,
        "control_type": task["control_type"],
        "target": tgt,
        "target_type": task["target_type"],
        "pair_category": f"{task['control_type']}->{task['target_type']}",
        "is_canonical_control": bool(ctrl == task["canonical_control"]),
        "control_monotone": bool(uc.get("control_monotone", False)),
        "axis_regularity": str(uc.get("axis_regularity", "unknown")),
        "dt_cv": float(uc.get("dt_cv", float("nan"))) if uc.get("dt_cv") is not None else float("nan"),
        "control_unique_ratio": uniq_ratio,
        "grade": str(gr.get("grade", "D")),
        "grade_verdict": str(gr.get("verdict", "")),
        "n_checks_passed": int(gr.get("n_checks_passed", 0)),
        "detector": str(sc.get("detector", "none")),
        "T0": float(t0_val) if t0_val is not None else float("nan"),
        "T0_idx": int(sc.get("idx", -1)) if sc.get("idx") is not None else -1,
        "abs_err_critical": abs_err,
        "rel_err_critical": rel_err,
        "cohen_d": float(sc.get("cohen_d", float("nan"))) if sc.get("cohen_d") is not None else float("nan"),
        "cohen_d_ci_low": float(sc.get("cohen_d_ci_low", float("nan"))) if sc.get("cohen_d_ci_low") is not None else float("nan"),
        "cohen_d_ci_high": float(sc.get("cohen_d_ci_high", float("nan"))) if sc.get("cohen_d_ci_high") is not None else float("nan"),
        "p_permutation": float(sc.get("p_permutation", float("nan"))) if sc.get("p_permutation") is not None else float("nan"),
        "p_scan_null": float(sc.get("p_scan_null", float("nan"))) if sc.get("p_scan_null") is not None else float("nan"),
        "p_channel_adjusted": float(sc.get("p_channel_adjusted", float("nan"))) if sc.get("p_channel_adjusted") is not None else float("nan"),
        "wf_persistence": float(wf.get("persistence_rate", float("nan"))) if wf.get("persistence_rate") is not None else float("nan"),
        "wf_f1": float(wf.get("mean_f1", float("nan"))) if wf.get("mean_f1") is not None else float("nan"),
        "multi_regime_n_breaks": int(mr.get("n_breaks", 0)),
        "multi_regime_verdict": str(mr.get("verdict", "")),
        "mv_full_verdict": str(mv.get("verdict", "")),
        "mv_full_T0": float(mv.get("control_value", float("nan"))) if mv.get("control_value") is not None else float("nan"),
        "mv_full_composite_d": float(mv.get("composite_effect", float("nan"))) if mv.get("composite_effect") is not None else float("nan"),
        "vo2_d_sat": float(vo2_full.get("d_sat", float("nan"))) if vo2_full.get("d_sat") is not None else float("nan"),
        "vo2_d_crit": float(vo2_full.get("d_crit", float("nan"))) if vo2_full.get("d_crit") is not None else float("nan"),
        "vo2_d_div": float(vo2_full.get("d_div", float("nan"))) if vo2_full.get("d_div") is not None else float("nan"),
        "vo2_d_null": float(vo2_full.get("d_null_score", float("nan"))) if vo2_full.get("d_null_score") is not None else float("nan"),
        "vo2_tension_gap": float(vo2_full.get("tension_gap", float("nan"))) if vo2_full.get("tension_gap") is not None else float("nan"),
        "vo2_delta_tension_gap": float(vo2_delta) if vo2_delta is not None else float("nan"),
        "vo2_regime_signature": str(vo2_full.get("regime_signature", "UNKNOWN")),
        "p3_rename_invariant": bool(inv.get("passed", False)) if isinstance(inv, dict) else bool(inv),
        "checks_json": json.dumps(checks, default=str),
        "runtime_s": round(dt, 3),
    }


def _eval_layer_b_mv(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: run canonical scan_multivariate_channels() on one (ablation_subset, control) state."""
    ulog = _WORKER_ULOG
    df = pd.read_csv(task["csv_path"])
    subset_fluxes = list(task["subset_fluxes"])
    ctrl = task["control"]
    other = [c for c in subset_fluxes if c != ctrl]

    ds = ulog.load_universal_dataset(
        df[subset_fluxes],
        control=ctrl,
        target=other[0],
        fluxes=other,
        source_name=f"mv_{task['system_id']}_{task['subset_id']}",
    )
    min_group = 4
    ws = sorted({max(min_group * 2, ds.n // 10), max(min_group * 2, ds.n // 5), max(min_group * 2, ds.n // 3)})
    ws = [w for w in ws if w < ds.n // 2]
    w_sm = ws[0] if ws else max(min_group, ds.n // 5)

    t0 = time.time()
    mv = ulog.scan_multivariate_channels(
        ds.control,
        ds.fluxes,
        window=w_sm,
        min_group=min_group,
        n_perm=200,
        n_surrogates=200,
        seed=int(task["seed"]),
    )
    dt = time.time() - t0

    t0_val = mv.get("control_value", float("nan"))
    theo = task["theoretical_critical"]
    if theo is not None and ctrl == task["canonical_control"] and isinstance(t0_val, (int, float)) and math.isfinite(float(t0_val)):
        abs_err = abs(float(t0_val) - float(theo))
    else:
        abs_err = float("nan")

    return {
        "system_id": task["system_id"],
        "domain": task["domain"],
        "subset_id": task["subset_id"],
        "ablation_kind": task["ablation_kind"],
        "perturbed_flux": task["perturbed_flux"],
        "perturbed_flux_type": task["perturbed_flux_type"],
        "n_subset_fluxes": len(subset_fluxes),
        "control": ctrl,
        "control_type": task["control_type"],
        "is_canonical_control": bool(ctrl == task["canonical_control"]),
        "mv_status": str(mv.get("status", "")),
        "mv_verdict": str(mv.get("verdict", "")),
        "mv_T0": float(t0_val) if t0_val is not None else float("nan"),
        "mv_idx": int(mv.get("idx", -1)) if mv.get("idx") is not None else -1,
        "mv_abs_err_critical": abs_err,
        "mv_composite_d": float(mv.get("composite_effect", float("nan"))) if mv.get("composite_effect") is not None else float("nan"),
        "mv_p_perm": float(mv.get("p_permutation_scan_corrected", float("nan"))) if mv.get("p_permutation_scan_corrected") is not None else float("nan"),
        "mv_p_surrogate": float(mv.get("p_multivariate_surrogate", float("nan"))) if mv.get("p_multivariate_surrogate") is not None else float("nan"),
        "mv_n_fluxes_used": int(mv.get("n_fluxes", len(other))),
        "runtime_s": round(dt, 3),
    }


def _eval_layer_c_chunk(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Worker: evaluate a batch of (subset, control, target) states under TG-29 + TG-4."""
    ulog = _WORKER_ULOG
    orch = _WORKER_ORCH
    csv_cache: Dict[str, pd.DataFrame] = {}
    out_rows: List[Dict[str, Any]] = []

    for task in tasks:
        csv_path = task["csv_path"]
        if csv_path not in csv_cache:
            csv_cache[csv_path] = pd.read_csv(csv_path)
        df = csv_cache[csv_path]

        ctrl = task["control"]
        tgt = task["target"]
        context_cols = list(task["context_cols"])

        # TRUE control-axis sorting (stable argsort)
        c_vals = df[ctrl].to_numpy(dtype=np.float64)
        order = np.argsort(c_vals, kind="stable")
        y_sorted = df[tgt].to_numpy(dtype=np.float64)[order]
        X_sorted = (
            np.column_stack([df[col].to_numpy(dtype=np.float64)[order] for col in context_cols])
            if context_cols
            else np.zeros((len(y_sorted), 0), dtype=np.float64)
        )

        # Canonical ridge residual from unmodified monolith
        residual = ulog._tg_ridge_residual(y_sorted, X_sorted)
        yc = y_sorted - float(np.mean(y_sorted))
        ss_tot = float(np.dot(yc, yc))
        ss_res = float(np.dot(residual, residual))
        r2_ctx = (1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else float("nan")

        seed_eval = deterministic_seed(
            int(task["seed"]),
            task["system_id"],
            task["subset_id"],
            ctrl,
            tgt,
        )

        t0 = time.time()
        hv = orch.analyze(
            residual,
            n_surrogates=int(task["n_surrogates_tg29"]),
            surrogate_mode="iaaft",
            seed=seed_eval,
        )
        t1 = time.time()
        sig4 = tg4_contextual_signature_fast(
            ulog,
            residual,
            n_permutations=int(task["n_perm_tg4"]),
            block=TG4_BLOCK_SIZE,
            seed=seed_eval,
        )
        t2 = time.time()

        p_perm_en = (
            hv.results["PermutationEntropy"].p_vs_null
            if "PermutationEntropy" in hv.results
            else None
        )
        p_levina = (
            hv.results["LevinaBickel"].p_vs_null
            if "LevinaBickel" in hv.results
            else None
        )

        out_rows.append({
            "system_id": task["system_id"],
            "domain": task["domain"],
            "n_points": int(len(y_sorted)),
            "subset_id": task["subset_id"],
            "ablation_kind": task["ablation_kind"],
            "perturbed_flux": task["perturbed_flux"],
            "perturbed_flux_type": task["perturbed_flux_type"],
            "n_context": int(len(context_cols)),
            "control": ctrl,
            "control_type": task["control_type"],
            "target": tgt,
            "target_type": task["target_type"],
            "pair_category": f"{task['control_type']}->{task['target_type']}",
            "is_canonical_control": bool(ctrl == task["canonical_control"]),
            "r2_context": float(r2_ctx),
            "residual_std": float(np.std(residual)),
            # TG-29 (canonical 29-agent IAAFT)
            "verdict_tg29": str(hv.regime_signature),
            "tg29_d_sat": float(hv.d_sat),
            "tg29_d_crit": float(hv.d_crit),
            "tg29_d_div": float(hv.d_div),
            "tg29_d_null": float(hv.d_null_score),
            "tg29_tension_gap": float(hv.tension_gap),
            "tg29_p_maxT_global": float(hv.p_maxT_global) if hv.p_maxT_global is not None else float("nan"),
            "tg29_maxT_driver": str(hv.maxT_driver_agent or ""),
            "tg29_p_perm_en": float(p_perm_en) if p_perm_en is not None else float("nan"),
            "tg29_p_levina": float(p_levina) if p_levina is not None else float("nan"),
            # TG-4 (4-anchor block-permutation cross-audit)
            "verdict_tg4": str(sig4["verdict"]),
            "tg4_dsat": float(sig4["observed"]["dsat"]),
            "tg4_dcrit": float(sig4["observed"]["dcrit"]),
            "tg4_ddiv": float(sig4["observed"]["ddiv"]),
            "tg4_dnull": float(sig4["observed"]["dnull"]),
            "tg4_z_sat": float(sig4["zscores"]["dsat"]),
            "tg4_z_crit": float(sig4["zscores"]["dcrit"]),
            "tg4_z_div": float(sig4["zscores"]["ddiv"]),
            "tg4_z_null": float(sig4["zscores"]["dnull"]),
            "tg4_tension_gap": float(sig4["tension_gap"]),
            "seed_used": int(seed_eval),
            "runtime_tg29_s": round(t1 - t0, 3),
            "runtime_tg4_s": round(t2 - t1, 3),
        })
    return out_rows


# ---------------------------------------------------------------------------
# Derived Ablation Transition Builders (Remove-One & Add-One & Role Unlock)
# ---------------------------------------------------------------------------

def build_transition_tables(tg_df: pd.DataFrame, spec: SystemSpec) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Derive exact Remove-One, Add-One (context shift), and Add-One (new-role unlock) tables."""
    full_map = (
        tg_df[tg_df["subset_id"] == "FULL"]
        .set_index(["control", "target"])
        .to_dict(orient="index")
    )
    std_map = (
        tg_df[tg_df["subset_id"] == "STD_BASELINE"]
        .set_index(["control", "target"])
        .to_dict(orient="index")
    )

    # 1. Remove-One transitions: FULL -> REMOVE_<f> across all surviving (c, y) pairs
    remove_rows = []
    rem_df = tg_df[tg_df["ablation_kind"] == "remove_one_from_full"]
    for row in rem_df.itertuples(index=False):
        base = full_map[(row.control, row.target)]
        v29_b, v29_a = base["verdict_tg29"], row.verdict_tg29
        v4_b, v4_a = base["verdict_tg4"], row.verdict_tg4
        remove_rows.append({
            "system_id": spec.system_id,
            "domain": spec.domain,
            "removed_flux": row.perturbed_flux,
            "removed_flux_type": row.perturbed_flux_type,
            "control": row.control,
            "control_type": row.control_type,
            "target": row.target,
            "target_type": row.target_type,
            "pair_category": row.pair_category,
            "is_canonical_control": row.is_canonical_control,
            "verdict_tg29_full": v29_b,
            "verdict_tg29_removed": v29_a,
            "tg29_changed": bool(v29_b != v29_a),
            "tg29_transition": f"{v29_b}->{v29_a}",
            "delta_tg29_gap": float(row.tg29_tension_gap) - float(base["tg29_tension_gap"]),
            "delta_tg29_p_maxT": float(row.tg29_p_maxT_global) - float(base["tg29_p_maxT_global"]),
            "delta_r2_context": float(row.r2_context) - float(base["r2_context"]),
            "verdict_tg4_full": v4_b,
            "verdict_tg4_removed": v4_a,
            "tg4_changed": bool(v4_b != v4_a),
            "tg4_transition": f"{v4_b}->{v4_a}",
            "delta_tg4_gap": float(row.tg4_tension_gap) - float(base["tg4_tension_gap"]),
        })

    # 2. Add-One transitions: STD_BASELINE -> ADD_<u> AND STD_BASELINE -> FULL on standard pairs
    add_ctx_rows = []
    add_unlock_rows = []
    std_set = set(spec.standard_fluxes)
    add_df = tg_df[tg_df["ablation_kind"] == "add_one_uncommon"]
    for row in add_df.itertuples(index=False):
        u = row.perturbed_flux
        if row.control in std_set and row.target in std_set:
            base = std_map[(row.control, row.target)]
            v29_b, v29_a = base["verdict_tg29"], row.verdict_tg29
            v4_b, v4_a = base["verdict_tg4"], row.verdict_tg4
            add_ctx_rows.append({
                "system_id": spec.system_id,
                "domain": spec.domain,
                "added_flux": u,
                "added_scope": "single_uncommon",
                "control": row.control,
                "target": row.target,
                "is_canonical_control": row.is_canonical_control,
                "verdict_tg29_std": v29_b,
                "verdict_tg29_added": v29_a,
                "tg29_changed": bool(v29_b != v29_a),
                "tg29_transition": f"{v29_b}->{v29_a}",
                "delta_tg29_gap": float(row.tg29_tension_gap) - float(base["tg29_tension_gap"]),
                "delta_r2_context": float(row.r2_context) - float(base["r2_context"]),
                "verdict_tg4_std": v4_b,
                "verdict_tg4_added": v4_a,
                "tg4_changed": bool(v4_b != v4_a),
                "tg4_transition": f"{v4_b}->{v4_a}",
                "delta_tg4_gap": float(row.tg4_tension_gap) - float(base["tg4_tension_gap"]),
            })
        else:
            role_of_u = "control" if row.control == u else "target"
            add_unlock_rows.append({
                "system_id": spec.system_id,
                "domain": spec.domain,
                "added_flux": u,
                "role_of_added_flux": role_of_u,
                "control": row.control,
                "target": row.target,
                "r2_context": float(row.r2_context),
                "verdict_tg29": row.verdict_tg29,
                "tg29_tension_gap": float(row.tg29_tension_gap),
                "tg29_p_maxT_global": float(row.tg29_p_maxT_global),
                "verdict_tg4": row.verdict_tg4,
                "tg4_tension_gap": float(row.tg4_tension_gap),
            })

    # Also record STD_BASELINE -> FULL cumulative addition on all 20 standard pairs
    for (c, y), base in std_map.items():
        full_row = full_map[(c, y)]
        v29_b, v29_a = base["verdict_tg29"], full_row["verdict_tg29"]
        v4_b, v4_a = base["verdict_tg4"], full_row["verdict_tg4"]
        add_ctx_rows.append({
            "system_id": spec.system_id,
            "domain": spec.domain,
            "added_flux": "ALL_3_UNCOMMON",
            "added_scope": "all_uncommon_cumulative",
            "control": c,
            "target": y,
            "is_canonical_control": bool(c == spec.canonical_control),
            "verdict_tg29_std": v29_b,
            "verdict_tg29_added": v29_a,
            "tg29_changed": bool(v29_b != v29_a),
            "tg29_transition": f"{v29_b}->{v29_a}",
            "delta_tg29_gap": float(full_row["tg29_tension_gap"]) - float(base["tg29_tension_gap"]),
            "delta_r2_context": float(full_row["r2_context"]) - float(base["r2_context"]),
            "verdict_tg4_std": v4_b,
            "verdict_tg4_added": v4_a,
            "tg4_changed": bool(v4_b != v4_a),
            "tg4_transition": f"{v4_b}->{v4_a}",
            "delta_tg4_gap": float(full_row["tg4_tension_gap"]) - float(base["tg4_tension_gap"]),
        })

    return (
        pd.DataFrame(remove_rows),
        pd.DataFrame(add_ctx_rows),
        pd.DataFrame(add_unlock_rows),
    )


# ---------------------------------------------------------------------------
# System-Level Orchestrators (Checkpointed)
# ---------------------------------------------------------------------------

def run_layer_a_and_b_for_system(
    spec: SystemSpec,
    max_workers: int = 4,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Layer A (56 analyze pairs) and Layer B (87 multivariate ablation scans) for one system."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_PROCESSED_DIR / f"{spec.system_id}.csv"
    out_a = TABLES_DIR / f"{spec.system_id}_layerA_rotation.csv"
    out_b = TABLES_DIR / f"{spec.system_id}_layerB_mv_ablation.csv"

    std_set = set(spec.standard_fluxes)
    all_fluxes = list(spec.all_fluxes)

    if out_a.exists() and not force:
        df_a = pd.read_csv(out_a)
    else:
        tasks_a = []
        for ctrl, tgt in itertools.permutations(all_fluxes, 2):
            tasks_a.append({
                "system_id": spec.system_id,
                "domain": spec.domain,
                "csv_path": str(csv_path),
                "all_fluxes": all_fluxes,
                "canonical_control": spec.canonical_control,
                "theoretical_critical": spec.theoretical_critical,
                "control": ctrl,
                "control_type": "standard" if ctrl in std_set else "uncommon",
                "target": tgt,
                "target_type": "standard" if tgt in std_set else "uncommon",
                "seed": MASTER_SEED,
            })
        t0 = time.time()
        rows_a: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            futs = [pool.submit(_eval_layer_a_pair, t) for t in tasks_a]
            for fut in as_completed(futs):
                rows_a.append(fut.result())
        df_a = pd.DataFrame(rows_a).sort_values(["control", "target"]).reset_index(drop=True)
        df_a.to_csv(out_a, index=False)
        grades = df_a["grade"].value_counts().to_dict()
        print(
            f"[LAYER A] {spec.system_id:24s} | 56 pairs | grades={grades} | {time.time()-t0:.1f}s",
            flush=True,
        )

    if out_b.exists() and not force:
        df_b = pd.read_csv(out_b)
    else:
        subsets = build_ablation_subsets(spec)
        tasks_b = []
        for sub in subsets:
            sub_fluxes = list(sub["fluxes"])  # type: ignore[arg-type]
            for ctrl in sub_fluxes:
                tasks_b.append({
                    "system_id": spec.system_id,
                    "domain": spec.domain,
                    "csv_path": str(csv_path),
                    "subset_id": sub["subset_id"],
                    "ablation_kind": sub["ablation_kind"],
                    "perturbed_flux": sub["perturbed_flux"],
                    "perturbed_flux_type": sub["perturbed_flux_type"],
                    "subset_fluxes": sub_fluxes,
                    "canonical_control": spec.canonical_control,
                    "theoretical_critical": spec.theoretical_critical,
                    "control": ctrl,
                    "control_type": "standard" if ctrl in std_set else "uncommon",
                    "seed": MASTER_SEED,
                })
        t0 = time.time()
        rows_b: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            futs = [pool.submit(_eval_layer_b_mv, t) for t in tasks_b]
            for fut in as_completed(futs):
                rows_b.append(fut.result())
        df_b = pd.DataFrame(rows_b).sort_values(["subset_id", "control"]).reset_index(drop=True)
        df_b.to_csv(out_b, index=False)
        verdicts = df_b["mv_verdict"].value_counts().to_dict()
        print(
            f"[LAYER B] {spec.system_id:24s} | {len(df_b)} mv states | verdicts={verdicts} | {time.time()-t0:.1f}s",
            flush=True,
        )

    return df_a, df_b


def run_layer_c_for_system(
    spec: SystemSpec,
    max_workers: int = 4,
    n_surrogates_tg29: int = N_SURROGATES_TG29,
    n_perm_tg4: int = N_PERMUTATIONS_TG4,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Layer C (502 contextual tension grammar states + Remove/Add transition tables)."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_PROCESSED_DIR / f"{spec.system_id}.csv"
    out_c = TABLES_DIR / f"{spec.system_id}_layerC_contextual_grammar.csv"
    out_rem = TABLES_DIR / f"{spec.system_id}_ablation_remove_transitions.csv"
    out_add_ctx = TABLES_DIR / f"{spec.system_id}_ablation_add_context_transitions.csv"
    out_add_unl = TABLES_DIR / f"{spec.system_id}_ablation_add_role_unlocks.csv"

    std_set = set(spec.standard_fluxes)
    if out_c.exists() and not force:
        df_c = pd.read_csv(out_c)
    else:
        subsets = build_ablation_subsets(spec)
        tasks_c: List[Dict[str, Any]] = []
        for sub in subsets:
            sub_fluxes = list(sub["fluxes"])  # type: ignore[arg-type]
            for ctrl, tgt in itertools.permutations(sub_fluxes, 2):
                ctx_cols = [c for c in sub_fluxes if c != ctrl and c != tgt]
                tasks_c.append({
                    "system_id": spec.system_id,
                    "domain": spec.domain,
                    "csv_path": str(csv_path),
                    "subset_id": sub["subset_id"],
                    "ablation_kind": sub["ablation_kind"],
                    "perturbed_flux": sub["perturbed_flux"],
                    "perturbed_flux_type": sub["perturbed_flux_type"],
                    "canonical_control": spec.canonical_control,
                    "control": ctrl,
                    "control_type": "standard" if ctrl in std_set else "uncommon",
                    "target": tgt,
                    "target_type": "standard" if tgt in std_set else "uncommon",
                    "context_cols": ctx_cols,
                    "seed": MASTER_SEED,
                    "n_surrogates_tg29": int(n_surrogates_tg29),
                    "n_perm_tg4": int(n_perm_tg4),
                })

        # Partition tasks into balanced chunks to amortize CSV loads and IPC overhead
        chunk_size = max(1, math.ceil(len(tasks_c) / (max_workers * 8)))
        chunks = [tasks_c[i:i + chunk_size] for i in range(0, len(tasks_c), chunk_size)]

        t0 = time.time()
        rows_c: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            futs = [pool.submit(_eval_layer_c_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                rows_c.extend(fut.result())

        df_c = pd.DataFrame(rows_c).sort_values(["subset_id", "control", "target"]).reset_index(drop=True)
        df_c.to_csv(out_c, index=False)
        full_v = df_c[df_c["subset_id"] == "FULL"]["verdict_tg29"].value_counts().to_dict()
        print(
            f"[LAYER C] {spec.system_id:24s} | {len(df_c)} states | FULL_TG29={full_v} | {time.time()-t0:.1f}s",
            flush=True,
        )

    df_rem, df_add_ctx, df_add_unl = build_transition_tables(df_c, spec)
    df_rem.to_csv(out_rem, index=False)
    df_add_ctx.to_csv(out_add_ctx, index=False)
    df_add_unl.to_csv(out_add_unl, index=False)
    return df_c, df_rem, df_add_ctx, df_add_unl
