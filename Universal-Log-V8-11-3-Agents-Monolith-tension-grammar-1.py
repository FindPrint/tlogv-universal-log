#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UNIVERSAL_LOG v8.11.3 - Holographic Falsification & Symmetry Consolidation monolith.

Upgraded from v8.11.2: strictly monotone sensitivity transform (zero clip plateaus), multi-SNR
(10/20/30 dB) + per-repetition export, zero-safe abs_rel_delta, H2a/H2b exact-marginal benchmarks,
S_reorg adaptive + common pair support with explicit insufficient_null_resolution status & 4 noise
tests on trajectories, and symmetric tau_strategies orchestration for MC & sliding windows in P2.
Run:  python UNIVERSAL_LOG_v8.11.3_agents_monolith.py --self-test
      python UNIVERSAL_LOG_v8.11.3_agents_monolith.py --demo step
      python UNIVERSAL_LOG_v8.11.3_agents_monolith.py --input data.csv --control X --target Y

Source module SHA-256 (provenance):
  config         a9cd82cfd89dfb967a7b969c7ba824473565ca172374e5934edb5850cae57319  (108 lines)
  data           71fbbff9770b72d7c05c456e20f85aa9e0c5faef192e258b8426a2838b713267  (227 lines)
  stats          9ce94324b6df62420ce95cc22a616cfc923d464aa0446bca8c01441ff36e1329  (139 lines)
  detection      3e7838b10777027b6846524c4bca9efd7bed57732a033917fd82a12819013fdb  (1383 lines)
  estimators     431e6e429b932cbc36dee57f33065359f0070f24088f199affad277e1251d430  (984 lines)
  diagnostics    147b7dc2bb340319f3c414e11fb2c98d417808973b352923dbae8629b6575430  (342 lines)
  falsification  60f1d6c9c0804a785c59981e9ea4623897ceb773d78feb948b447fa9256f5e05  (1647 lines)
  levels         3a2a84cc75154ba816ce988c2826b2485dfb5ffdc6a8a4d514203d479f492fcf  (647 lines)
  report_html    09206536c973107a45d729358d914435b1482cbcb75e28a9db7db3d4cd33c2f4  (842 lines)
  prediction     bf3893831bd7ba69d6d786465913f1e764e5451d64991a857cd3fec0baa31c6e  (298 lines)
  pipeline       70f6cc6517bd1ce4435b7756c5e4375b1c4edb2de7d4d5ed1412feb1bbfc2f9b  (972 lines)
  regression     9571862745a8b28bd4c6b545701ddf1546e8313af6dabad5bbe8809ff090fe16  (297 lines)
  cli            a1d89cb45d7d7dffc4b79dedb31582306ed5dea2f2ccb32ff451a7435bec8d39  (182 lines)
"""
from __future__ import annotations

# ==============================================================================
# MODULE: config.py  (sha256 a9cd82cfd89dfb967a7b969c7ba824473565ca172374e5934edb5850cae57319)
# ==============================================================================
"""Configuration and constants for UNIVERSAL_LOG.

v7 Design Principles (unchanged):
- P1: No domain names or domain-specific heuristics in code.
- P2: No hand-tuned weights (inverse-variance stability weighting, or equal weights).
- P3: No semantic direction from column names (direction = empirical Cohen's d sign).
- P4: No harmonic prior (uniform MC + permutation; harmonic ablation is comparative only).
- P5: Falsification first (permutation, white noise, surrogate, split-half, walk-forward).
- P6: Effect size + 95% CI + p-value, never a bare score alone.
- P7: Full reproducibility (seed, manifest, input/code SHA-256 hashes).
- P8: T_log = permutation-calibrated complexity diagnostic, never a proof.
"""


import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

VERSION = "v8.11.3-universal-agents"
VERSION_MASTER = "v8.11.3-universal-agents-holographic-falsification"
RANDOM_SEED = 42

# Mathematical constants retained solely for optional harmonic ablation tests (P4).
PHI = (1.0 + 5.0 ** 0.5) / 2.0
PI = math.pi
E = math.e
SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)

MODE_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "n_bootstrap": 100,
        "n_permutations": 200,
        "n_mc_paths": 100,
        "window_sizes": [50, 80],
        "n_scan_permutations": 200,
    },
    "robust": {
        "n_bootstrap": 300,
        "n_permutations": 500,
        "n_mc_paths": 200,
        "window_sizes": [50, 80, 120],
        "n_scan_permutations": 500,
    },
    "full": {
        "n_bootstrap": 1000,
        "n_permutations": 1000,
        "n_mc_paths": 400,
        "window_sizes": [50, 80, 120, 180, 220],
        "n_scan_permutations": 1000,
    },
}


@dataclass
class UniversalConfig:
    """Centralized configuration for UNIVERSAL_LOG analyses."""

    seed: int = 42
    mode: str = "fast"
    horizons: List[int] = field(default_factory=lambda: list(range(1, 13)))
    n_bootstrap: int = 200
    n_permutations: int = 500
    n_mc_paths: int = 200
    window_sizes: List[int] = field(default_factory=lambda: [50, 80, 120])
    min_group: int = 4
    min_length: int = 50
    harmonic_ablation: bool = False
    harmonic_prob: float = 0.45
    use_relative_windows: bool = True
    n_scan_permutations: int = 200
    n_scan_refined_permutations: int = 2000
    min_analyses_for_prediction: int = 5
    run_complexity_diagnostics: bool = False  # Exploratory 29 estimators + L5/L7 sliding interactions
    run_estimator_validation: bool = False
    tau_strategy: str = "fixed"  # "fixed" (tau=1), "acf", or "ami"
    mc_integral_max_paths: int = 50
    run_multi_regime: bool = True  # Calibrated falsified multi-regime segmentation (v7.7.0)
    multi_regime_max_breaks: int = 4
    detection_mode: str = "auto"  # "auto" (mean / detrended_jump / slope / vol) or "mean"
    grade_rules: Dict[str, Any] = field(
        default_factory=lambda: {
            "min_cohen_d": 0.5,
            "max_p_perm": 0.05,
            "min_stability": 0.60,
            "min_walkforward_f1": 0.50,
        }
    )
    output_dir: str = "./results_v7"
    verbose: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_mode(cls, mode: str = "fast", **overrides: Any) -> "UniversalConfig":
        """Create a UniversalConfig pre-populated with MODE_PRESETS[mode] plus overrides."""
        params: Dict[str, Any] = dict(MODE_PRESETS.get(mode, {}))
        params.update(overrides)
        params["mode"] = mode
        return cls(**params)


def log_message(cfg: UniversalConfig, msg: str) -> None:
    """Print log line when verbose mode is enabled."""
    if cfg.verbose:
        print(msg, flush=True)

# ==============================================================================
# MODULE: data.py  (sha256 71fbbff9770b72d7c05c456e20f85aa9e0c5faef192e258b8426a2838b713267)
# ==============================================================================
"""Data loading, validation, numeric guards, and synthetic demo generators."""


import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _canonical_values_hash(control: np.ndarray, target: np.ndarray) -> str:
    """Deterministic SHA-256 over canonical little-endian IEEE-754 float64 (control, target).

    Independent of column names, CSV header lines, line endings, or container type
    (CSV vs Parquet vs DataFrame), normalizing -0.0 to +0.0.
    """
    c = np.ascontiguousarray(np.asarray(control, dtype=np.float64) + 0.0, dtype="<f8")
    y = np.ascontiguousarray(np.asarray(target, dtype=np.float64) + 0.0, dtype="<f8")
    h = hashlib.sha256()
    h.update(len(c).to_bytes(8, "little"))
    h.update(c.tobytes())
    h.update(y.tobytes())
    return h.hexdigest()


def _safe_float(x: Any, default: float = float("nan")) -> float:
    """Convert a scalar to float, returning default if non-finite or unconvertible."""
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _finite(arr: Any) -> np.ndarray:
    """Return a 1D float64 NumPy array containing only finite elements."""
    a = np.asarray(arr, dtype=float).ravel()
    return a[np.isfinite(a)]


@dataclass
class UniversalDataset:
    """Domain-agnostic container for ordered control, target, and auxiliary fluxes."""

    control: np.ndarray
    control_name: str
    target: np.ndarray
    target_name: str
    fluxes: Dict[str, np.ndarray]
    flux_names: List[str]
    n: int
    control_monotone: bool
    source_hash: str = ""
    values_hash: str = ""
    source_name: str = ""
    dropped_rows: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    control_original: Optional[np.ndarray] = None
    target_original: Optional[np.ndarray] = None
    fluxes_original: Dict[str, np.ndarray] = field(default_factory=dict)
    row_ids_sorted: Optional[np.ndarray] = None
    inverse_permutation: Optional[np.ndarray] = None
    dropped_row_ids: Optional[np.ndarray] = None
    n_input_rows: int = 0


def load_universal_dataset(
    df: pd.DataFrame,
    control: Optional[Any] = None,
    target: Optional[Any] = None,
    fluxes: Optional[Sequence[Any]] = None,
    source_name: str = "dataframe",
    source_hash: str = "",
) -> UniversalDataset:
    """Infer control, target, and auxiliary fluxes with zero domain priors.

    - Control: explicitly provided, else first strictly monotonic numeric column,
      else synthetic row index ``__index__`` (if >= 2 numeric columns exist or
      if target is explicitly provided with >= 1 numeric column).
    - Target: explicitly provided, else first numeric column != control.
    - Fluxes: all numeric columns != control (normalized-name match excluded).
    - Rows with NaN/Inf in control or target are dropped explicitly and logged,
      never silently imputed.
    """
    if df is None or len(df) == 0:
        raise ValueError("Input DataFrame is empty.")

    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if control is None and target is None and len(numeric) < 2:
        raise ValueError(f"At least 2 numeric columns are required, found {numeric}.")
    if len(numeric) < 1:
        raise ValueError("At least 1 numeric column is required.")

    if control is not None and control not in df.columns:
        raise ValueError(f"Control column '{control}' not found. Available: {list(df.columns)}")
    if target is not None and target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available: {list(df.columns)}")

    control_name = control
    control_source = "explicit" if control is not None else "synthetic_index"
    if control_name is None:
        # Never infer an explicitly requested target column as its own control axis.
        control_candidates = [c for c in numeric if target is None or c != target]
        mono = [
            c
            for c in control_candidates
            if len(_finite(df[c].values)) >= 2
            and bool(np.all(np.diff(_finite(df[c].values)) > 0))
        ]
        if mono:
            control_name = mono[0]
            control_source = "inferred_monotone_column"

    if control_name is None:
        control_name = "__index__"
        control_values = np.arange(len(df), dtype=float)
    else:
        control_values = pd.to_numeric(df[control_name], errors="coerce").to_numpy(dtype=float)

    if target is not None:
        target_name = target
    else:
        target_name = next((c for c in numeric if c != control_name), numeric[0])

    if str(control_name) == str(target_name):
        raise ValueError(f"Control '{control_name}' cannot simultaneously be the target.")
    if target_name in df.columns:
        target_values = pd.to_numeric(df[target_name], errors="coerce").to_numpy(dtype=float)
    else:
        target_values = control_values.copy()

    def _norm(s: Any) -> str:
        return "".join(ch for ch in str(s).lower() if ch.isalnum())

    ctrl_norm = _norm(control_name)
    if fluxes is None:
        flux_names = [c for c in numeric if _norm(c) != ctrl_norm]
    else:
        flux_names = [c for c in fluxes if c in df.columns and _norm(c) != ctrl_norm]

    n_input_rows = int(len(df))
    order = np.argsort(control_values, kind="stable")
    c_sorted = control_values[order]
    y_sorted = target_values[order]
    mask = np.isfinite(c_sorted) & np.isfinite(y_sorted)
    n_drop = int((~mask).sum())
    if n_drop:
        print(
            f"[DATA] Dropped {n_drop}/{n_input_rows} rows with non-finite control/target. "
            "No silent imputation performed.",
            flush=True,
        )

    c_sorted = c_sorted[mask]
    y_sorted = y_sorted[mask]
    row_ids_sorted = order[mask].astype(np.int64)
    dropped_row_ids = order[~mask].astype(np.int64)
    inverse_permutation = np.argsort(row_ids_sorted, kind="stable")
    c_original = control_values[row_ids_sorted][inverse_permutation]
    y_original = target_values[row_ids_sorted][inverse_permutation]
    assert np.array_equal(c_sorted[inverse_permutation], c_original)
    assert np.array_equal(y_sorted[inverse_permutation], y_original)
    dx = np.diff(c_sorted) if len(c_sorted) >= 2 else np.array([], dtype=float)
    control_monotone = bool(len(dx) >= 1 and np.all(dx > 0))
    if control_monotone:
        dx_mean = float(np.mean(dx))
        dt_cv = float(np.std(dx) / abs(dx_mean)) if abs(dx_mean) > 0.0 else 0.0
        dt_min = float(np.min(dx))
        dt_max = float(np.max(dx))
        dt_ratio = float(dt_max / dt_min) if dt_min > 0.0 else float("inf")
        axis_regularity = "regular" if (dt_cv <= 0.05 and dt_ratio <= 1.25) else "irregular"
        dt_median = float(np.median(dx))
    else:
        dt_cv = float("nan")
        dt_ratio = float("nan")
        dt_median = float("nan")
        axis_regularity = "non_monotone" if len(c_sorted) >= 2 else "insufficient"

    fluxes_dict: Dict[str, np.ndarray] = {}
    fluxes_original_dict: Dict[str, np.ndarray] = {}
    for name in flux_names:
        arr = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        kept_sorted = arr[order][mask]
        fluxes_dict[str(name)] = kept_sorted
        fluxes_original_dict[str(name)] = kept_sorted[inverse_permutation]

    if str(target_name) not in fluxes_dict and target_name in df.columns:
        fluxes_dict[str(target_name)] = y_sorted
        fluxes_original_dict[str(target_name)] = y_original

    return UniversalDataset(
        control=c_sorted,
        control_name=str(control_name),
        target=y_sorted,
        target_name=str(target_name),
        fluxes=fluxes_dict,
        flux_names=list(fluxes_dict.keys()),
        n=int(len(c_sorted)),
        control_monotone=control_monotone,
        source_hash=source_hash,
        values_hash=_canonical_values_hash(c_sorted, y_sorted),
        source_name=source_name,
        dropped_rows=n_drop,
        metadata={
            "control_inferred": bool(control is None),
            "control_source": control_source,
            "axis_regularity": axis_regularity,
            "dt_median": dt_median,
            "dt_cv": dt_cv,
            "dt_max_min_ratio": dt_ratio,
            "slope_units": f"per_unit_{control_name}",
            "control_monotonicity_original": (
                "insufficient_data" if len(control_values[np.isfinite(control_values)]) < 2 else (
                    "increasing" if np.all(np.diff(control_values[np.isfinite(control_values)]) > 0) else (
                        "decreasing" if np.all(np.diff(control_values[np.isfinite(control_values)]) < 0) else (
                            "constant" if np.all(np.diff(control_values[np.isfinite(control_values)]) == 0) else "non_monotone"
                        )
                    )
                )
            ),
            "control_monotonicity_sorted": (
                "insufficient_data" if len(c_sorted) < 2 else (
                    "increasing" if np.all(np.diff(c_sorted) > 0) else (
                        "decreasing" if np.all(np.diff(c_sorted) < 0) else (
                            "constant" if np.all(np.diff(c_sorted) == 0) else "non_monotone"
                        )
                    )
                )
            ),
            "original_order_preserved": True,
            "original_order_arrays_present": True,
            "sort_applied": bool(not np.all(order == np.arange(len(order)))),
            "sort_is_reversible": True,
            "analysis_order": "sorted",
            "zeros_preserved": True,
        },
        control_original=c_original,
        target_original=y_original,
        fluxes_original=fluxes_original_dict,
        row_ids_sorted=row_ids_sorted,
        inverse_permutation=inverse_permutation,
        dropped_row_ids=dropped_row_ids,
        n_input_rows=n_input_rows,
    )


def demo_dataset(kind: str = "logistic", n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate a domain-agnostic synthetic dataset ('step', 'logistic', or 'null')."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 100.0, n)
    if kind == "step":
        y = np.where(x < 50.0, 0.0, 1.0) + rng.normal(0.0, 0.15, n)
    elif kind == "null":
        y = rng.normal(0.0, 1.0, n)
    else:  # logistic
        y = 1.0 / (1.0 + np.exp(-(x - 50.0) / 5.0)) + rng.normal(0.0, 0.08, n)

    return pd.DataFrame(
        {
            "axis": x,
            "observable": y,
            "observable_noisy": y + rng.normal(0.0, 0.1, n),
            "pure_noise": rng.normal(0.0, 1.0, n),
        }
    )


def generate_example_csv(kind: str, path: str | Path, n: int = 300, seed: int = 42) -> Path:
    """Write a synthetic demo CSV to disk and return its Path."""
    df = demo_dataset(kind=kind, n=n, seed=seed)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path

# ==============================================================================
# MODULE: stats.py  (sha256 9ce94324b6df62420ce95cc22a616cfc923d464aa0446bca8c01441ff36e1329)
# ==============================================================================
"""Core statistical utilities: Cohen's d, bootstrap CI, permutation tests, and stability weights."""


import math
from typing import Any, Tuple

import numpy as np



def cohen_d(a: Any, b: Any) -> float:
    """Compute standardized effect size (mean(b) - mean(a)) / pooled_std.

    Positive values indicate group ``b`` has a higher mean than group ``a``.
    Returns NaN if either group has fewer than 2 finite observations or if pooled
    standard deviation is non-finite. Returns 0.0 when both groups are constant
    with identical means.
    """
    a_fin = _finite(a)
    b_fin = _finite(b)
    if len(a_fin) < 2 or len(b_fin) < 2:
        return float("nan")

    ma = float(np.mean(a_fin))
    mb = float(np.mean(b_fin))
    va = float(np.var(a_fin, ddof=1))
    vb = float(np.var(b_fin, ddof=1))
    denom = max(len(a_fin) + len(b_fin) - 2, 1)
    pooled = math.sqrt(((len(a_fin) - 1) * va + (len(b_fin) - 1) * vb) / denom)
    if pooled == 0.0 or not math.isfinite(pooled):
        return 0.0 if ma == mb else float("nan")
    return (mb - ma) / pooled


def bootstrap_ci_cohen_d(
    a: Any,
    b: Any,
    n_boot: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Compute Cohen's d and its percentile bootstrap confidence interval."""
    d = cohen_d(a, b)
    if not math.isfinite(d):
        return d, float("nan"), float("nan")

    a_fin = _finite(a)
    b_fin = _finite(b)
    rng = np.random.default_rng(seed)
    na, nb = len(a_fin), len(b_fin)
    n_b = int(n_boot)

    # Vectorized bootstrap resampling
    idx_a = rng.integers(0, na, size=(n_b, na))
    idx_b = rng.integers(0, nb, size=(n_b, nb))
    samp_a = a_fin[idx_a]
    samp_b = b_fin[idx_b]

    ma = np.mean(samp_a, axis=1)
    mb = np.mean(samp_b, axis=1)
    va = np.var(samp_a, axis=1, ddof=1)
    vb = np.var(samp_b, axis=1, ddof=1)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        boots = np.where(pooled > 0.0, (mb - ma) / pooled, np.where(ma == mb, 0.0, np.nan))

    boots = boots[np.isfinite(boots)]
    if len(boots) < 10:
        return float(d), float("nan"), float("nan")

    lo, hi = np.percentile(boots, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(d), float(lo), float(hi)


def permutation_p_value(a: Any, b: Any, n_perm: int = 500, seed: int = 42) -> float:
    """Compute exact two-sided Monte Carlo permutation p-value for Cohen's d."""
    d_obs = cohen_d(a, b)
    if not math.isfinite(d_obs):
        return float("nan")

    a_fin = _finite(a)
    b_fin = _finite(b)
    pooled = np.concatenate([a_fin, b_fin])
    na = len(a_fin)
    nb = len(b_fin)
    n_tot = na + nb
    rng = np.random.default_rng(seed)
    n_p = int(n_perm)
    denom_df = max(n_tot - 2, 1)

    pooled_c = pooled - float(np.mean(pooled))
    total_sum = float(np.sum(pooled_c))
    total_sum2 = float(np.sum(pooled_c * pooled_c))
    abs_obs = abs(d_obs)

    count = 0
    done = 0
    chunk_size = 256
    while done < n_p:
        cur = min(chunk_size, n_p - done)
        perms = rng.permuted(np.broadcast_to(pooled_c, (cur, n_tot)), axis=1)
        pa = perms[:, :na]
        sa = np.sum(pa, axis=1)
        s2a = np.sum(pa * pa, axis=1)
        sb = total_sum - sa
        s2b = total_sum2 - s2a
        ma = sa / na
        mb = sb / nb
        va = np.maximum(0.0, (s2a - sa * ma) / max(na - 1, 1))
        vb = np.maximum(0.0, (s2b - sb * mb) / max(nb - 1, 1))
        sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / denom_df)
        with np.errstate(divide="ignore", invalid="ignore"):
            dp = np.where((sp > 0.0) & np.isfinite(sp), (mb - ma) / sp, np.where(ma == mb, 0.0, np.nan))
        count += int(np.sum(np.isfinite(dp) & (np.abs(dp) >= abs_obs)))
        done += cur

    return float((count + 1) / (n_p + 1))


def stability_weight(values: Any) -> float:
    """Inverse-CV stability weight: 1 / (1 + CV).

    Returns 0.0 for empty inputs and 1.0 when fewer than 2 finite values exist
    (callers needing genuine multi-point stability should check sample count).
    """
    v = _finite(values)
    if len(v) == 0:
        return 0.0
    if len(v) < 2:
        return 1.0
    sd = float(np.std(v))
    m = abs(float(np.mean(v)))
    if m == 0.0:
        return 0.5
    return float(1.0 / (1.0 + sd / m))

# ==============================================================================
# MODULE: detection.py  (sha256 3e7838b10777027b6846524c4bca9efd7bed57732a033917fd82a12819013fdb)
# ==============================================================================
"""Threshold scanning, multi-channel structural break detection, and F1/F2 cascade."""


import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np



def _gaussian_smooth_finite(y: Any, sigma: float = 2.0, truncate: float = 4.0) -> np.ndarray:
    """Apply 1D Gaussian smoothing independently across contiguous finite blocks."""
    a = np.asarray(y, dtype=float)
    out = np.full(a.shape, np.nan, dtype=float)
    good = np.isfinite(a)
    if int(np.sum(good)) == 0:
        return out

    ids = np.flatnonzero(good)
    cuts = np.where(np.diff(ids) > 1)[0] + 1
    for block in np.split(ids, cuts):
        vals = a[block]
        if len(vals) == 1:
            out[block] = vals
            continue
        radius = max(1, int(truncate * float(sigma)))
        grid = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-0.5 * (grid / float(sigma)) ** 2)
        kernel /= np.sum(kernel)
        pad = np.pad(vals, (radius, radius), mode="reflect")
        out[block] = np.convolve(pad, kernel, mode="valid")
    return out


def _f1_f2(y: Any, p_coord: Any = None, gaussian_sigma: float = 2.0) -> Dict[str, Any]:
    """Compute first and second derivatives (F1, F2) of smoothed target wrt control."""
    a = np.asarray(y, dtype=float)
    x = np.arange(len(a), dtype=float) if p_coord is None else np.asarray(p_coord, dtype=float)
    if len(x) != len(a):
        raise ValueError("p_coord and y must have the same length.")

    smooth = _gaussian_smooth_finite(a, sigma=gaussian_sigma)
    f1 = np.full(a.shape, np.nan, dtype=float)
    f2 = np.full(a.shape, np.nan, dtype=float)
    good = np.isfinite(smooth) & np.isfinite(x)
    ids = np.flatnonzero(good)
    cuts = np.where(np.diff(ids) > 1)[0] + 1 if len(ids) else []
    blocks = np.split(ids, cuts) if len(ids) else []

    for block in blocks:
        if len(block) < 2:
            continue
        xb = x[block]
        if np.any(np.diff(xb) <= 0.0):
            continue
        f1b = np.gradient(smooth[block], xb, edge_order=1)
        f1[block] = f1b
        if len(block) >= 3:
            f2[block] = np.gradient(f1b, xb, edge_order=1)

    fin1 = f1[np.isfinite(f1)]
    fin2 = f2[np.isfinite(f2)]
    return {
        "status": "ok" if len(fin1) >= 2 else "insufficient_data",
        "gaussian_sigma": float(gaussian_sigma),
        "smoothing": "Gaussian, finite contiguous blocks only",
        "f1_definition": "gradient(y_smooth, p_coord)",
        "f2_definition": "gradient(F1, p_coord)",
        "f1": f1.tolist(),
        "f2": f2.tolist(),
        "f1_mean": float(np.mean(fin1)) if len(fin1) else float("nan"),
        "f1_std": float(np.std(fin1)) if len(fin1) else float("nan"),
        "f2_mean": float(np.mean(fin2)) if len(fin2) else float("nan"),
        "f2_std": float(np.std(fin2)) if len(fin2) else float("nan"),
        "n_finite_f1": int(len(fin1)),
        "n_finite_f2": int(len(fin2)),
    }


def _sliding_cohen_d_vec(target: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """O(n) prefix-sum vectorized sliding-window Cohen's d for centered finite array."""
    n = len(target)
    if n < 2 * w + 1 or w < 2:
        return np.array([], dtype=int), np.array([], dtype=float)

    xc = target - float(np.mean(target))
    cs1 = np.concatenate(([0.0], np.cumsum(xc, dtype=float)))
    cs2 = np.concatenate(([0.0], np.cumsum(xc * xc, dtype=float)))

    idx = np.arange(w, n - w, dtype=int)
    s_pre = cs1[idx] - cs1[idx - w]
    s_post = cs1[idx + w] - cs1[idx]
    s2_pre = cs2[idx] - cs2[idx - w]
    s2_post = cs2[idx + w] - cs2[idx]

    m_pre = s_pre / w
    m_post = s_post / w
    v_pre = np.maximum(0.0, (s2_pre - s_pre * m_pre) / (w - 1))
    v_post = np.maximum(0.0, (s2_post - s_post * m_post) / (w - 1))
    pooled = np.sqrt(0.5 * (v_pre + v_post))

    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(
            (pooled > 0.0) & np.isfinite(pooled),
            (m_post - m_pre) / pooled,
            np.where(m_pre == m_post, 0.0, np.nan),
        )
    return idx, d


def _sliding_cohen_d_batch(Y: np.ndarray, w: int) -> np.ndarray:
    """O(B*n) prefix-sum batched max |Cohen's d| across B finite rows of length n."""
    arr = np.asarray(Y, dtype=float)
    b_cnt, n = arr.shape
    if n < 2 * w + 1 or w < 2 or b_cnt == 0:
        return np.full(b_cnt, np.nan, dtype=float)

    xc = arr - np.mean(arr, axis=1, keepdims=True)
    cs1 = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(xc, axis=1, out=cs1[:, 1:])
    cs2 = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(xc * xc, axis=1, out=cs2[:, 1:])

    idx = np.arange(w, n - w, dtype=int)
    s_pre = cs1[:, idx] - cs1[:, idx - w]
    s_post = cs1[:, idx + w] - cs1[:, idx]
    s2_pre = cs2[:, idx] - cs2[:, idx - w]
    s2_post = cs2[:, idx + w] - cs2[:, idx]

    m_pre = s_pre / w
    m_post = s_post / w
    v_pre = np.maximum(0.0, (s2_pre - s_pre * m_pre) / (w - 1))
    v_post = np.maximum(0.0, (s2_post - s_post * m_post) / (w - 1))
    pooled = np.sqrt(0.5 * (v_pre + v_post))

    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(
            (pooled > 0.0) & np.isfinite(pooled),
            (m_post - m_pre) / pooled,
            np.where(m_pre == m_post, 0.0, np.nan),
        )
        abs_d = np.abs(d)
        all_nan = np.all(~np.isfinite(abs_d), axis=1)
        safe = np.where(np.isfinite(abs_d), abs_d, -1.0)
        out = np.max(safe, axis=1)
        out = np.where(all_nan, np.nan, out)
    return out


def _normalized_control_axis(n: int, control: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Return affine-standardized physical control coordinates u = (x - mean) / scale and scale."""
    if control is None:
        x = np.arange(n, dtype=float)
    else:
        x = np.asarray(control, dtype=float)
        if len(x) != n or not np.all(np.isfinite(x)) or float(np.ptp(x)) <= 0.0:
            x = np.arange(n, dtype=float)
    xm = float(np.mean(x))
    scale = float(np.std(x))
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return (x - xm) / scale, scale


def _local_linear_stats_vec(
    target: np.ndarray,
    w: int,
    control: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(n) prefix-sum sliding local-linear discontinuity (d_jump) and slope change (t_slope) on physical x."""
    n = len(target)
    if n < 2 * w + 1 or w < 4:
        empty_i = np.array([], dtype=int)
        empty_f = np.array([], dtype=float)
        return empty_i, empty_f, empty_f

    u, _ = _normalized_control_axis(n, control)
    yc = np.asarray(target, dtype=float)
    yc = yc - float(np.mean(yc))

    cs_u = np.concatenate(([0.0], np.cumsum(u, dtype=float)))
    cs_u2 = np.concatenate(([0.0], np.cumsum(u * u, dtype=float)))
    cs_y = np.concatenate(([0.0], np.cumsum(yc, dtype=float)))
    cs_y2 = np.concatenate(([0.0], np.cumsum(yc * yc, dtype=float)))
    cs_uy = np.concatenate(([0.0], np.cumsum(u * yc, dtype=float)))

    k = np.arange(0, n - w + 1, dtype=int)
    su = cs_u[k + w] - cs_u[k]
    su2 = cs_u2[k + w] - cs_u2[k]
    sy = cs_y[k + w] - cs_y[k]
    sy2 = cs_y2[k + w] - cs_y2[k]
    suy_raw = cs_uy[k + w] - cs_uy[k]

    um = su / w
    ym = sy / w
    s_uu = np.maximum(0.0, su2 - su * um)
    s_yy = np.maximum(0.0, sy2 - sy * ym)
    s_uy = suy_raw - su * ym

    valid_u = s_uu > 1e-18
    safe_suu = np.where(valid_u, s_uu, 1.0)
    b = np.where(valid_u, s_uy / safe_suu, 0.0)
    a = ym - b * um
    sse = np.maximum(0.0, s_yy - b * s_uy)

    idx = np.arange(w, n - w, dtype=int)
    il = idx - w
    ir = idx
    s2_pool = (sse[il] + sse[ir]) / max(2 * w - 4, 1)
    sd = np.sqrt(np.maximum(s2_pool, 1e-18))

    # Extrapolated discontinuity evaluated at physical boundary coordinate u[idx]
    u_cut = u[idx]
    jump = (a[ir] + b[ir] * u_cut) - (a[il] + b[il] * u_cut)
    d_jump = jump / sd

    both_valid = valid_u[il] & valid_u[ir]
    inv_sum = np.where(both_valid, (1.0 / safe_suu[il]) + (1.0 / safe_suu[ir]), np.inf)
    se_slope = sd * np.sqrt(np.maximum(inv_sum, 1e-18))
    t_slope = np.where(both_valid, (b[ir] - b[il]) / np.maximum(se_slope, 1e-18), 0.0)
    return idx, d_jump, t_slope


def _local_linear_stats_batch(
    Y: np.ndarray,
    w: int,
    stat: str = "jump",
    control: Optional[np.ndarray] = None,
) -> np.ndarray:
    """O(B*n) prefix-sum batched max |d_jump| or max |t_slope| across B finite rows on physical x."""
    arr = np.asarray(Y, dtype=float)
    b_cnt, n = arr.shape
    if n < 2 * w + 1 or w < 4 or b_cnt == 0:
        return np.full(b_cnt, np.nan, dtype=float)

    u, _ = _normalized_control_axis(n, control)
    yc = arr - np.mean(arr, axis=1, keepdims=True)

    cs_u = np.concatenate(([0.0], np.cumsum(u, dtype=float)))
    cs_u2 = np.concatenate(([0.0], np.cumsum(u * u, dtype=float)))
    k = np.arange(0, n - w + 1, dtype=int)
    su = cs_u[k + w] - cs_u[k]
    su2 = cs_u2[k + w] - cs_u2[k]
    um = su / w
    s_uu = np.maximum(0.0, su2 - su * um)
    valid_u = s_uu > 1e-18
    safe_suu = np.where(valid_u, s_uu, 1.0)

    cs_y = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(yc, axis=1, out=cs_y[:, 1:])
    cs_y2 = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(yc * yc, axis=1, out=cs_y2[:, 1:])
    cs_uy = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(yc * u[None, :], axis=1, out=cs_uy[:, 1:])

    sy = cs_y[:, k + w] - cs_y[:, k]
    sy2 = cs_y2[:, k + w] - cs_y2[:, k]
    suy_raw = cs_uy[:, k + w] - cs_uy[:, k]

    ym = sy / w
    s_yy = np.maximum(0.0, sy2 - sy * ym)
    s_uy = suy_raw - su[None, :] * ym
    b_coef = np.where(valid_u[None, :], s_uy / safe_suu[None, :], 0.0)
    a_coef = ym - b_coef * um[None, :]
    sse = np.maximum(0.0, s_yy - b_coef * s_uy)

    idx = np.arange(w, n - w, dtype=int)
    il = idx - w
    ir = idx
    s2_pool = (sse[:, il] + sse[:, ir]) / max(2 * w - 4, 1)
    sd = np.sqrt(np.maximum(s2_pool, 1e-18))

    if stat == "slope":
        both_valid = valid_u[il] & valid_u[ir]
        inv_sum = np.where(both_valid, (1.0 / safe_suu[il]) + (1.0 / safe_suu[ir]), np.inf)
        se_slope = sd * np.sqrt(np.maximum(inv_sum[None, :], 1e-18))
        vals = np.where(both_valid[None, :], np.abs((b_coef[:, ir] - b_coef[:, il]) / np.maximum(se_slope, 1e-18)), 0.0)
    else:
        u_cut = u[idx][None, :]
        jump = (a_coef[:, ir] + b_coef[:, ir] * u_cut) - (a_coef[:, il] + b_coef[:, il] * u_cut)
        vals = np.abs(jump / sd)
    return np.max(vals, axis=1)


def _scan_max_d(
    control: Any,
    target: Any,
    window: int = 80,
    min_group: int = 4,
) -> Tuple[float, Optional[int]]:
    """Fast scan returning signed Cohen's d of maximum |d| and its index."""
    y = np.asarray(target, dtype=float)
    n = len(y)
    if n < 2 * min_group + 4:
        return float("nan"), None

    w = int(max(min_group, min(window, max(min_group, n // 3))))
    if np.all(np.isfinite(y)):
        idx, d_arr = _sliding_cohen_d_vec(y, w)
        finite_mask = np.isfinite(d_arr)
        if not np.any(finite_mask):
            return float("nan"), None
        valid_idx = idx[finite_mask]
        valid_d = d_arr[finite_mask]
        pos = int(np.argmax(np.abs(valid_d)))
        return float(valid_d[pos]), int(valid_idx[pos])

    # Fallback when NaNs remain in target
    cands = list(range(w, n - w))
    if len(cands) > 400:
        cands = sorted(
            {
                int(x)
                for x in np.linspace(w, n - w - 1, 400).astype(int)
                if w <= int(x) < n - w
            }
        )
    best_d, best_idx = float("nan"), None
    for i in cands:
        pre, post = y[max(0, i - w) : i], y[i : i + w]
        d = cohen_d(pre, post)
        if math.isfinite(d) and (best_idx is None or abs(d) > abs(best_d)):
            best_d, best_idx = float(d), int(i)
    return best_d, best_idx


def _block_permute(
    arr: np.ndarray,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Contiguous block permutation preserving local autocorrelation up to block_len."""
    n = len(arr)
    b = max(1, int(block_len))
    if b <= 1 or b >= n:
        return rng.permutation(arr)
    blocks = [arr[i : i + b] for i in range(0, n, b)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])[:n]


def _block_permute_batch(
    arr: np.ndarray,
    block_len: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``count`` contiguous block permutations of ``arr`` as a ``(count, n)`` array."""
    a = np.asarray(arr, dtype=float)
    n = len(a)
    m = int(count)
    b = max(1, int(block_len))
    if m <= 0:
        return np.empty((0, n), dtype=float)
    if b <= 1 or b >= n:
        return rng.permuted(np.broadcast_to(a, (m, n)), axis=1)
    if n % b == 0:
        n_blk = n // b
        blocks = a.reshape(n_blk, b)
        orders = np.argsort(rng.random((m, n_blk)), axis=1)
        return blocks[orders].reshape(m, n)
    blocks_list = [a[i : i + b] for i in range(0, n, b)]
    n_blk = len(blocks_list)
    out = np.empty((m, n), dtype=float)
    for r in range(m):
        order = rng.permutation(n_blk)
        pos = 0
        for bi in order:
            blk = blocks_list[int(bi)]
            blen = len(blk)
            out[r, pos : pos + blen] = blk
            pos += blen
    return out


def _refine_scan_p(
    screen_fn: Callable[[int, np.random.Generator], float],
    n_screen: int,
    n_refined: int,
    seed: int,
    channel_salt: int,
) -> Tuple[float, Optional[float], float, int]:
    """Screen with n_screen permutations; if p_screen <= 0.10, run an independent n_refined test."""
    rng1 = np.random.default_rng(np.random.SeedSequence([int(seed), int(channel_salt), 1]))
    p_screen = float(screen_fn(int(n_screen), rng1))
    if math.isfinite(p_screen) and p_screen <= 0.10 and int(n_refined) > int(n_screen):
        rng2 = np.random.default_rng(np.random.SeedSequence([int(seed), int(channel_salt), 2000]))
        p_refined = float(screen_fn(int(n_refined), rng2))
        return p_screen, p_refined, p_refined, int(n_refined)
    return p_screen, None, p_screen, int(n_screen)


def scan_corrected_p(
    control: Any,
    target: Any,
    window: int = 80,
    min_group: int = 4,
    n_perm: int = 200,
    seed: int = 42,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Full-scan permutation-corrected p-value eliminating search-max selection bias."""
    y = np.asarray(target, dtype=float)
    d_obs, _ = _scan_max_d(control, y, window=window, min_group=min_group)
    if not math.isfinite(d_obs):
        return float("nan"), float("nan"), float("nan")

    r_gen = rng if rng is not None else np.random.default_rng(seed)
    n = len(y)
    w = int(max(min_group, min(window, max(min_group, n // 3))))
    total = int(n_perm)

    if np.all(np.isfinite(y)) and n >= 2 * w + 1 and w >= 2:
        chunks: List[np.ndarray] = []
        done = 0
        chunk_size = 256
        while done < total:
            cur = min(chunk_size, total - done)
            perms = r_gen.permuted(np.broadcast_to(y, (cur, n)), axis=1)
            vals = _sliding_cohen_d_batch(perms, w)
            chunks.append(vals[np.isfinite(vals)])
            done += cur
        null_arr = np.concatenate(chunks) if chunks else np.array([], dtype=float)
    else:
        null_max: List[float] = []
        for _ in range(total):
            perm = r_gen.permutation(y)
            d_perm, _ = _scan_max_d(control, perm, window=window, min_group=min_group)
            if math.isfinite(d_perm):
                null_max.append(abs(d_perm))
        null_arr = np.asarray(null_max, dtype=float)

    if len(null_arr) == 0:
        return float("nan"), float("nan"), float("nan")

    p_corr = (float(np.sum(null_arr >= abs(d_obs))) + 1.0) / (len(null_arr) + 1.0)
    return float(p_corr), float(np.median(null_arr)), float(np.percentile(null_arr, 95))


def scan_threshold(
    control: Any,
    target: Any,
    window: int = 80,
    min_group: int = 4,
    seed: int = 42,
    n_boot: int = 100,
    n_perm: int = 200,
    n_scan_perm: int = 200,
    compute_scan_p: bool = True,
    n_refined_perm: int = 2000,
) -> Dict[str, Any]:
    """Scan every valid interior split using a symmetric local window [idx-w, idx) vs [idx, idx+w)."""
    y = np.asarray(target, dtype=float)
    x = np.asarray(control, dtype=float)
    n = len(y)
    if n < 2 * min_group + 4:
        return {"status": "insufficient_data", "reason": f"n={n} is too small"}

    w = int(max(min_group, min(window, max(min_group, n // 3))))
    d_best, best_idx = _scan_max_d(x, y, window=w, min_group=min_group)
    if best_idx is None or not math.isfinite(d_best):
        return {"status": "no_finite_threshold"}

    pre_win = y[max(0, best_idx - w) : best_idx]
    post_win = y[best_idx : best_idx + w]
    d, lo, hi = bootstrap_ci_cohen_d(pre_win, post_win, n_boot=n_boot, seed=seed)
    p_local = permutation_p_value(pre_win, post_win, n_perm=n_perm, seed=seed)
    d_global = cohen_d(y[:best_idx], y[best_idx:])
    p_global = permutation_p_value(y[:best_idx], y[best_idx:], n_perm=n_perm, seed=seed + 7)

    p_screen: Optional[float] = None
    p_refined: Optional[float] = None
    n_perm_used = 0
    if compute_scan_p:
        stage_stats: Dict[int, Tuple[float, float]] = {}

        def _lvl_scan(m_perm: int, r_gen: np.random.Generator) -> float:
            pc, med, p95 = scan_corrected_p(
                x, y, window=w, min_group=min_group, n_perm=m_perm, seed=seed + 11, rng=r_gen
            )
            stage_stats[m_perm] = (med, p95)
            return pc

        p_screen, p_refined, p_scan_corr, n_perm_used = _refine_scan_p(
            _lvl_scan, int(n_scan_perm), int(n_refined_perm), seed, channel_salt=11
        )
        p_scan_null_med, p_scan_null_p95 = stage_stats.get(n_perm_used, (float("nan"), float("nan")))
    else:
        p_scan_corr, p_scan_null_med, p_scan_null_p95 = float("nan"), float("nan"), float("nan")

    p_decide = (
        p_scan_corr
        if math.isfinite(p_scan_corr)
        else (max(p_local, p_global) if math.isfinite(p_global) else p_local)
    )

    return {
        "status": "ok",
        "detector": "level_shift",
        "idx": int(best_idx),
        "control_value": float(x[best_idx]),
        "cohen_d": float(d),
        "n_pre": int(len(pre_win)),
        "n_post": int(len(post_win)),
        "mean_pre": float(np.mean(pre_win)),
        "mean_post": float(np.mean(post_win)),
        "window_used": int(w),
        "window": int(window),
        "cohen_d_ci_low": float(lo),
        "cohen_d_ci_high": float(hi),
        "p_permutation": float(p_decide),
        "p_permutation_local": float(p_local),
        "p_permutation_global": float(p_global),
        "p_permutation_scan_corrected": float(p_scan_corr),
        "p_screen": p_screen,
        "p_refined": p_refined,
        "n_scan_perm_used": int(n_perm_used),
        "p_scan_null": float(p_decide),
        "p_channel_raw": float(p_decide),
        "null_model": "target_permutation_scan",
        "p_scan_null_median_abs_d": float(p_scan_null_med),
        "p_scan_null_p95_abs_d": float(p_scan_null_p95),
        "cohen_d_global": float(d_global),
    }


def _ar1_lag1(
    seg: np.ndarray,
    detrend: bool = True,
    x_seg: Optional[np.ndarray] = None,
    ref_scale: float = 0.0,
) -> float:
    """Estimate lag-1 autocorrelation inside a segment (optionally linearly detrended on physical x).

    Centers the segment prior to linear detrending and treats residuals whose standard deviation
    is indistinguishable from IEEE-754 floating-point roundoff (``<= 1000 * eps * scale``) as
    exact zero-noise segments (returning ``0.0`` without inflating autocorrelation on roundoff).
    """
    if x_seg is not None and len(x_seg) == len(seg):
        mask = np.isfinite(seg) & np.isfinite(x_seg)
        fin = np.asarray(seg[mask], dtype=float)
        xf: Optional[np.ndarray] = np.asarray(x_seg[mask], dtype=float)
    else:
        fin = seg[np.isfinite(seg)]
        xf = None
    if len(fin) < 12:
        return 0.0
    fin_c = fin - float(np.mean(fin))
    fin_std = float(np.std(fin_c))
    eps = float(np.finfo(float).eps)
    scale = max(float(ref_scale), fin_std, float(np.max(np.abs(fin))))
    r_tol = max(1e3 * eps * scale, float(np.finfo(float).tiny))
    if fin_std <= r_tol:
        return 0.0
    if detrend:
        if xf is not None and float(np.std(xf)) > 1e-18:
            t = (xf - float(np.mean(xf))) / float(np.std(xf))
        else:
            t = np.arange(len(fin), dtype=float) - 0.5 * (len(fin) - 1)
        denom_t = float(np.dot(t, t))
        if denom_t > 0.0:
            slope = float(np.dot(t, fin_c) / denom_t)
            r = fin_c - slope * t
        else:
            r = fin_c
    else:
        r = fin_c
    if (
        float(np.std(r)) <= r_tol
        or float(np.std(r[:-1])) <= r_tol
        or float(np.std(r[1:])) <= r_tol
    ):
        return 0.0
    val = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    return val if math.isfinite(val) else 0.0


def within_regime_ar1(
    y: np.ndarray,
    idx: int,
    control: Optional[np.ndarray] = None,
    residual_model: str = "two_lines_x",
) -> float:
    """Maximum-clamped median lag-1 residual autocorrelation inside pre and post regimes.

    Since v7.9.2, when physical ``control`` coordinates are supplied, ``residual_model="two_lines_x"``
    (default) detrends each side separately against physical ``control`` (mathematically identical to
    row-index detrending on regular grids while avoiding spurious cadence-jump autocorrelation on
    irregular grids). ``"continuous_hinge_x"`` and ``"row_index"`` remain available for ablations.
    """
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)
    x_arr = (
        np.asarray(control, dtype=float)
        if (control is not None and len(control) == n and residual_model != "row_index")
        else None
    )
    if residual_model == "continuous_hinge_x" and x_arr is not None and 2 <= idx <= n - 2:
        mask = np.isfinite(y_arr) & np.isfinite(x_arr)
        if int(np.sum(mask)) >= 12 and float(np.std(x_arr[mask])) > 1e-18:
            y_mean = float(np.mean(y_arr[mask]))
            y_c = y_arr - y_mean
            y_ref_scale = max(float(np.std(y_c[mask])), float(np.max(np.abs(y_arr[mask]))))
            u_phys, _ = _normalized_control_axis(n, x_arr)
            u0 = float(u_phys[idx])
            design = np.column_stack([np.ones(n, dtype=float), u_phys, np.maximum(u_phys - u0, 0.0)])
            coef, *_ = np.linalg.lstsq(design[mask], y_c[mask], rcond=None)
            res = y_c - (design @ coef)
            phis = []
            for seg in (res[:idx], res[idx:]):
                if len(seg) >= 12:
                    phis.append(_ar1_lag1(seg, detrend=False, ref_scale=y_ref_scale))
            if not phis:
                return 0.0
            return float(max(0.0, min(0.98, float(np.median(phis)))))
    phis = []
    if x_arr is not None:
        for xs, ys in ((x_arr[:idx], y_arr[:idx]), (x_arr[idx:], y_arr[idx:])):
            if len(ys) >= 12:
                phis.append(_ar1_lag1(ys, detrend=True, x_seg=xs))
    else:
        for seg in (y_arr[:idx], y_arr[idx:]):
            if len(seg) >= 12:
                phis.append(_ar1_lag1(seg, detrend=True))
    if not phis:
        return 0.0
    return float(max(0.0, min(0.98, float(np.median(phis)))))


def _volatility_deviation_series(y: np.ndarray) -> np.ndarray:
    """Scale-normalized absolute first-difference deviations (domain-free, invariant to level scaling)."""
    dy = np.diff(y)
    sd_y = float(np.std(y)) if float(np.std(y)) > 0.0 else 1.0
    denom = np.maximum(0.5 * (np.abs(y[:-1]) + np.abs(y[1:])), sd_y)
    rel = dy / denom
    return np.abs(rel - float(np.median(rel)))


def _deseasonalize_fft_dominant(
    y: np.ndarray,
    min_dom_frac: float = 0.30,
) -> Optional[Tuple[np.ndarray, float, int, List[int]]]:
    """Domain-free spectral deseasonalization removing dominant narrowband cycle (>= 3 cycles).

    Returns ``(y_deseasonalized, dominant_power_fraction, fundamental_bin, removed_bins)``
    when a dominant periodic component accounts for >= ``min_dom_frac`` of detrended AC power,
    else ``None``.
    """
    n = len(y)
    if n < 24 or np.std(y) == 0.0 or not np.all(np.isfinite(y)):
        return None
    t = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t, y, 1)
    res = y - (intercept + slope * t)
    spec = np.fft.rfft(res)
    power = np.abs(spec) ** 2
    if len(power) <= 5:
        return None
    total_ac = float(np.sum(power[1:]))
    if total_ac <= 0.0:
        return None

    k_dom = 3 + int(np.argmax(power[3:]))
    med_p = float(np.median(power[3:]))
    cluster_bins = [
        k
        for k in (k_dom - 1, k_dom, k_dom + 1)
        if 3 <= k < len(spec) and (k == k_dom or power[k] > 10.0 * med_p)
    ]
    dom_frac = float(sum(power[k] for k in cluster_bins) / total_ac)
    if dom_frac < min_dom_frac:
        return None

    spec_seas = np.zeros_like(spec)
    removed: List[int] = []
    for m in (1, 2, 3, 4):
        center = m * k_dom
        for kb in (center - 1, center, center + 1):
            if 3 <= kb < len(spec) and (kb in cluster_bins or (m > 1 and power[kb] > 10.0 * med_p)):
                spec_seas[kb] = spec[kb]
                removed.append(kb)

    seasonal = np.fft.irfft(spec_seas, n=n)
    return y - seasonal, dom_frac, k_dom, sorted(set(removed))


def _vo2_tension_gap_series(
    y: np.ndarray,
    window: int = 40,
    max_evals: int = 45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window Voie 2 tension_gap (d_div - d_sat) using fast C1/C3 agents on SharedSignalContext."""
    n = len(y)
    w = max(24, min(int(window), max(24, n // 3)))
    if n < w + 6:
        return np.array([], dtype=int), np.array([], dtype=float)
    positions = np.linspace(0, n - w, min(max_evals, n - w + 1), dtype=int)
    positions = np.unique(positions)
    centers = positions + w // 2
    gaps = np.full(len(positions), np.nan, dtype=float)
    fast_c1 = (_fn_higuchi, _fn_petrosian, _fn_sevcik)
    fast_c3 = (_fn_levina_bickel, _fn_pca_participation)
    for k, pos in enumerate(positions):
        ctx = SharedSignalContext(y[pos : pos + w], max_embed_pts=140)
        if ctx.std <= 1e-12:
            continue
        c1_vals = [v for fn in fast_c1 if math.isfinite(v := float(fn(ctx)))]
        c3_vals = [v for fn in fast_c3 if math.isfinite(v := float(fn(ctx)))]
        if c1_vals and c3_vals:
            gaps[k] = float(np.median(c3_vals) - np.median(c1_vals))
    return centers, gaps


def scan_vo2_tension_shift(
    x: np.ndarray,
    y: np.ndarray,
    window: int = 40,
    min_group: int = 3,
    n_perm_screen: int = 39,
    seed: int = 42,
) -> Dict[str, Any]:
    """Geometric Voie 2 detector: finds shifts in d_div - d_sat even at constant mean & variance."""
    n = len(y)
    centers, gaps = _vo2_tension_gap_series(y, window=window, max_evals=36)
    ok = np.isfinite(gaps)
    if int(np.sum(ok)) < max(8, 2 * min_group):
        return {"status": "insufficient_data", "detector": "vo2_tension_shift"}
    c_ok = centers[ok]
    g_ok = gaps[ok]
    w_gap = max(min_group, min(8, len(g_ok) // 3))
    d_obs, idx_g = _scan_max_d(x[c_ok], g_ok, window=w_gap, min_group=min_group)
    if idx_g is None or not math.isfinite(d_obs):
        return {"status": "no_candidate", "detector": "vo2_tension_shift"}
    orig_idx = int(c_ok[idx_g])
    rng = np.random.default_rng(seed + 881)
    exceed = 0
    for _ in range(n_perm_screen):
        perm_y = generate_surrogate(y, mode="iaaft", rng=rng)
        _, pg = _vo2_tension_gap_series(perm_y, window=window, max_evals=36)
        pok = np.isfinite(pg)
        if int(np.sum(pok)) >= max(8, 2 * min_group):
            d_p, _ = _scan_max_d(np.arange(int(np.sum(pok)), dtype=float), pg[pok], window=max(min_group, min(6, int(np.sum(pok)) // 3)), min_group=min_group)
            if math.isfinite(d_p) and abs(d_p) >= abs(d_obs):
                exceed += 1
    p_corr = float((exceed + 1) / (n_perm_screen + 1))
    pre_g = g_ok[:idx_g]
    post_g = g_ok[idx_g:]
    return {
        "status": "ok",
        "detector": "vo2_tension_shift",
        "idx": orig_idx,
        "control_value": float(x[orig_idx]),
        "cohen_d": float(d_obs),
        "pre_stat": float(np.mean(pre_g)) if len(pre_g) else float("nan"),
        "post_stat": float(np.mean(post_g)) if len(post_g) else float("nan"),
        "p_scan_null": p_corr,
        "p_channel_raw": p_corr,
        "p_permutation_scan_corrected": p_corr,
        "window_used": int(window),
        "n_gap_points": int(len(g_ok)),
    }


def scan_structural_channels(
    control: Any,
    target: Any,
    w_small: int,
    w_large: int,
    min_group: int = 4,
    n_perm: int = 200,
    seed: int = 42,
    n_refined_perm: int = 2000,
) -> Dict[str, Any]:
    """Evaluate complementary domain-free break channels: jump, slope, volatility, and FFT deseasonalization."""
    y = np.asarray(target, dtype=float)
    x = np.asarray(control, dtype=float)
    n = len(y)
    out: Dict[str, Any] = {}

    # 1. Detrended jump (local linear discontinuity at physical boundary coordinate x[i])
    u_phys, _ = _normalized_control_axis(n, x)
    if n >= 2 * max(4, w_small) + 2 and np.all(np.isfinite(y)):
        w_j = int(max(6, min(w_small, n // 3)))
        idx_j, dj, _ = _local_linear_stats_vec(y, w_j, control=x)
        if len(dj):
            pos_j = int(np.argmax(np.abs(dj)))
            best_i = int(idx_j[pos_j])
            best_dj = float(dj[pos_j])
            t_jump = float(abs(best_dj) / math.sqrt(8.0 / w_j))
            phi_j = within_regime_ar1(y, best_i, control=x)
            # Scan-corrected residual block-permutation null reconstructing base_j + permuted residual blocks
            deg_j = min(3, max(1, n // 30))
            base_j = np.polyval(np.polyfit(u_phys, y, deg_j), u_phys)
            res_j = y - base_j
            bl_j = int(max(2, min(8, w_j // 4)))

            def _dj_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                total = int(m_perm)
                chunks: List[np.ndarray] = []
                done = 0
                while done < total:
                    cur = min(256, total - done)
                    rb_mat = _block_permute_batch(res_j, bl_j, cur, r_gen)
                    vals = _local_linear_stats_batch(base_j[None, :] + rb_mat, w_j, stat="jump", control=x)
                    chunks.append(vals[np.isfinite(vals)])
                    done += cur
                null_arr = np.concatenate(chunks) if chunks else np.array([], dtype=float)
                return (
                    (1.0 + float(np.sum(null_arr >= abs(best_dj)))) / (len(null_arr) + 1.0)
                    if len(null_arr)
                    else float("nan")
                )

            p_scr_j, p_ref_j, p_j, n_used_j = _refine_scan_p(
                _dj_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=301
            )
            out["detrended_jump"] = {
                "status": "ok",
                "idx": best_i,
                "control_value": float(x[best_i]),
                "effect_d": best_dj,
                "t_stat": t_jump,
                "window_used": w_j,
                "phi_within": phi_j,
                "p_residual_block_perm_scan": float(p_j),
                "p_screen": p_scr_j,
                "p_refined": p_ref_j,
                "n_scan_perm_used": int(n_used_j),
                "p_scan_null": float(p_j),
                "p_channel_raw": float(p_j),
                "null_model": "residual_block_permutation_scan",
                "null_block_len": bl_j,
            }
        else:
            out["detrended_jump"] = {"status": "insufficient_data"}
    else:
        out["detrended_jump"] = {"status": "insufficient_data"}

    # 2. Slope break (local linear slope difference on physical control axis x + quadratic curvature guard)
    if n >= 2 * max(8, w_large) + 2 and np.all(np.isfinite(y)):
        w_s = int(max(8, min(w_large, n // 3)))
        idx_s, _, ts = _local_linear_stats_vec(y, w_s, control=x)
        if len(ts):
            pos_s = int(np.argmax(np.abs(ts)))
            best_is = int(idx_s[pos_s])
            best_ts = float(ts[pos_s])
            phi_s = within_regime_ar1(y, best_is, control=x)
            d_slope_equiv = float(best_ts / math.sqrt(w_s))
            # 2a. Scan-corrected residual block-permutation null under single global-line H0 on physical x
            y_sc = y - float(np.mean(y))
            res_s = y_sc - np.polyval(np.polyfit(u_phys, y_sc, 1), u_phys)
            bl_s = int(max(2, min(8, w_s // 4)))

            def _sb_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                total = int(m_perm)
                chunks: List[np.ndarray] = []
                done = 0
                while done < total:
                    cur = min(256, total - done)
                    rb_mat = _block_permute_batch(res_s, bl_s, cur, r_gen)
                    vals = _local_linear_stats_batch(rb_mat, w_s, stat="slope", control=x)
                    chunks.append(vals[np.isfinite(vals)])
                    done += cur
                null_arr = np.concatenate(chunks) if chunks else np.array([], dtype=float)
                return (
                    (1.0 + float(np.sum(null_arr >= abs(best_ts)))) / (len(null_arr) + 1.0)
                    if len(null_arr)
                    else float("nan")
                )

            p_scr_s, p_ref_s, p_s, n_used_s = _refine_scan_p(
                _sb_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=302
            )

            # 2b. Competing smooth quadratic curvature null H0_quad on physical x (v7.9.0):
            #     Compare 3-param smooth quadratic vs 3-param continuous hinge at best_is (+1 search df BIC penalty)
            #     and evaluate block-permuted smooth-quadratic surrogate scan p_quadratic_null.
            yhat_q = np.polyval(np.polyfit(u_phys, y_sc, 2), u_phys)
            res_q = y_sc - yhat_q
            sse_quad = float(np.sum(res_q * res_q))
            u0 = float(u_phys[best_is])
            design_hinge = np.column_stack([np.ones(n, dtype=float), u_phys, np.maximum(u_phys - u0, 0.0)])
            coef_h, *_ = np.linalg.lstsq(design_hinge, y_sc, rcond=None)
            res_h = y_sc - (design_hinge @ coef_h)
            sse_hinge = float(np.sum(res_h * res_h))
            delta_bic_hq = float(
                n * math.log(max(sse_quad, 1e-18) / max(sse_hinge, 1e-18)) - math.log(max(n, 2))
            )
            rng_q = np.random.default_rng(np.random.SeedSequence([int(seed), 309, n]))
            n_q_perm = int(max(100, min(200, int(n_perm))))
            rb_q = _block_permute_batch(res_q, bl_s, n_q_perm, rng_q)
            q_vals = _local_linear_stats_batch(yhat_q[None, :] + rb_q, w_s, stat="slope", control=x)
            q_vals = q_vals[np.isfinite(q_vals)]
            p_quad_null = (
                float((1.0 + np.sum(q_vals >= abs(best_ts))) / (len(q_vals) + 1.0))
                if len(q_vals)
                else float("nan")
            )
            smooth_curv_pref = bool(
                (delta_bic_hq <= 0.0) or (math.isfinite(p_quad_null) and p_quad_null > 0.05)
            )
            # Composite intersection-union p-value against BOTH linear and smooth-quadratic nulls
            p_sb_comp = (
                float(max(p_s, p_quad_null))
                if (math.isfinite(p_s) and math.isfinite(p_quad_null))
                else float(p_s)
            )

            out["slope_break"] = {
                "status": "ok",
                "idx": best_is,
                "control_value": float(x[best_is]),
                "t_stat": best_ts,
                "cohen_d_equiv": d_slope_equiv,
                "window_used": w_s,
                "phi_within": phi_s,
                "phi_within_model": "two_lines_x",
                "p_residual_block_perm_scan": float(p_s),
                "p_quadratic_null": p_quad_null,
                "delta_bic_hinge_vs_quad": round(delta_bic_hq, 4),
                "smooth_curvature_preferred": smooth_curv_pref,
                "p_screen": p_scr_s,
                "p_refined": p_ref_s,
                "n_scan_perm_used": int(n_used_s),
                "p_scan_null": p_sb_comp,
                "p_channel_raw": p_sb_comp,
                "null_model": "residual_block_permutation_scan_with_quadratic_guard",
                "null_block_len": bl_s,
            }
        else:
            out["slope_break"] = {"status": "insufficient_data"}
    else:
        out["slope_break"] = {"status": "insufficient_data"}

    # 3. Volatility / dispersion shift on scale-normalized first differences
    if n >= 2 * max(8, w_large) + 4 and np.all(np.isfinite(y)):
        vy = _volatility_deviation_series(y)
        w_v = int(max(min_group, min(w_large, len(vy) // 3)))
        d_vol, idx_v = _scan_max_d(x[1:], vy, window=w_v, min_group=min_group)
        if idx_v is not None and math.isfinite(d_vol):
            real_idx = int(min(n - 1, idx_v + 1))

            def _vol_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                pv, _, _ = scan_corrected_p(
                    x[1:], vy, window=w_v, min_group=min_group, n_perm=m_perm, seed=seed + 307, rng=r_gen
                )
                return pv

            p_scr_v, p_ref_v, p_vol, n_used_v = _refine_scan_p(
                _vol_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=307
            )
            out["volatility_shift"] = {
                "status": "ok",
                "idx": real_idx,
                "idx_vy": int(idx_v),
                "control_value": float(x[real_idx]),
                "cohen_d": float(d_vol),
                "window_used": w_v,
                "p_permutation_scan_corrected": float(p_vol),
                "p_screen": p_scr_v,
                "p_refined": p_ref_v,
                "n_scan_perm_used": int(n_used_v),
                "p_scan_null": float(p_vol),
                "p_channel_raw": float(p_vol),
                "null_model": "target_permutation_scan",
            }
        else:
            out["volatility_shift"] = {"status": "no_finite_threshold"}
    else:
        out["volatility_shift"] = {"status": "insufficient_data"}

    # 4. Spectral deseasonalized level shift (when strong periodic oscillation masks shifts)
    deseas = _deseasonalize_fft_dominant(y) if (n >= 24 and np.all(np.isfinite(y))) else None
    if deseas is not None:
        y_des, dom_frac, k_dom, removed_bins = deseas
        w_d = int(max(min_group, min(w_small, n // 3)))
        d_des, idx_des = _scan_max_d(x, y_des, window=w_d, min_group=min_group)
        if idx_des is not None and math.isfinite(d_des):
            def _des_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                pd_val, _, _ = scan_corrected_p(
                    x, y_des, window=w_d, min_group=min_group, n_perm=m_perm, seed=seed + 311, rng=r_gen
                )
                return pd_val

            p_scr_d, p_ref_d, p_des, n_used_d = _refine_scan_p(
                _des_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=311
            )
            out["deseasonalized_shift"] = {
                "status": "ok",
                "idx": int(idx_des),
                "control_value": float(x[int(idx_des)]),
                "cohen_d": float(d_des),
                "window_used": w_d,
                "p_permutation_scan_corrected": float(p_des),
                "p_screen": p_scr_d,
                "p_refined": p_ref_d,
                "n_scan_perm_used": int(n_used_d),
                "p_scan_null": float(p_des),
                "p_channel_raw": float(p_des),
                "null_model": "target_permutation_scan",
                "dominant_power_fraction": float(dom_frac),
                "fundamental_fft_bin": int(k_dom),
                "removed_fft_bins": removed_bins,
            }
        else:
            out["deseasonalized_shift"] = {"status": "no_finite_threshold"}
    else:
        out["deseasonalized_shift"] = {"status": "not_strongly_periodic"}

    return out


def cascade_5_thresholds(
    control: Any,
    target: Any,
    central_idx: Optional[int],
    seed: int = 42,
    gaussian_sigma: float = 2.0,
) -> Dict[str, Any]:
    """Derive 5-point F1/F2 cascade (T-2, T-1, T0, T+1, T+2) around central threshold T0."""
    y = np.asarray(target, dtype=float)
    x = np.asarray(control, dtype=float)
    n = len(y)
    if n < 20 or len(x) != n or central_idx is None or not (0 <= int(central_idx) < n):
        return {"status": "insufficient_data"}

    derivs = _f1_f2(y, x, gaussian_sigma=gaussian_sigma)
    f1 = np.asarray(derivs["f1"], dtype=float)
    f2 = np.asarray(derivs["f2"], dtype=float)
    ci = int(central_idx)

    def _peak(values: np.ndarray, lo: int, hi: int, order_name: str) -> Dict[str, Any]:
        lo_c = max(0, int(lo))
        hi_c = min(n, int(hi))
        if hi_c - lo_c < 3:
            return {
                "idx": None,
                "control_value": float("nan"),
                "metric_value": float("nan"),
                "derivative_order": order_name,
                "note": "insufficient segment",
            }
        ix = np.arange(lo_c, hi_c)
        ix = ix[np.isfinite(values[ix])]
        if len(ix) == 0:
            return {
                "idx": None,
                "control_value": float("nan"),
                "metric_value": float("nan"),
                "derivative_order": order_name,
                "note": "derivative unavailable",
            }
        j = int(ix[np.argmax(np.abs(values[ix]))])
        return {
            "idx": j,
            "control_value": float(x[j]),
            "metric_value": float(values[j]),
            "absolute_metric": float(abs(values[j])),
            "derivative_order": order_name,
        }

    t0 = {
        "idx": ci,
        "control_value": float(x[ci]),
        "f1_velocity": float(f1[ci]) if math.isfinite(f1[ci]) else float("nan"),
        "f2_acceleration": float(f2[ci]) if math.isfinite(f2[ci]) else float("nan"),
        "derivative_order": "F1+F2",
    }
    return {
        "status": "ok",
        "T_minus2": _peak(f2, 3, ci, "F2"),
        "T_minus1": _peak(f1, 3, ci, "F1"),
        "T0": t0,
        "T_plus1": _peak(f1, ci + 1, n - 3, "F1"),
        "T_plus2": _peak(f2, ci + 1, n - 3, "F2"),
        "derivative_specification": f"{derivs['f1_definition']}; {derivs['f2_definition']}",
        "smoothing": "Gaussian",
        "gaussian_sigma": float(gaussian_sigma),
    }


def scan_multivariate_channels(
    control: Any,
    fluxes: Dict[str, np.ndarray],
    window: int = 40,
    min_group: int = 4,
    n_perm: int = 200,
    n_surrogates: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Composite multivariate break scan with Cholesky-coupled surrogate falsification (v7.8.0).

    1. Evaluates P2 stability-weighted composite sliding Cohen's d across all usable fluxes.
    2. Computes joint-time i.i.d. permutation scan-corrected p-value (preserving instantaneous
       cross-flux correlations).
    3. Computes a Cholesky-coupled Marriott-Pope (1954) bias-corrected AR(1) / ARIMA(1,1,0)
       multivariate surrogate null preserving BOTH per-channel temporal autocorrelation and
       the instantaneous K x K cross-channel innovation covariance matrix.
    """
    x = np.asarray(control, dtype=float)
    n = len(x)
    usable: List[Tuple[str, np.ndarray]] = []
    for name, arr in fluxes.items():
        a = np.asarray(arr, dtype=float)
        if len(a) == n and np.all(np.isfinite(a)) and np.std(a) > 0.0:
            usable.append((name, a))

    if len(usable) < 2:
        return {
            "status": "univariate_only",
            "verdict": "univariate_only",
            "n_fluxes_usable": len(usable),
            "note": "at least 2 finite non-constant fluxes required for multivariate composite scan",
        }

    if n < 2 * min_group + 4:
        return {"status": "insufficient_data", "verdict": "insufficient_data", "n_fluxes_usable": len(usable)}

    w = int(max(min_group, min(window, max(min_group, n // 3))))
    d_curves: List[np.ndarray] = []
    weights: List[float] = []
    idx_ref: Optional[np.ndarray] = None

    for _, arr in usable:
        idx_c, d_c = _sliding_cohen_d_vec(arr, w)
        if len(d_c) == 0:
            continue
        idx_ref = idx_c
        d_clean = np.where(np.isfinite(d_c), d_c, 0.0)
        d_curves.append(d_clean)
        weights.append(stability_weight(np.abs(d_clean)))

    if idx_ref is None or len(d_curves) < 2:
        return {"status": "insufficient_data", "verdict": "insufficient_data", "n_fluxes_usable": len(usable)}

    w_arr = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w_arr))
    w_norm = w_arr / w_sum if w_sum > 0.0 else np.full(len(w_arr), 1.0 / len(w_arr))

    d_mat = np.vstack(d_curves)  # (K, n_cands)
    comp = np.sqrt(np.sum((w_norm[:, None]) * (d_mat ** 2), axis=0))
    pos = int(np.argmax(comp))
    best_idx = int(idx_ref[pos])
    obs_comp = float(comp[pos])

    per_flux_at_t0 = {
        name: float(d_mat[k, pos]) for k, (name, _) in enumerate(usable)
    }

    rng = np.random.default_rng(seed + 404)
    k_flux = len(usable)
    raw_mat = np.vstack([arr for _, arr in usable])  # (K, n)
    idx_mv = np.arange(w, n - w, dtype=int)

    def _eval_batch_composite(sim_3d: np.ndarray) -> np.ndarray:
        """Compute max stability-weighted composite Cohen's d across (B, K, n) trajectories."""
        b_cur = sim_3d.shape[0]
        dp_all = np.empty((b_cur, k_flux, len(idx_mv)), dtype=float)
        w_dyn = np.empty((b_cur, k_flux), dtype=float)
        for fk in range(k_flux):
            yp = sim_3d[:, fk, :]
            xc = yp - np.mean(yp, axis=1, keepdims=True)
            cs1 = np.zeros((b_cur, n + 1), dtype=float)
            np.cumsum(xc, axis=1, out=cs1[:, 1:])
            cs2 = np.zeros((b_cur, n + 1), dtype=float)
            np.cumsum(xc * xc, axis=1, out=cs2[:, 1:])
            s_pre = cs1[:, idx_mv] - cs1[:, idx_mv - w]
            s_post = cs1[:, idx_mv + w] - cs1[:, idx_mv]
            s2_pre = cs2[:, idx_mv] - cs2[:, idx_mv - w]
            s2_post = cs2[:, idx_mv + w] - cs2[:, idx_mv]
            m_pre = s_pre / w
            m_post = s_post / w
            v_pre = np.maximum(0.0, (s2_pre - s_pre * m_pre) / (w - 1))
            v_post = np.maximum(0.0, (s2_post - s_post * m_post) / (w - 1))
            pooled = np.sqrt(0.5 * (v_pre + v_post))
            with np.errstate(divide="ignore", invalid="ignore"):
                dp = np.where((pooled > 0.0) & np.isfinite(pooled), (m_post - m_pre) / pooled, 0.0)
            dp = np.where(np.isfinite(dp), dp, 0.0)
            dp_all[:, fk, :] = dp
            abs_dp = np.abs(dp)
            if abs_dp.shape[1] < 2:
                w_dyn[:, fk] = 1.0
            else:
                md = np.mean(abs_dp, axis=1)
                sd = np.std(abs_dp, axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    w_dyn[:, fk] = np.where(md > 0.0, 1.0 / (1.0 + sd / md), 0.5)
        w_tot = np.sum(w_dyn, axis=1, keepdims=True)
        w_n = np.where(w_tot > 0.0, w_dyn / w_tot, 1.0 / k_flux)
        comp_sq = np.sum(w_n[:, :, None] * (dp_all * dp_all), axis=1)
        return np.max(np.sqrt(comp_sq), axis=1)

    # 1. Joint-time i.i.d. permutation scan-corrected p-value
    null_chunks: List[np.ndarray] = []
    done = 0
    total_mv = int(n_perm)
    while done < total_mv:
        cur = min(64, total_mv - done)
        orders = np.argsort(rng.random((cur, n)), axis=1)
        sim_perm = np.empty((cur, k_flux, n), dtype=float)
        for fk in range(k_flux):
            sim_perm[:, fk, :] = raw_mat[fk][orders]
        null_chunks.append(_eval_batch_composite(sim_perm))
        done += cur

    null_arr = np.concatenate(null_chunks) if null_chunks else np.array([], dtype=float)
    p_corr = (
        (1.0 + float(np.sum(null_arr >= obs_comp))) / (len(null_arr) + 1.0)
        if len(null_arr)
        else float("nan")
    )

    # 2. Cholesky-coupled Marriott-Pope AR(1) / ARIMA(1,1,0) multivariate surrogate null (v7.8.0)
    m_half = max(12.0, float(min(max(best_idx, 1), max(n - best_idx, 1))))
    ch_models: List[str] = []
    ch_phi_sim: List[float] = []
    ch_phi_mp: List[float] = []
    innov_list: List[np.ndarray] = []
    rho_abs_list: List[float] = []
    jump_abs_list: List[float] = []

    for fk, (fname, arr) in enumerate(usable):
        phi_w = within_regime_ar1(arr, best_idx, control=x)
        phi_mp = (
            float(min(0.99, max(phi_w, (m_half * phi_w + 2.0) / max(m_half - 4.0, 1.0))))
            if (math.isfinite(phi_w) and phi_w > 0.0)
            else 0.0
        )
        dy = np.diff(arr)
        phi_dy = 0.0
        if len(dy) >= 10 and float(np.std(dy)) > 0.0:
            v_dy = float(np.corrcoef(dy[:-1], dy[1:])[0, 1])
            if math.isfinite(v_dy):
                phi_dy = v_dy
        use_rw = (phi_mp >= 0.90) and (abs(phi_dy) < 0.25)
        use_arima = (not use_rw) and (phi_mp >= 0.75) and (phi_dy >= 0.25)
        model_k = "arima_0_1_0" if use_rw else ("arima_1_1_0" if use_arima else "ar1")
        phi_k = (
            1.0
            if use_rw
            else (
                float(max(-0.90, min(0.90, phi_dy)))
                if use_arima
                else (max(phi_mp, 0.98) if (phi_mp >= 0.78 and abs(phi_dy) < 0.25) else phi_mp)
            )
        )
        ch_models.append(model_k)
        ch_phi_sim.append(phi_k)
        ch_phi_mp.append(phi_mp)

        # Innovation residuals aligned to length n - 2 across all K channels
        if n >= 4:
            if use_rw:
                e_k = dy[1:]
            elif use_arima:
                e_k = dy[1:] - phi_k * dy[:-1]
            else:
                e_k = (arr[1:] - phi_k * arr[:-1])[1:]
            e_k = e_k - float(np.mean(e_k))
            sd_e = float(np.std(e_k))
            innov_list.append(e_k / sd_e if sd_e > 0.0 else np.zeros_like(e_k))

        # Monotone-trend continuity check per channel (rank correlation without pandas overhead)
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(arr)).astype(float)
        if float(np.std(rx)) > 0.0 and float(np.std(ry)) > 0.0:
            r_k = float(np.corrcoef(rx, ry)[0, 1])
            if math.isfinite(r_k):
                rho_abs_list.append(abs(r_k))
        if n >= 2 * max(6, w) + 2:
            w_j = int(max(6, min(w, n // 3)))
            idx_j, dj_arr, _ = _local_linear_stats_vec(arr, w_j)
            if len(dj_arr):
                # Evaluate local jump near best_idx
                j_pos = int(np.argmin(np.abs(idx_j - best_idx)))
                if math.isfinite(float(dj_arr[j_pos])):
                    jump_abs_list.append(abs(float(dj_arr[j_pos])))

    # Regularized K x K cross-channel innovation correlation matrix + Cholesky factor L
    if len(innov_list) == k_flux and len(innov_list[0]) >= 4:
        e_mat = np.vstack(innov_list)  # (K, n-2)
        corr_e = np.corrcoef(e_mat)
        corr_e = np.where(np.isfinite(corr_e), corr_e, np.eye(k_flux))
        corr_e = 0.5 * (corr_e + corr_e.T)
        np.fill_diagonal(corr_e, 1.0)
        # Ensure strict positive definiteness even for collinear fluxes
        eigvals, eigvecs = np.linalg.eigh(corr_e)
        eigvals = np.maximum(eigvals, 1e-4)
        corr_spd = (eigvecs * eigvals) @ eigvecs.T
        d_inv = 1.0 / np.sqrt(np.diag(corr_spd))
        corr_spd = corr_spd * np.outer(d_inv, d_inv)
        np.fill_diagonal(corr_spd, 1.0)
        chol_l = np.linalg.cholesky(0.9999 * corr_spd + 0.0001 * np.eye(k_flux))
        off_diag = corr_spd[~np.eye(k_flux, dtype=bool)]
        mean_abs_cross = float(np.mean(np.abs(off_diag))) if len(off_diag) else 0.0
    else:
        chol_l = np.eye(k_flux, dtype=float)
        mean_abs_cross = 0.0

    # Simulate coupled multivariate surrogate paths
    rng_surr = np.random.default_rng(np.random.SeedSequence([int(seed), 7801, k_flux, n]))
    surr_chunks: List[np.ndarray] = []
    total_surr = int(max(50, n_surrogates))
    burn = 50
    tot_len = n + burn
    done_s = 0
    while done_s < total_surr:
        cur = min(64, total_surr - done_s)
        z = rng_surr.normal(0.0, 1.0, size=(cur, k_flux, tot_len))
        e_corr = np.einsum("ij,bjt->bit", chol_l, z)
        sim_3d = np.empty((cur, k_flux, n), dtype=float)
        for fk in range(k_flux):
            p_k = ch_phi_sim[fk]
            ek = e_corr[:, fk, :].copy()
            if ch_models[fk] == "arima_0_1_0":
                sim_3d[:, fk, :] = np.cumsum(ek[:, burn:], axis=1)
            elif ch_models[fk] == "arima_1_1_0":
                ek[:, 0] = 0.0
                if abs(p_k) >= 1e-12:
                    for t_i in range(1, tot_len):
                        ek[:, t_i] += p_k * ek[:, t_i - 1]
                sim_3d[:, fk, :] = np.cumsum(ek[:, burn:], axis=1)
            else:
                denom_k = math.sqrt(max(1.0 - p_k * p_k, 0.05))
                ek[:, 0] /= denom_k
                if abs(p_k) >= 1e-12:
                    for t_i in range(1, tot_len):
                        ek[:, t_i] += p_k * ek[:, t_i - 1]
                sim_3d[:, fk, :] = ek[:, burn:]
        surr_chunks.append(_eval_batch_composite(sim_3d))
        done_s += cur

    surr_arr = np.concatenate(surr_chunks) if surr_chunks else np.array([], dtype=float)
    surr_arr = surr_arr[np.isfinite(surr_arr)]
    p_surr = (
        (1.0 + float(np.sum(surr_arr >= obs_comp))) / (len(surr_arr) + 1.0)
        if len(surr_arr)
        else float("nan")
    )
    surr_p95 = float(np.percentile(surr_arr, 95)) if len(surr_arr) else float("nan")

    mean_abs_rho = float(np.mean(rho_abs_list)) if rho_abs_list else 0.0
    max_abs_jump = float(np.max(jump_abs_list)) if jump_abs_list else float("nan")
    is_smooth_monotone = (
        mean_abs_rho >= 0.85 and (not math.isfinite(max_abs_jump) or max_abs_jump < 2.0)
    )

    if math.isfinite(p_corr) and p_corr <= 0.05:
        if is_smooth_monotone:
            mv_verdict = "rejected_monotone_trend"
        elif math.isfinite(p_surr) and p_surr <= 0.05 and obs_comp >= 1.0:
            mv_verdict = "multivariate_break_confirmed"
        else:
            mv_verdict = "rejected_autocorrelated_null"
    else:
        mv_verdict = "no_multivariate_evidence"

    return {
        "status": "ok",
        "verdict": mv_verdict,
        "idx": best_idx,
        "control_value": float(x[best_idx]),
        "composite_effect": obs_comp,
        "p_permutation_scan_corrected": float(p_corr),
        "p_multivariate_surrogate": float(p_surr),
        "multivariate_surrogate_null": {
            "model": "cholesky_coupled_marriott_pope_ar1_arima110",
            "n_surrogates": int(len(surr_arr)),
            "p_surrogate": float(p_surr),
            "surrogate_p95": surr_p95,
            "mean_abs_cross_corr": mean_abs_cross,
            "mean_abs_spearman_rho": mean_abs_rho,
            "max_local_detrended_jump": max_abs_jump if math.isfinite(max_abs_jump) else None,
            "per_channel_models": {usable[k][0]: ch_models[k] for k in range(k_flux)},
            "per_channel_phi_mp": {usable[k][0]: round(ch_phi_mp[k], 4) for k in range(k_flux)},
            "per_channel_phi_simulated": {usable[k][0]: round(ch_phi_sim[k], 4) for k in range(k_flux)},
        },
        "window_used": w,
        "n_fluxes": k_flux,
        "flux_weights": {usable[k][0]: float(w_norm[k]) for k in range(k_flux)},
        "per_flux_cohen_d_at_threshold": per_flux_at_t0,
    }


def detect_multiple_thresholds(
    control: Any,
    target: Any,
    min_group: int = 4,
    min_seg_len: int = 40,
    min_cohen_d: float = 0.5,
    max_p_perm: float = 0.05,
    max_thresholds: int = 5,
    n_perm: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Iterative binary segmentation finding multiple significant mean-shift thresholds."""
    x = np.asarray(control, dtype=float)
    y = np.asarray(target, dtype=float)
    n = len(y)
    if n < min_seg_len:
        return {"status": "insufficient_data", "n_thresholds": 0, "thresholds": []}

    found: List[Dict[str, Any]] = []
    queue: List[Tuple[int, int]] = [(0, n)]
    step_seed = seed + 606

    while queue and len(found) < int(max_thresholds):
        # Process longest candidate segment first
        queue.sort(key=lambda seg: seg[1] - seg[0], reverse=True)
        lo, hi = queue.pop(0)
        seg_len = hi - lo
        if seg_len < min_seg_len:
            continue
        w = int(max(min_group, min(seg_len // 5, seg_len // 3)))
        if seg_len < 2 * w + 2:
            continue

        x_seg, y_seg = x[lo:hi], y[lo:hi]
        d_seg, local_idx = _scan_max_d(x_seg, y_seg, window=w, min_group=min_group)
        if local_idx is None or not math.isfinite(d_seg) or abs(d_seg) < min_cohen_d:
            continue

        p_seg, _, _ = scan_corrected_p(
            x_seg,
            y_seg,
            window=w,
            min_group=min_group,
            n_perm=n_perm,
            seed=step_seed,
        )
        step_seed += 1
        if not math.isfinite(p_seg) or p_seg > max_p_perm:
            continue

        global_idx = int(lo + local_idx)
        found.append(
            {
                "idx": global_idx,
                "control_value": float(x[global_idx]),
                "cohen_d": float(d_seg),
                "p_permutation_scan_corrected": float(p_seg),
                "window_used": w,
                "segment_start_idx": int(lo),
                "segment_end_idx": int(hi),
            }
        )
        if global_idx - lo >= min_seg_len:
            queue.append((lo, global_idx))
        if hi - global_idx >= min_seg_len:
            queue.append((global_idx, hi))

    found.sort(key=lambda item: item["control_value"])
    return {
        "status": "ok",
        "n_thresholds": len(found),
        "thresholds": found,
    }

# ==============================================================================
# MODULE: estimators.py  (sha256 431e6e429b932cbc36dee57f33065359f0070f24088f199affad277e1251d430)
# ==============================================================================
"""29 complexity, entropy, fractal, correlation, and topological estimators.

Includes bug fixes and vectorization over v7.1.5:
- Fixed ``est_lz_complexity`` (Kaspar-Schuster LZ76 algorithm; previous ``i > 0`` bug
  caused constant output ``log2(n)/n`` for every signal).
- Fixed ``est_boxcount`` (true 2D Minkowski-Bouligand polyline box counting in [1, 2]).
- Fixed ``est_higuchi`` (standard ``N_m = len(idx) - 1`` normalization and constant guard).
- Fixed ``est_hurst_rs`` (averaged R/S across all non-overlapping sub-blocks per scale).
- Fixed ``est_lyapunov_rosenstein`` (added Theiler temporal exclusion window).
- Removed dead duplicate ``est_danco`` definition; kept explicit NaN placeholder.
- Vectorized ``_mfdfa_q_spectrum``, ``est_dfa``, ``est_local_pca``, ``est_perm_entropy``,
  ``est_sample_entropy`` (via cKDTree), and shared visibility-graph adjacency in
  ``apply_estimators()``.
- Implemented true permutation-null calibration for ``compute_tlog()`` (P8).
"""


import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist



def _embed(x: Any, dim: int = 2, tau: int = 1) -> Optional[np.ndarray]:
    """Delay-embed a 1D series into shape (L, dim)."""
    xf = _finite(x)
    if len(xf) < (dim - 1) * tau + 2:
        return None
    n = len(xf)
    length = n - (dim - 1) * tau
    return np.column_stack([xf[i * tau : i * tau + length] for i in range(dim)])


def est_higuchi(x: Any, kmax: int = 10) -> float:
    """Higuchi fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 20 or np.ptp(xf) == 0.0:
        return float("nan")
    lk: List[float] = []
    ks_used: List[int] = []
    for k in range(1, min(kmax, n // 4) + 1):
        lm: List[float] = []
        for m in range(k):
            idx = np.arange(m, n, k)
            n_intervals = len(idx) - 1
            if n_intervals < 1:
                continue
            curve_len = float(np.sum(np.abs(np.diff(xf[idx]))))
            lm.append(curve_len * (n - 1) / (n_intervals * k * k))
        if lm:
            mean_lk = float(np.mean(lm))
            if mean_lk > 0.0:
                lk.append(mean_lk)
                ks_used.append(k)
    if len(lk) < 3:
        return float("nan")
    ks_arr = np.asarray(ks_used, dtype=float)
    return float(np.polyfit(np.log(1.0 / ks_arr), np.log(np.asarray(lk)), 1)[0])


def est_katz(x: Any) -> float:
    """Katz fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 10:
        return float("nan")
    length = float(np.sum(np.abs(np.diff(xf))))
    diam = float(np.max(np.abs(xf - xf[0])))
    if length <= 0.0 or diam <= 0.0:
        return float("nan")
    denom = math.log10(n) + math.log10(diam / length)
    if denom == 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(math.log10(n) / denom)


def est_petrosian(x: Any) -> float:
    """Petrosian fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 10 or np.ptp(xf) == 0.0:
        return float("nan")
    d = np.diff(np.sign(np.diff(xf)))
    n_delta = int(np.sum(d != 0))
    if n_delta == 0:
        return float("nan")
    return float(math.log10(n) / (math.log10(n) + math.log10(n / (n + 0.4 * n_delta))))


def est_sevcik(x: Any) -> float:
    """Sevcik fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 10 or np.ptp(xf) == 0.0:
        return float("nan")
    xn = (xf - np.min(xf)) / np.ptp(xf)
    yn = np.linspace(0.0, 1.0, n)
    length = float(np.sum(np.sqrt(np.diff(xn) ** 2 + np.diff(yn) ** 2)))
    if length <= 0.0:
        return float("nan")
    return float(1.0 + math.log(length) / math.log(2.0 * (n - 1)))


def est_boxcount(x: Any, scales: Sequence[int] = (2, 4, 8, 16)) -> float:
    """2D Minkowski-Bouligand box-counting dimension on normalized (t, x) curve."""
    xf = _finite(x)
    n = len(xf)
    ptp = float(np.ptp(xf))
    if n < 32 or ptp == 0.0:
        return float("nan")

    xn = (xf - np.min(xf)) / ptp
    counts: List[int] = []
    valid_scales: List[int] = []

    for s in scales:
        if s >= n // 2:
            continue
        bx = np.minimum(s - 1, (np.arange(n, dtype=float) / n * s).astype(int))
        by = np.minimum(s - 1, np.floor(xn * s).astype(int))
        # For each x-column, count all y-bins spanned including vertical continuity
        # between consecutive sample points so steep jumps cover intermediate boxes.
        n_boxes = 0
        for col in range(s):
            mask = bx == col
            if not np.any(mask):
                continue
            ys = by[mask]
            lo = int(np.min(ys))
            hi = int(np.max(ys))
            idx_first = int(np.argmax(mask))
            if idx_first > 0:
                prev_y = int(by[idx_first - 1])
                lo = min(lo, prev_y)
                hi = max(hi, prev_y)
            n_boxes += hi - lo + 1
        if n_boxes > 0:
            counts.append(n_boxes)
            valid_scales.append(s)

    if len(counts) < 2:
        return float("nan")
    return float(np.polyfit(np.log(np.asarray(valid_scales, dtype=float)), np.log(np.asarray(counts, dtype=float)), 1)[0])


def est_dfa(x: Any, scales: Sequence[int] = (4, 8, 16, 32)) -> float:
    """Detrended Fluctuation Analysis (order-1, vectorized)."""
    xf = _finite(x)
    n = len(xf)
    if n < 40 or np.ptp(xf) == 0.0:
        return float("nan")
    y = np.cumsum(xf - np.mean(xf))
    fs: List[float] = []
    sc: List[int] = []
    for s in scales:
        if s >= n // 2:
            continue
        m = n // s
        if m < 2:
            continue
        segs = y[: m * s].reshape(m, s)
        t = np.arange(s, dtype=float)
        tc = t - np.mean(t)
        denom = float(np.sum(tc * tc))
        ym = np.mean(segs, axis=1, keepdims=True)
        b = np.sum((segs - ym) * tc[None, :], axis=1, keepdims=True) / denom
        a = ym - b * np.mean(t)
        resid = segs - (a + b * t[None, :])
        rms = float(np.sqrt(np.mean(resid * resid)))
        if rms > 0.0:
            fs.append(rms)
            sc.append(s)
    if len(fs) < 2:
        return float("nan")
    return float(np.polyfit(np.log(np.asarray(sc, dtype=float)), np.log(np.asarray(fs, dtype=float)), 1)[0])


def est_hurst_rs(x: Any) -> float:
    """Rescaled range (R/S) Hurst exponent averaged across non-overlapping blocks."""
    xf = _finite(x)
    n = len(xf)
    if n < 20 or np.ptp(xf) == 0.0:
        return float("nan")
    vals: List[Tuple[int, float]] = []
    for size in sorted({max(8, n // 8), max(8, n // 4), max(8, n // 2), n}):
        if size < 8 or size > n:
            continue
        n_blocks = n // size
        rs_blocks: List[float] = []
        for b in range(n_blocks):
            seg = xf[b * size : (b + 1) * size]
            s = float(np.std(seg, ddof=1))
            if s <= 0.0:
                continue
            dev = np.cumsum(seg - np.mean(seg))
            r = float(np.ptp(dev))
            if r > 0.0:
                rs_blocks.append(r / s)
        if rs_blocks:
            vals.append((size, float(np.mean(rs_blocks))))
    if len(vals) < 2:
        return float("nan")
    return float(np.polyfit(np.log([v[0] for v in vals]), np.log([v[1] for v in vals]), 1)[0])


def est_sample_entropy(x: Any, m: int = 2, r_frac: float = 0.2) -> float:
    """Sample entropy computed via cKDTree (Chebyshev metric) in C."""
    xf = _finite(x)
    n = len(xf)
    if n < 30:
        return float("nan")
    sd = float(np.std(xf, ddof=1))
    r = r_frac * sd
    if r <= 0.0 or not math.isfinite(r):
        return float("nan")

    def _phi(mm: int) -> float:
        emb = np.lib.stride_tricks.sliding_window_view(xf, mm)
        k_len = len(emb)
        if k_len < 2:
            return 0.0
        tree = cKDTree(emb)
        n_pairs = len(tree.query_pairs(r, p=np.inf))
        return (2.0 * n_pairs) / (k_len * (k_len - 1))

    a, b = _phi(m), _phi(m + 1)
    if a <= 0.0 or b <= 0.0:
        return float("nan")
    return float(-math.log(b / a))


def est_perm_entropy(x: Any, order: int = 3, tau: int = 1) -> float:
    """Normalized permutation entropy (vectorized ordinal encoding)."""
    xf = _finite(x)
    n = len(xf)
    span = (order - 1) * tau + 1
    if n < 30 or n < span:
        return float("nan")

    win = np.lib.stride_tricks.sliding_window_view(xf, span)[:, ::tau]
    ranks = np.argsort(np.argsort(win, axis=1, kind="stable"), axis=1)
    powers = (order ** np.arange(order - 1, -1, -1, dtype=np.int64))
    codes = ranks @ powers
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / float(np.sum(counts))
    probs = probs[probs > 0.0]
    if len(probs) == 0:
        return float("nan")
    return float(-np.sum(probs * np.log(probs)) / math.log(math.factorial(order)))


def est_spectral_beta(x: Any) -> float:
    """Spectral exponent beta from log-log power spectrum slope."""
    xf = _finite(x)
    n = len(xf)
    if n < 32 or np.ptp(xf) == 0.0:
        return float("nan")
    spec = np.abs(np.fft.rfft(xf - np.mean(xf))) ** 2
    freq = np.fft.rfftfreq(n)[1:]
    spec = spec[1:]
    mask = (freq > 0.0) & (spec > 0.0)
    if int(np.sum(mask)) < 5:
        return float("nan")
    return float(-np.polyfit(np.log(freq[mask]), np.log(spec[mask]), 1)[0])


def est_lz_complexity(x: Any) -> float:
    """Normalized Lempel-Ziv (LZ76, Kaspar & Schuster 1987) complexity on median-binarized series."""
    xf = _finite(x)
    n = len(xf)
    if n < 20 or np.ptp(xf) == 0.0:
        return float("nan")
    med = float(np.median(xf))
    s = "".join("1" if v > med else "0" for v in xf)

    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return float(c / (n / max(math.log2(n), 1e-9)))


def est_autocorr1(x: Any) -> float:
    """Lag-1 Pearson autocorrelation."""
    xf = _finite(x)
    if len(xf) < 10 or np.std(xf) == 0.0:
        return float("nan")
    return float(np.corrcoef(xf[:-1], xf[1:])[0, 1])


def est_skew(x: Any) -> float:
    """Sample skewness."""
    xf = _finite(x)
    if len(xf) < 5 or np.std(xf) == 0.0:
        return float("nan")
    m, s = float(np.mean(xf)), float(np.std(xf))
    return float(np.mean(((xf - m) / s) ** 3))


def est_kurtosis(x: Any) -> float:
    """Excess kurtosis."""
    xf = _finite(x)
    if len(xf) < 5 or np.std(xf) == 0.0:
        return float("nan")
    m, s = float(np.mean(xf)), float(np.std(xf))
    return float(np.mean(((xf - m) / s) ** 4) - 3.0)


def est_corr_dim_d2(x: Any, dim: int = 2) -> float:
    """Correlation dimension D2 estimator."""
    xf = _finite(x)
    if len(xf) < 50:
        return float("nan")
    emb = _embed(xf, dim=dim)
    if emb is None:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]
    d = pdist(emb)
    d = d[d > 0.0]
    if len(d) < 10:
        return float("nan")
    rs = np.percentile(d, [10, 25, 50, 75])
    if np.any(rs <= 0.0) or len(np.unique(rs)) < 2:
        return float("nan")
    cs = [float(np.mean(d < r)) for r in rs]
    if any(c <= 0.0 for c in cs):
        return float("nan")
    return float(np.polyfit(np.log(rs), np.log(cs), 1)[0])


def est_levina_bickel(x: Any, k: int = 10) -> float:
    """Levina-Bickel MLE intrinsic dimension estimator."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=2)
    if emb is None or len(emb) <= k + 1:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]
    dist_mat = np.sort(cdist(emb, emb), axis=1)[:, 1 : k + 1]
    dist_mat = np.maximum(dist_mat, 1e-12)
    vals = np.mean(np.log(dist_mat[:, -1:] / dist_mat[:, :-1]), axis=1)
    vals = vals[vals > 0.0]
    if len(vals) == 0:
        return float("nan")
    return float(1.0 / np.mean(vals))


def est_pca_participation(x: Any, dim: int = 3) -> float:
    """Global PCA participation ratio."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=dim)
    if emb is None:
        return float("nan")
    w = np.linalg.eigvalsh(np.cov(emb.T))
    w = w[w > 0.0]
    if len(w) == 0:
        return float("nan")
    p = w / np.sum(w)
    return float(1.0 / np.sum(p ** 2))


def est_information_d1(x: Any, dim: int = 2, bins: int = 8) -> float:
    """Normalized 2D phase-space Shannon entropy proxy (D1-style)."""
    xf = _finite(x)
    if len(xf) < 50 or np.ptp(xf) == 0.0:
        return float("nan")
    emb = _embed(xf, dim=dim)
    if emb is None:
        return float("nan")
    hist, _ = np.histogramdd(emb, bins=bins)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist.ravel() / tot
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)) / math.log(bins))


def est_two_nn(x: Any) -> float:
    """Two-NN intrinsic dimension estimator."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=2)
    if emb is None:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]
    d = np.sort(cdist(emb, emb), axis=1)[:, 1:3]
    ratio = d[:, 1] / np.maximum(d[:, 0], 1e-12)
    ratio = ratio[np.isfinite(ratio) & (ratio > 1.0)]
    if len(ratio) < 10:
        return float("nan")
    return float(1.0 / np.mean(np.log(ratio)))


def est_lyapunov_rosenstein(x: Any, dim: int = 2, tau: int = 1, max_t: int = 10) -> float:
    """Rosenstein largest Lyapunov exponent estimator with Theiler window."""
    xf = _finite(x)
    if len(xf) < 60 or np.ptp(xf) == 0.0:
        return float("nan")
    emb = _embed(xf, dim=dim, tau=tau)
    if emb is None or len(emb) < max_t + 8:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]

    m = len(emb)
    dist_mat = cdist(emb, emb)
    theiler = max(2, min(10, m // 15))
    idx_grid = np.arange(m)
    mask_theiler = np.abs(idx_grid[:, None] - idx_grid[None, :]) <= theiler
    dist_mat[mask_theiler] = np.inf
    nn = np.argmin(dist_mat, axis=1)

    divs: List[float] = []
    for t in range(1, max_t + 1):
        valid = np.arange(m - t)
        keep = nn[valid] + t < m
        if not np.any(keep):
            continue
        i_ok = valid[keep]
        j_ok = nn[i_ok]
        diffs = emb[i_ok + t] - emb[j_ok + t]
        norms = np.linalg.norm(diffs, axis=1)
        divs.append(float(np.mean(np.log(np.maximum(norms, 1e-12)))))
    if len(divs) < 3:
        return float("nan")
    return float(np.polyfit(np.arange(1, len(divs) + 1, dtype=float), np.asarray(divs), 1)[0])


def est_grassberger_procaccia(x: Any, dims: Tuple[int, ...] = (2, 3, 4), tau: int = 1) -> float:
    """Grassberger-Procaccia multi-dimension correlation exponent."""
    xf = _finite(x)
    if len(xf) < 60:
        return float("nan")
    cs: List[float] = []
    for dim in dims:
        emb = _embed(xf, dim=dim, tau=tau)
        if emb is None or len(emb) < 30:
            continue
        if len(emb) > 250:
            emb = emb[np.linspace(0, len(emb) - 1, 250).astype(int)]
        d = pdist(emb)
        d = d[d > 0.0]
        if len(d) < 100:
            continue
        radii = np.quantile(d, [0.05, 0.08, 0.12, 0.18, 0.25])
        corr = np.array([np.mean(d < r) for r in radii])
        good = (corr > 0.0) & np.isfinite(corr) & (radii > 0.0)
        if int(np.sum(good)) >= 3 and len(np.unique(radii[good])) >= 2:
            slope = float(np.polyfit(np.log(radii[good]), np.log(corr[good]), 1)[0])
            cs.append(slope)
    return float(np.median(cs)) if cs else float("nan")


def _natural_visibility_adjacency(x: Any, max_n: int = 240) -> Optional[List[Set[int]]]:
    """Construct natural visibility graph adjacency list."""
    xf = _finite(x)
    if len(xf) < 8:
        return None
    if len(xf) > max_n:
        xf = xf[np.linspace(0, len(xf) - 1, max_n).astype(int)]
    n = len(xf)
    adj: List[Set[int]] = [set() for _ in range(n)]
    for i in range(n - 1):
        adj[i].add(i + 1)
        adj[i + 1].add(i)
    for i in range(n - 2):
        slope = -np.inf
        xi = xf[i]
        for j in range(i + 2, n):
            cur = (xf[j] - xi) / (j - i)
            if cur > slope:
                adj[i].add(j)
                adj[j].add(i)
                slope = cur
    return adj


def _visibility_tail_from_adj(adj: Optional[List[Set[int]]]) -> float:
    if adj is None:
        return float("nan")
    deg = np.asarray([len(a) for a in adj], dtype=float)
    deg = deg[deg > 0.0]
    if len(deg) < 8:
        return float("nan")
    vals = np.sort(deg)
    tail = vals[max(0, int(0.6 * len(vals))) :]
    if len(tail) < 4 or np.all(tail == tail[0]) or tail.min() <= 0.0:
        return float("nan")
    denom = float(np.sum(np.log(tail / tail.min())))
    if denom <= 0.0:
        return float("nan")
    return float(1.0 + len(tail) / denom)


def _graph_cluster_from_adj(adj: Optional[List[Set[int]]]) -> float:
    if adj is None:
        return float("nan")
    vals: List[float] = []
    for nei in adj:
        k = len(nei)
        if k < 2:
            continue
        links = sum(len(nei & adj[a]) for a in nei) // 2
        vals.append(2.0 * links / (k * (k - 1)))
    return float(np.mean(vals)) if vals else float("nan")


def est_visibility_graph(x: Any) -> float:
    """Degree-tail power-law exponent of the natural visibility graph."""
    return _visibility_tail_from_adj(_natural_visibility_adjacency(x))


def est_graph_cluster(x: Any) -> float:
    """Mean local clustering coefficient of the natural visibility graph."""
    return _graph_cluster_from_adj(_natural_visibility_adjacency(x))


def est_fisher_dimension(x: Any, bins: int = 16) -> float:
    """Effective informational perplexity exp(H) of the empirical distribution."""
    xf = _finite(x)
    if len(xf) < 20 or np.std(xf) == 0.0:
        return float("nan")
    hist, _ = np.histogram(xf, bins=bins, density=True)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist / tot
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p)))) if len(p) else float("nan")


def est_local_pca(x: Any, dim: int = 5, k: int = 20) -> float:
    """Local k-NN PCA participation ratio (batched NumPy eigvalsh)."""
    xf = _finite(x)
    emb = _embed(xf, dim=dim)
    if emb is None or len(emb) < k + 2:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]

    n_pts = len(emb)
    k_eff = min(k, n_pts - 1)
    dist_mat = cdist(emb, emb)
    np.fill_diagonal(dist_mat, np.inf)
    nn_idx = np.argpartition(dist_mat, k_eff, axis=1)[:, :k_eff]  # (n_pts, k_eff)
    neighbors = emb[nn_idx]  # (n_pts, k_eff, dim)
    centered = neighbors - np.mean(neighbors, axis=1, keepdims=True)
    covs = np.einsum("nki,nkj->nij", centered, centered) / max(k_eff - 1, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(covs), 0.0)
    sums = np.sum(eigvals, axis=1)
    valid = sums > 0.0
    if not np.any(valid):
        return float("nan")
    q = eigvals[valid] / sums[valid, None]
    pr = 1.0 / np.sum(q * q, axis=1)
    return float(np.median(pr))


def est_h0_union_find(x: Any) -> float:
    """Autonomous H0 persistent-homology scaling dimension via union-find (no external deps).

    Estimates scaling exponent d in N(eps) ~ eps^{-d} over 3D Takens embedding connected-component
    death scales (extracted from Voie 1 v6.5.0). Blind 26-series replication vs IAAFT: 0/13 FPR, 3/13 TPR.
    """
    xf = _finite(x)
    if len(xf) < 25 or float(np.std(xf)) <= 1e-12:
        return float("nan")
    z = (xf - float(np.mean(xf))) / float(np.std(xf))
    emb = _embed(z, dim=3, tau=1)
    if emb is None or len(emb) < 20:
        return float("nan")
    if len(emb) > 64:
        emb = emb[np.linspace(0, len(emb) - 1, 64).astype(int)]
    n = len(emb)
    diff = emb[:, None, :] - emb[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(n, k=1)
    dvec = dist[iu]
    finite = dvec[np.isfinite(dvec) & (dvec > 0.0)]
    if len(finite) < 20:
        return float("nan")
    np.fill_diagonal(dist, np.inf)
    nn = np.min(dist, axis=1)
    nn = nn[np.isfinite(nn) & (nn > 0.0)]
    if len(nn) < 8:
        return float("nan")
    r_min = float(np.quantile(nn, 0.25))
    r_max = float(np.quantile(finite, 0.12))
    if not math.isfinite(r_min) or r_min <= 0.0:
        return float("nan")
    if r_max <= r_min * 1.05:
        r_max = float(np.quantile(finite, 0.25))
    if r_max <= r_min:
        return float("nan")
    radii = np.unique(np.geomspace(r_min, r_max, 7))
    order = np.argsort(dvec)
    edges_i, edges_j, edges_d = iu[0][order], iu[1][order], dvec[order]

    parent = list(range(n))
    rank = [0] * n

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    comp = n
    ei = 0
    xs: List[float] = []
    ys: List[float] = []
    for r in radii:
        while ei < len(edges_d) and edges_d[ei] <= r:
            if union(int(edges_i[ei]), int(edges_j[ei])):
                comp -= 1
            ei += 1
        if r > 1e-12 and comp >= 2:
            xs.append(math.log(1.0 / float(r)))
            ys.append(math.log(float(comp)))
    if len(xs) < 3:
        return float("nan")
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    if float(np.std(xa)) <= 1e-12:
        return float("nan")
    slope, intercept = np.polyfit(xa, ya, 1)
    ss_res = float(np.sum((ya - (slope * xa + intercept)) ** 2))
    ss_tot = float(np.sum((ya - float(np.mean(ya))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    if not math.isfinite(slope) or r2 < 0.2:
        return float("nan")
    return float(np.clip(slope, 0.0, 12.0))


def est_persistent_homology(x: Any) -> float:
    """Persistent homology summary: Ripser 0D/1D persistent entropy if installed, else autonomous H0_UnionFind."""
    xf = _finite(x)
    if len(xf) < 20:
        return float("nan")
    try:
        from ripser import ripser  # type: ignore
    except ImportError:
        return est_h0_union_find(xf)

    emb = _embed(xf, dim=2)
    if emb is None:
        return float("nan")
    if len(emb) > 250:
        emb = emb[np.linspace(0, len(emb) - 1, 250).astype(int)]
    dgms = ripser(emb, maxdim=1)["dgms"]
    lifetimes: List[float] = []
    for dgm in dgms:
        if len(dgm):
            life = dgm[:, 1] - dgm[:, 0]
            life = life[np.isfinite(life) & (life > 0.0)]
            lifetimes.extend(life.tolist())
    if len(lifetimes) < 2:
        return float("nan")
    q = np.asarray(lifetimes, dtype=float)
    q = q / np.sum(q)
    return float(-np.sum(q * np.log(q)))


def _mfdfa_q_spectrum(x: Any, q_values: Sequence[float]) -> Optional[np.ndarray]:
    """Vectorized multifractal DFA generalized Hurst spectrum h(q)."""
    xf = _finite(x)
    n = len(xf)
    if n < 80 or np.std(xf) == 0.0:
        return None
    y = np.cumsum(xf - np.mean(xf))
    scales = sorted(
        {
            max(8, n // 32),
            max(10, n // 16),
            max(12, n // 8),
            max(16, n // 4),
        }
    )
    scales = [v for v in scales if v < n // 2]
    if len(scales) < 3:
        return None

    # Compute local segment variances ONCE per scale, then evaluate all q values
    vars_by_scale: List[Tuple[int, np.ndarray]] = []
    for scale in scales:
        m = n // scale
        if m < 2:
            continue
        t = np.arange(scale, dtype=float)
        tc = t - np.mean(t)
        denom = float(np.sum(tc * tc))
        segs_f = y[: m * scale].reshape(m, scale)
        segs_b = y[n - m * scale :].reshape(m, scale)
        segs = np.vstack([segs_f, segs_b])
        ym = np.mean(segs, axis=1, keepdims=True)
        b = np.sum((segs - ym) * tc[None, :], axis=1, keepdims=True) / denom
        a = ym - b * np.mean(t)
        resid = segs - (a + b * t[None, :])
        local_var = np.mean(resid * resid, axis=1)
        local_var = local_var[local_var > 0.0]
        if len(local_var) >= 4:
            vars_by_scale.append((scale, local_var))

    if len(vars_by_scale) < 3:
        return None

    hq: List[float] = []
    for q in q_values:
        fs: List[float] = []
        ss: List[int] = []
        for scale, a_var in vars_by_scale:
            if q != 0:
                f_val = float((np.mean(a_var ** (q / 2.0))) ** (1.0 / q))
            else:
                f_val = float(np.exp(0.5 * np.mean(np.log(a_var))))
            if f_val > 0.0 and math.isfinite(f_val):
                fs.append(f_val)
                ss.append(scale)
        if len(fs) >= 3:
            hq.append(float(np.polyfit(np.log(np.asarray(ss, dtype=float)), np.log(np.asarray(fs)), 1)[0]))
        else:
            hq.append(float("nan"))
    return np.asarray(hq, dtype=float)


def est_mfa(x: Any) -> float:
    """Multifractal Hurst-exponent width h(q_max) - h(q_min)."""
    h = _mfdfa_q_spectrum(x, [-4.0, -2.0, 0.0, 2.0, 4.0])
    if h is None or int(np.sum(np.isfinite(h))) < 3:
        return float("nan")
    return float(np.nanmax(h) - np.nanmin(h))


def est_mfdfa_spectrum(x: Any) -> float:
    """Width of multifractal scaling exponent tau(q) = q*h(q) - 1."""
    q = np.asarray([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0], dtype=float)
    h = _mfdfa_q_spectrum(x, q)
    if h is None or int(np.sum(np.isfinite(h))) < 4:
        return float("nan")
    tau = q * h - 1.0
    good = np.isfinite(tau)
    return float(np.nanmax(tau[good]) - np.nanmin(tau[good]))


def est_danco(x: Any, k: int = 6) -> float:
    """Angular-corrected MLE intrinsic dimension (DANCo-style, embedded dim=5)."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=5)
    if emb is None or len(emb) < k + 8:
        return float("nan")
    if len(emb) > 160:
        emb = emb[np.linspace(0, len(emb) - 1, 160).astype(int)]
    n_p = len(emb)
    kk = min(k, n_p - 1)
    dmat = cdist(emb, emb)
    np.fill_diagonal(dmat, np.inf)
    nn_idx = np.argpartition(dmat, kth=kk - 1, axis=1)[:, :kk]
    nd = np.take_along_axis(dmat, nn_idx, axis=1)
    order = np.argsort(nd, axis=1)
    nn_idx = np.take_along_axis(nn_idx, order, axis=1)
    nd = np.take_along_axis(nd, order, axis=1)
    ok = (nd[:, 0] > 1e-12) & np.isfinite(nd[:, -1])
    if int(np.sum(ok)) < 10:
        return float("nan")
    ratios = np.log(nd[ok, -1:] / np.maximum(nd[ok, :-1], 1e-12))
    means = np.mean(ratios, axis=1)
    means = means[means > 0.0]
    if len(means) < 10:
        return float("nan")
    d_mle = float(np.mean(1.0 / means))
    v1 = emb[nn_idx[:, 0]] - emb
    v2 = emb[nn_idx[:, 1]] - emb
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-12) & (n2 > 1e-12)
    if int(np.sum(valid)) >= 10:
        cos_v = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
        mean_cos2 = float(np.mean(cos_v ** 2))
        if mean_cos2 > 1e-8:
            d_ang = 1.0 / mean_cos2
            d_val = 2.0 / (1.0 / d_mle + 1.0 / d_ang) if d_ang < d_mle else d_mle
            return float(min(d_val, float(emb.shape[1])))
    return float(min(d_mle, float(emb.shape[1])))


ESTIMATORS: List[Tuple[str, Callable[[Any], float], bool]] = [
    ("Higuchi", est_higuchi, True),
    ("DFA", est_dfa, True),
    ("Katz", est_katz, True),
    ("Hurst", est_hurst_rs, False),
    ("SampleEn", est_sample_entropy, False),
    ("Petrosian", est_petrosian, True),
    ("Sevcik", est_sevcik, True),
    ("BoxCounting", est_boxcount, True),
    ("PermutationEntropy", est_perm_entropy, False),
    ("CorrelationD2", est_corr_dim_d2, True),
    ("GrassbergerProcaccia", est_grassberger_procaccia, True),
    ("InformationD1", est_information_d1, True),
    ("LevinaBickel", est_levina_bickel, True),
    ("TwoNN", est_two_nn, True),
    ("PCA_Participation", est_pca_participation, True),
    ("LyapunovRosenstein", est_lyapunov_rosenstein, False),
    ("SpectralBeta", est_spectral_beta, False),
    ("KolmogorovLZ", est_lz_complexity, False),
    ("VisibilityGraph", est_visibility_graph, False),
    ("Danco", est_danco, True),
    ("FisherDimension", est_fisher_dimension, False),
    ("LocalPCA", est_local_pca, True),
    ("GraphCluster", est_graph_cluster, False),
    ("PersistentHomology", est_persistent_homology, False),
    ("MFA", est_mfa, False),
    ("MFDFASpectrum", est_mfdfa_spectrum, False),
    ("Autocorr1", est_autocorr1, False),
    ("Skewness", est_skew, False),
    ("Kurtosis", est_kurtosis, False),
]
assert len(ESTIMATORS) == 29

DIMENSION_NAMES: Set[str] = {n for n, _, d in ESTIMATORS if d}


def _unique_estimators() -> List[Tuple[str, Callable[[Any], float], bool]]:
    """Return deduplicated estimators by underlying callable name."""
    seen: Set[str] = set()
    out: List[Tuple[str, Callable[[Any], float], bool]] = []
    for name, fn, is_dim in ESTIMATORS:
        key = getattr(fn, "__name__", str(fn))
        if key in seen:
            continue
        seen.add(key)
        out.append((name, fn, is_dim))
    return out


UNIQUE_ESTIMATORS = _unique_estimators()
UNIQUE_DIMENSION_NAMES: Set[str] = {n for n, _, d in UNIQUE_ESTIMATORS if d}


_SHARED_AGENT_ORCH: Optional["MultiAgentOrchestrator"] = None


def apply_estimators(series: Any) -> Dict[str, float]:
    """Evaluate all 29 estimators via SharedSignalContext + EstimatorAgents (zero duplicate O(N^2) work)."""
    global _SHARED_AGENT_ORCH
    if _SHARED_AGENT_ORCH is None:
        _SHARED_AGENT_ORCH = MultiAgentOrchestrator(max_workers=2)
    ctx = SharedSignalContext(series)
    out: Dict[str, float] = {}
    for name, agent in _SHARED_AGENT_ORCH.agents.items():
        res = agent.run(ctx)
        # Preserve raw alpha convention for DFA in L5 if needed, while Voie 2 uses 2-alpha
        if name == "DFA" and res.status in ("ok", "out_of_expected_range"):
            out[name] = _safe_float(2.0 - res.value)
        else:
            out[name] = _safe_float(res.value)
    return out


def apply_dimension_estimators(series: Any) -> Dict[str, float]:
    """Evaluate unique dimension estimators via the unified SharedSignalContext + Agent engine."""
    all_est = apply_estimators(series)
    return {name: all_est.get(name, float("nan")) for name in UNIQUE_DIMENSION_NAMES}


def compute_tlog(
    est: Dict[str, float],
    n: int,
    series: Any = None,
    n_perm: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute T_log complexity diagnostic calibrated against its permutation null (P8).

    When ``series`` is provided, ``d_median`` is calibrated against ``n_perm`` temporal
    permutations of ``series`` (preserving marginal distribution while breaking order):
        t_log = (d_median - d_null_median) * log(n)
        z_score = (d_median - d_null_median) / max(d_null_std, 1e-6)
    If ``series`` is omitted, falls back to uncalibrated ``d_median`` summary with
    ``t_log = NaN`` (no magic domain reference constant).
    """
    seen_fn: Set[str] = set()
    dims: List[float] = []
    for name, fn, is_dim in ESTIMATORS:
        if not is_dim:
            continue
        key = getattr(fn, "__name__", str(fn))
        if key in seen_fn:
            continue
        seen_fn.add(key)
        v = est.get(name, float("nan"))
        if math.isfinite(v):
            dims.append(float(v))

    if not dims or n <= 1:
        return {
            "t_log": float("nan"),
            "d_median": float("nan"),
            "d_null_median": float("nan"),
            "d_null_std": float("nan"),
            "z_score": float("nan"),
            "p_permutation": float("nan"),
            "n_dimension_estimators": 0,
            "calibrated": False,
            "note": "not computable — diagnostic only",
        }

    d_med = float(np.median(dims))
    if series is None or n_perm < 1:
        return {
            "t_log": float("nan"),
            "d_median": d_med,
            "d_null_median": float("nan"),
            "d_null_std": float("nan"),
            "z_score": float("nan"),
            "p_permutation": float("nan"),
            "n_dimension_estimators": len(dims),
            "calibrated": False,
            "note": "uncalibrated (pass series for permutation-null calibration) — diagnostic only",
        }

    xf = _finite(series)
    rng = np.random.default_rng(seed)
    null_medians: List[float] = []
    for _ in range(int(n_perm)):
        perm = rng.permutation(xf)
        perm_dims = [v for v in apply_dimension_estimators(perm).values() if math.isfinite(v)]
        if perm_dims:
            null_medians.append(float(np.median(perm_dims)))

    if len(null_medians) < 3:
        return {
            "t_log": float("nan"),
            "d_median": d_med,
            "d_null_median": float("nan"),
            "d_null_std": float("nan"),
            "z_score": float("nan"),
            "p_permutation": float("nan"),
            "n_dimension_estimators": len(dims),
            "calibrated": False,
            "note": "permutation null insufficient — diagnostic only",
        }

    null_arr = np.asarray(null_medians, dtype=float)
    d_null_med = float(np.median(null_arr))
    d_null_std = float(np.std(null_arr, ddof=1))
    delta = d_med - d_null_med
    t_log_cal = float(delta * math.log(n))
    z_score = float(delta / max(d_null_std, 1e-6))
    p_perm = float((1 + np.sum(np.abs(null_arr - d_null_med) >= abs(delta))) / (len(null_arr) + 1))

    return {
        "t_log": t_log_cal,
        "d_median": d_med,
        "d_null_median": d_null_med,
        "d_null_std": d_null_std,
        "z_score": z_score,
        "p_permutation": p_perm,
        "n_dimension_estimators": len(dims),
        "calibrated": True,
        "note": "permutation-calibrated diagnostic only, never proof",
    }

# ==============================================================================
# MODULE: diagnostics.py  (sha256 147b7dc2bb340319f3c414e11fb2c98d417808973b352923dbae8629b6575430)
# ==============================================================================
"""Optional segmented estimator validation suite (rolling trajectories, Step 1-4 tests, MC)."""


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

# ==============================================================================
# MODULE: falsification.py  (sha256 60f1d6c9c0804a785c59981e9ea4623897ceb773d78feb948b447fa9256f5e05)
# ==============================================================================
"""Falsification suite, walk-forward validation, and conservative evidence grading."""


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

# ==============================================================================
# MODULE: levels.py  (sha256 3a2a84cc75154ba816ce988c2826b2485dfb5ffdc6a8a4d514203d479f492fcf)
# ==============================================================================
"""Universal Levels L1..L7 and segmented estimator interaction maps."""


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

# ==============================================================================
# MODULE: report_html.py  (sha256 09206536c973107a45d729358d914435b1482cbcb75e28a9db7db3d4cd33c2f4)
# ==============================================================================
"""Self-contained interactive HTML report generator for UNIVERSAL_LOG."""


import html
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _is_finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt(val: Any, fmt_spec: str = ".4g", fallback: str = "N/A") -> str:
    if not _is_finite(val):
        return fallback
    return format(float(val), fmt_spec)


def _downsample_xy(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 800,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic min-max bucket downsampling preserving spikes and endpoints."""
    n = len(x)
    if n <= max_points or max_points < 4:
        return x, y
    n_buckets = max(2, max_points // 2)
    edges = np.linspace(0, n, n_buckets + 1, dtype=int)
    keep: List[int] = [0]
    for i in range(n_buckets):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            continue
        seg = y[a:b]
        fin = np.where(np.isfinite(seg))[0]
        if len(fin) == 0:
            continue
        i_min = a + int(fin[int(np.argmin(seg[fin]))])
        i_max = a + int(fin[int(np.argmax(seg[fin]))])
        for idx in sorted({i_min, i_max}):
            if idx != keep[-1]:
                keep.append(idx)
    if keep[-1] != n - 1:
        keep.append(n - 1)
    idx_arr = np.asarray(keep, dtype=int)
    return x[idx_arr], y[idx_arr]


def _series_svg(
    ctrl: np.ndarray,
    vals: np.ndarray,
    *,
    svg_id: str,
    title: str,
    control_name: str,
    y_label: str,
    t0_val: Optional[float],
    cascade_marks: List[Tuple[str, float]],
    mean_pre: Optional[float] = None,
    mean_post: Optional[float] = None,
    stroke_color: str = "#1d4ed8",
) -> str:
    mask = np.isfinite(ctrl) & np.isfinite(vals)
    if int(np.sum(mask)) < 2:
        return f"<div class='empty-box'>Insufficient finite points for {_esc(title)}</div>"

    cx = np.asarray(ctrl[mask], dtype=float)
    cy = np.asarray(vals[mask], dtype=float)
    order = np.argsort(cx, kind="mergesort")
    cx, cy = cx[order], cy[order]
    dx, dy = _downsample_xy(cx, cy, max_points=800)

    width, height = 920.0, 310.0
    pad_l, pad_r, pad_t, pad_b = 64.0, 24.0, 28.0, 40.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xmin, xmax = float(np.min(cx)), float(np.max(cx))
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin, ymax = float(np.min(cy)), float(np.max(cy))
    if ymax <= ymin:
        ymin -= 1.0
        ymax += 1.0
    ymargin = 0.08 * (ymax - ymin)
    ymin -= ymargin
    ymax += ymargin

    def sx(v: float) -> float:
        return pad_l + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return pad_t + (ymax - v) / (ymax - ymin) * ph

    pts = " ".join(f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(dx, dy))
    area_pts = (
        f"{sx(float(dx[0])):.2f},{(pad_t + ph):.2f} "
        + pts
        + f" {sx(float(dx[-1])):.2f},{(pad_t + ph):.2f}"
    )

    grid_lines: List[str] = []
    for k in range(5):
        frac = k / 4.0
        yg = pad_t + frac * ph
        yval = ymax - frac * (ymax - ymin)
        grid_lines.append(
            f"<line x1='{pad_l:.1f}' y1='{yg:.1f}' x2='{(width - pad_r):.1f}' y2='{yg:.1f}' "
            f"stroke='#e2e8f0' stroke-width='1'/>"
            f"<text x='{(pad_l - 8):.1f}' y='{(yg + 4):.1f}' text-anchor='end' "
            f"class='svg-tick'>{_fmt(yval, '.3g')}</text>"
        )
    for k in range(6):
        frac = k / 5.0
        xg = pad_l + frac * pw
        xval = xmin + frac * (xmax - xmin)
        grid_lines.append(
            f"<line x1='{xg:.1f}' y1='{pad_t:.1f}' x2='{xg:.1f}' y2='{(height - pad_b):.1f}' "
            f"stroke='#f1f5f9' stroke-width='1'/>"
            f"<text x='{xg:.1f}' y='{(height - pad_b + 16):.1f}' text-anchor='middle' "
            f"class='svg-tick'>{_fmt(xval, '.4g')}</text>"
        )

    means_svg = ""
    if _is_finite(t0_val) and xmin <= float(t0_val) <= xmax:
        xt0 = sx(float(t0_val))
        if _is_finite(mean_pre):
            ypre = max(pad_t, min(pad_t + ph, sy(float(mean_pre))))
            means_svg += (
                f"<line x1='{pad_l:.1f}' y1='{ypre:.1f}' x2='{xt0:.1f}' y2='{ypre:.1f}' "
                f"stroke='#0284c7' stroke-width='1.8' stroke-dasharray='6,4'/>"
            )
        if _is_finite(mean_post):
            ypost = max(pad_t, min(pad_t + ph, sy(float(mean_post))))
            means_svg += (
                f"<line x1='{xt0:.1f}' y1='{ypost:.1f}' x2='{(width - pad_r):.1f}' y2='{ypost:.1f}' "
                f"stroke='#ea580c' stroke-width='1.8' stroke-dasharray='6,4'/>"
            )

    cascade_svg = ""
    label_offsets = {"T-2": 12, "T-1": 24, "T+1": 24, "T+2": 12}
    for label, cval in cascade_marks:
        if _is_finite(cval) and xmin <= float(cval) <= xmax:
            xc = sx(float(cval))
            dy_off = label_offsets.get(label, 14)
            cascade_svg += (
                f"<line x1='{xc:.1f}' y1='{pad_t:.1f}' x2='{xc:.1f}' y2='{(height - pad_b):.1f}' "
                f"stroke='#94a3b8' stroke-width='1.2' stroke-dasharray='3,3'/>"
                f"<text x='{(xc + 3):.1f}' y='{(pad_t + dy_off):.1f}' class='svg-cas'>{_esc(label)}</text>"
            )

    t0_svg = ""
    if _is_finite(t0_val) and xmin <= float(t0_val) <= xmax:
        xt0 = sx(float(t0_val))
        t0_svg = (
            f"<line x1='{xt0:.1f}' y1='{(pad_t - 4):.1f}' x2='{xt0:.1f}' y2='{(height - pad_b):.1f}' "
            f"stroke='#dc2626' stroke-width='2.3'/>"
            f"<rect x='{min(width - pad_r - 92, max(pad_l, xt0 - 46)):.1f}' y='4' width='92' height='19' rx='4' fill='#dc2626'/>"
            f"<text x='{min(width - pad_r - 46, max(pad_l + 46, xt0)):.1f}' y='17' text-anchor='middle' "
            f"fill='#ffffff' font-size='11' font-weight='700'>T0={_fmt(t0_val, '.4g')}</text>"
        )

    payload_pts = json.dumps(
        [[round(float(x), 6), round(float(y), 6)] for x, y in zip(dx, dy)],
        separators=(",", ":"),
    )

    return f"""
<div class="chart-wrap">
  <div class="chart-head">
    <span class="chart-title">{_esc(title)}</span>
    <span class="chart-tooltip" id="{_esc(svg_id)}_tip">Hover over chart to inspect values</span>
  </div>
  <svg id="{_esc(svg_id)}" viewBox="0 0 {int(width)} {int(height)}" class="series-svg"
       data-xmin="{xmin}" data-xmax="{xmax}" data-padl="{pad_l}" data-pw="{pw}"
       data-pts='{payload_pts}'>
    <defs>
      <linearGradient id="{_esc(svg_id)}_grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="{stroke_color}" stop-opacity="0.18"/>
        <stop offset="100%" stop-color="{stroke_color}" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
    <rect x="{pad_l:.1f}" y="{pad_t:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#ffffff" stroke="#cbd5e1"/>
    {''.join(grid_lines)}
    <polygon points="{area_pts}" fill="url(#{_esc(svg_id)}_grad)"/>
    <polyline fill="none" stroke="{stroke_color}" stroke-width="1.8" points="{pts}"/>
    {means_svg}
    {cascade_svg}
    {t0_svg}
    <line id="{_esc(svg_id)}_cross" x1="0" y1="{pad_t:.1f}" x2="0" y2="{(height - pad_b):.1f}"
          stroke="#0f172a" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>
    <text x="{(pad_l + pw / 2):.1f}" y="{(height - 5):.1f}" text-anchor="middle" class="svg-axis">{_esc(control_name)}</text>
    <text x="16" y="{(pad_t + ph / 2):.1f}" text-anchor="middle" transform="rotate(-90 16 {(pad_t + ph / 2):.1f})" class="svg-axis">{_esc(y_label)}</text>
  </svg>
</div>
"""


def _null_bars_svg(observed_d: float, falsif: Dict[str, Any]) -> str:
    wn = falsif.get("white_noise_null", {}) if isinstance(falsif, dict) else {}
    sh = falsif.get("shuffled_target_null", {}) if isinstance(falsif, dict) else {}
    pc = falsif.get("permuted_control_same_cut", {}) if isinstance(falsif, dict) else {}
    ar1 = falsif.get("ar1_surrogate_null", {}) if isinstance(falsif, dict) else {}

    items = [
        ("Observed |d|", abs(observed_d) if _is_finite(observed_d) else 0.0, "#1d4ed8"),
        ("AR(1) Null p95 |d|", float(ar1.get("ar1_null_p95_abs_d")) if _is_finite(ar1.get("ar1_null_p95_abs_d")) else 0.0, "#64748b"),
        ("White-Noise Null |d|", abs(float(wn.get("cohen_d"))) if _is_finite(wn.get("cohen_d")) else 0.0, "#64748b"),
        ("Shuffled Null |d|", abs(float(sh.get("cohen_d"))) if _is_finite(sh.get("cohen_d")) else 0.0, "#64748b"),
        ("Permuted Cut Med |d|", abs(float(pc.get("d_permuted_median"))) if _is_finite(pc.get("d_permuted_median")) else 0.0, "#94a3b8"),
    ]
    vmax = max([v for _, v, _ in items] + [0.5]) * 1.12
    w, h = 440.0, 195.0
    pad_l, pad_r, pad_t = 152.0, 56.0, 14.0
    bw = w - pad_l - pad_r
    rows_svg: List[str] = []
    for idx, (label, val, color) in enumerate(items):
        y = pad_t + idx * 34.0
        bar_w = max(2.0, (val / vmax) * bw) if vmax > 0 else 2.0
        rows_svg.append(
            f"<text x='{(pad_l - 8):.1f}' y='{(y + 16):.1f}' text-anchor='end' class='svg-tick'>{_esc(label)}</text>"
            f"<rect x='{pad_l:.1f}' y='{y + 3:.1f}' width='{bw:.1f}' height='18' rx='4' fill='#f1f5f9'/>"
            f"<rect x='{pad_l:.1f}' y='{y + 3:.1f}' width='{bar_w:.1f}' height='18' rx='4' fill='{color}'/>"
            f"<text x='{(pad_l + bar_w + 6):.1f}' y='{(y + 16):.1f}' class='svg-tick-bold'>{val:.3f}</text>"
        )
    if _is_finite(observed_d) and abs(observed_d) > 0:
        half_x = pad_l + (0.5 * abs(observed_d) / vmax) * bw
        rows_svg.append(
            f"<line x1='{half_x:.1f}' y1='{pad_t:.1f}' x2='{half_x:.1f}' y2='{(h - 14):.1f}' "
            f"stroke='#dc2626' stroke-width='1.3' stroke-dasharray='4,3'/>"
            f"<text x='{half_x:.1f}' y='{(h - 2):.1f}' text-anchor='middle' fill='#dc2626' font-size='10'>0.5 * |d_obs|</text>"
        )
    return f"<svg viewBox='0 0 {int(w)} {int(h)}' class='bar-svg'>{''.join(rows_svg)}</svg>"


def _multi_window_svg(falsif: Dict[str, Any], ctrl: np.ndarray) -> str:
    mw = falsif.get("multi_window", {}) if isinstance(falsif, dict) else {}
    vals = [float(v) for v in mw.get("threshold_values", []) if _is_finite(v)]
    if len(vals) == 0 or len(ctrl) == 0:
        return "<div class='empty-box'>No multi-window thresholds recorded.</div>"
    xmin, xmax = float(np.nanmin(ctrl)), float(np.nanmax(ctrl))
    if xmax <= xmin:
        xmax = xmin + 1.0
    w, h = 440.0, 120.0
    pad_l, pad_r = 28.0, 28.0
    pw = w - pad_l - pad_r
    dots: List[str] = []
    for i, v in enumerate(vals):
        x = pad_l + max(0.0, min(1.0, (v - xmin) / (xmax - xmin))) * pw
        y = 34.0 + i * 18.0
        dots.append(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5.5' fill='#0284c7'/>"
            f"<text x='{(x + 9):.1f}' y='{(y + 4):.1f}' class='svg-tick'>w#{i+1}: {_fmt(v, '.4g')}</text>"
        )
    return (
        f"<svg viewBox='0 0 {int(w)} {int(h)}' class='bar-svg'>"
        f"<line x1='{pad_l:.1f}' y1='96' x2='{(w - pad_r):.1f}' y2='96' stroke='#94a3b8' stroke-width='2'/>"
        f"<text x='{pad_l:.1f}' y='112' class='svg-tick'>{_fmt(xmin, '.4g')}</text>"
        f"<text x='{(w - pad_r):.1f}' y='112' text-anchor='end' class='svg-tick'>{_fmt(xmax, '.4g')}</text>"
        f"{''.join(dots)}</svg>"
    )


def render_html_report(
    result: Dict[str, Any],
    control: Sequence[float],
    target: Sequence[float],
    active_control: Optional[Sequence[float]] = None,
    active_target: Optional[Sequence[float]] = None,
) -> str:
    """Render a completely standalone interactive HTML5/SVG report from analyze() output."""
    uc = result.get("universal_contract", {})
    scan = result.get("scan", {})
    level_scan = result.get("level_shift_scan", {})
    structural = result.get("structural_scans", {})
    mv = result.get("multivariate_scan", {})
    mt = result.get("multi_thresholds", {})
    cascade = result.get("cascade", {})
    levels = result.get("levels", {})
    falsif = result.get("falsification", {})
    wf = result.get("walk_forward", {})
    grade_info = result.get("grade", {})
    tlog = result.get("t_log_target", {})
    manifest = result.get("manifest", {})
    invar = result.get("invariance_rename_test", {})

    ctrl_arr = np.asarray(control, dtype=float)
    tgt_arr = np.asarray(target, dtype=float)
    control_name = str(uc.get("control", "control"))
    target_name = str(uc.get("target", "target"))
    grade = str(grade_info.get("grade", "D"))
    verdict = str(grade_info.get("verdict", ""))
    detector = str(scan.get("detector", "level_shift"))
    t0_val = scan.get("control_value") if scan.get("status") == "ok" else None

    cascade_marks: List[Tuple[str, float]] = []
    if isinstance(cascade, dict):
        for key, label in [
            ("T_minus2", "T-2"),
            ("T_minus1", "T-1"),
            ("T_plus1", "T+1"),
            ("T_plus2", "T+2"),
        ]:
            c_item = cascade.get(key, {})
            if isinstance(c_item, dict) and _is_finite(c_item.get("control_value")):
                cascade_marks.append((label, float(c_item["control_value"])))

    raw_svg = _series_svg(
        ctrl_arr,
        tgt_arr,
        svg_id="raw_chart",
        title=f"Raw Series: {target_name} vs {control_name}",
        control_name=control_name,
        y_label=target_name,
        t0_val=float(t0_val) if _is_finite(t0_val) else None,
        cascade_marks=cascade_marks,
        mean_pre=scan.get("mean_pre") if detector == "level_shift" else None,
        mean_post=scan.get("mean_post") if detector == "level_shift" else None,
        stroke_color="#1d4ed8",
    )

    active_svg_block = ""
    if active_target is not None and detector in ("deseasonalized_shift", "volatility_shift"):
        act_c = np.asarray(active_control if active_control is not None else ctrl_arr, dtype=float)
        act_y = np.asarray(active_target, dtype=float)
        if len(act_c) == len(act_y) and len(act_y) >= 2:
            active_svg_block = _series_svg(
                act_c,
                act_y,
                svg_id="active_chart",
                title=f"Active Channel ({detector}): Transformed Signal + Threshold T0",
                control_name=control_name,
                y_label=f"{target_name} ({detector})",
                t0_val=float(t0_val) if _is_finite(t0_val) else None,
                cascade_marks=cascade_marks,
                mean_pre=scan.get("mean_pre"),
                mean_post=scan.get("mean_post"),
                stroke_color="#0f766e",
            )

    grade_palette = {
        "A": ("#15803d", "#dcfce7", "#86efac"),
        "B": ("#0369a1", "#e0f2fe", "#7dd3fc"),
        "C": ("#b45309", "#fef3c7", "#fcd34d"),
        "D": ("#b91c1c", "#fee2e2", "#fca5a5"),
    }.get(grade, ("#475569", "#f1f5f9", "#cbd5e1"))

    reasons = grade_info.get("reasons", []) or []
    reasons_html = (
        "<ul>" + "".join(f"<li>{_esc(r)}</li>" for r in reasons) + "</ul>"
        if reasons
        else "<p class='ok-msg'>All quantitative and falsification criteria satisfied under this protocol.</p>"
    )

    checks = grade_info.get("checks", {}) or {}
    checks_html = "".join(
        f"<span class='chk {'chk-ok' if ok else 'chk-fail'}'>"
        f"{'&#10003;' if ok else '&#10007;'} {_esc(k)}</span>"
        for k, ok in checks.items()
    )

    null_svg = _null_bars_svg(float(scan.get("cohen_d", 0.0)) if _is_finite(scan.get("cohen_d")) else 0.0, falsif)
    mw_svg = _multi_window_svg(falsif, ctrl_arr)

    # Structural channels table rows
    chan_rows: List[str] = []
    channels = [
        ("level_shift", level_scan, "cohen_d"),
        ("detrended_jump", structural.get("detrended_jump", {}), "effect_d"),
        ("slope_break", structural.get("slope_break", {}), "t_stat"),
        ("volatility_shift", structural.get("volatility_shift", {}), "cohen_d"),
        ("deseasonalized_shift", structural.get("deseasonalized_shift", {}), "cohen_d"),
    ]
    for cname, cdata, stat_key in channels:
        if not isinstance(cdata, dict):
            continue
        is_selected = cname == detector and scan.get("status") == "ok"
        badge = "<span class='pill-primary'>PRIMARY</span>" if is_selected else ""
        extra_parts: List[str] = []
        if cdata.get("null_model"):
            extra_parts.append(str(cdata["null_model"]))
        if cname == "deseasonalized_shift" and _is_finite(cdata.get("dominant_power_fraction")):
            extra_parts.append(f"dom_fft={_fmt(cdata.get('dominant_power_fraction'), '.3f')}")
        elif "note" in cdata and cdata.get("status") != "ok":
            extra_parts.append(str(cdata.get("note", "")))
        p_raw_c = cdata.get("p_channel_raw", cdata.get("p_scan_null"))
        p_scr_c = cdata.get("p_screen")
        p_ref_c = cdata.get("p_refined")
        p_adj_c = cdata.get("p_channel_adjusted")
        chan_rows.append(
            f"<tr class='{'row-active' if is_selected else ''}'>"
            f"<td><code>{_esc(cname)}</code> {badge}</td>"
            f"<td>{_esc(cdata.get('status', 'N/A'))}</td>"
            f"<td>{_fmt(cdata.get('control_value'), '.4g')}</td>"
            f"<td><code>{_esc(stat_key)}</code>={_fmt(cdata.get(stat_key), '.3f')}</td>"
            f"<td>{_fmt(p_scr_c, '.4f')}</td>"
            f"<td>{_fmt(p_ref_c, '.4f')}</td>"
            f"<td>{_fmt(p_adj_c if p_adj_c is not None else p_raw_c, '.4f')}</td>"
            f"<td class='muted'>{_esc(' · '.join(extra_parts))}</td>"
            f"</tr>"
        )

    # Cascade table rows
    cas_rows: List[str] = []
    for key in ["T_minus2", "T_minus1", "T_plus1", "T_plus2"]:
        item = cascade.get(key, {}) if isinstance(cascade, dict) else {}
        if isinstance(item, dict):
            cas_rows.append(
                f"<tr><td><code>{_esc(key)}</code></td>"
                f"<td>{_fmt(item.get('control_value'), '.4g')}</td>"
                f"<td>{_esc(item.get('idx', 'N/A'))}</td></tr>"
            )

    # Levels L1..L7 summary cards
    l1 = levels.get("L1_direction", {})
    l2 = levels.get("L2_magnitude", {})
    l3 = levels.get("L3_regime", {})
    l4 = levels.get("L4_signal", {})
    l5 = levels.get("L5_complexity", {})
    l6 = levels.get("L6_prediction", {})
    l7 = levels.get("L7_interactions", {})
    l7_sum = l7.get("summary", {}) if isinstance(l7, dict) else {}

    # Top estimators from target (exploratory opt-in) or L5 single-pass contrast (default)
    raw_est = result.get("estimators_by_flux", {}) or {}
    est_target = raw_est.get(target_name, {}) if isinstance(raw_est.get(target_name), dict) else {}
    est_items = [(k, v) for k, v in est_target.items() if _is_finite(v)]

    # Build L5 roughness contrast table (shown on default path)
    l5_contrast = l5.get("contrast", {}) if l5.get("status") == "ok" else {}
    l5_dim_items = [(k, v) for k, v in l5_contrast.items() if v.get("is_dimension_estimator") and _is_finite(v.get("delta"))]
    l5_dim_items.sort(key=lambda x: abs(x[1]["delta"]), reverse=True)
    if l5_dim_items:
        l5_rows_html = (
            "<table class='tbl'><tr><th>Estimator</th><th>Left of T₀</th><th>Right of T₀</th><th>Δ</th></tr>"
            + "".join(
                f"<tr><td>{_esc(k)}</td><td>{_fmt(v['value_left'], '.4f')}</td>"
                f"<td>{_fmt(v['value_right'], '.4f')}</td>"
                f"<td style='color:{('var(--up)' if v['delta']>0 else 'var(--dn)')}'>{_fmt(v['delta'], '+.4f')}</td></tr>"
                for k, v in l5_dim_items
            )
            + "</table>"
            + f"<p class='muted'>Single-pass roughness description ({l5.get('n_left')}/{l5.get('n_right')} pts). Does not vote in grade.</p>"
        )
    else:
        l5_rows_html = "<div class='empty-box'>L5 roughness contrast not available (segments too short).</div>"

    if est_items:
        est_rows = "<div class='est-grid'>" + "".join(
            f"<div class='est-item'><span class='est-k'>{_esc(k)}</span>"
            f"<span class='est-v'>{_fmt(v, '.4f')}</span></div>"
            for k, v in est_items
        ) + "</div>"
    else:
        est_rows = (
            "<div class='empty-box'>Full 29 complexity estimators disabled on default path "
            "(enable with <code>run_complexity_diagnostics=True</code> or <code>--complexity-diagnostics</code>).</div>"
        )

    mw_info = falsif.get("multi_window", {}) if isinstance(falsif, dict) else {}
    ar1_info = falsif.get("ar1_surrogate_null", {}) if isinstance(falsif, dict) else {}
    trend_info = falsif.get("trend_spearman", {}) if isinstance(falsif, dict) else {}

    multi_thr_list = mt.get("thresholds", []) if isinstance(mt, dict) else []
    mt_html = (
        ", ".join(f"{_fmt(t.get('control_value'), '.4g')} (d={_fmt(t.get('cohen_d'), '.2f')})" for t in multi_thr_list)
        if multi_thr_list
        else "Single / none detected"
    )

    # Calibrated falsified multi-regime section (v7.7.0+)
    mr = result.get("multi_regime", {}) if isinstance(result.get("multi_regime"), dict) else {}
    mr_verdict = str(mr.get("verdict", "disabled"))
    mr_bps = mr.get("breakpoints", []) or []
    mr_regs = mr.get("regimes", []) or []
    mr_svg_html = ""
    if mr_bps and len(ctrl_arr) >= 2:
        # Render interactive SVG with alternating shaded regime bands + plateau means + vertical breaks
        mr_ctrl = np.asarray(active_control if active_control is not None else ctrl_arr, dtype=float)
        mr_vals = np.asarray(active_target if active_target is not None else tgt_arr, dtype=float)
        mmask = np.isfinite(mr_ctrl) & np.isfinite(mr_vals)
        if int(np.sum(mmask)) >= 2:
            mcx = mr_ctrl[mmask]
            mcy = mr_vals[mmask]
            mord = np.argsort(mcx, kind="mergesort")
            mcx, mcy = mcx[mord], mcy[mord]
            mdx, mdy = _downsample_xy(mcx, mcy, max_points=800)
            mw_w, mw_h = 920.0, 290.0
            mpl, mpr, mpt, mpb = 64.0, 24.0, 28.0, 38.0
            mpw, mph = mw_w - mpl - mpr, mw_h - mpt - mpb
            mxmin, mxmax = float(np.min(mcx)), float(np.max(mcx))
            if mxmax <= mxmin:
                mxmax = mxmin + 1.0
            mymin, mymax = float(np.min(mcy)), float(np.max(mcy))
            if mymax <= mymin:
                mymin -= 1.0
                mymax += 1.0
            mym = 0.08 * (mymax - mymin)
            mymin -= mym
            mymax += mym
            msx = lambda v: mpl + (v - mxmin) / (mxmax - mxmin) * mpw
            msy = lambda v: mpt + (mymax - v) / (mymax - mymin) * mph
            band_colors = ["rgba(59,130,246,0.08)", "rgba(16,185,129,0.09)", "rgba(245,158,11,0.09)", "rgba(139,92,246,0.08)", "rgba(236,72,153,0.08)"]
            bands_svg = []
            for ri, reg in enumerate(mr_regs):
                x0_r = max(mxmin, float(reg.get("start_control", mxmin)))
                x1_r = min(mxmax, float(reg.get("end_control", mxmax)))
                rx0, rx1 = msx(x0_r), msx(x1_r)
                rmean = reg.get("mean")
                col_b = band_colors[ri % len(band_colors)]
                bands_svg.append(f"<rect x='{rx0:.1f}' y='{mpt:.1f}' width='{max(1.0, rx1-rx0):.1f}' height='{mph:.1f}' fill='{col_b}'/>")
                if _is_finite(rmean):
                    ry = msy(float(rmean))
                    bands_svg.append(f"<line x1='{rx0:.1f}' y1='{ry:.1f}' x2='{rx1:.1f}' y2='{ry:.1f}' stroke='#0f766e' stroke-width='2' stroke-dasharray='6 3'/>")
                    bands_svg.append(f"<text x='{(rx0+rx1)/2:.1f}' y='{max(mpt+12, ry-5):.1f}' text-anchor='middle' class='svg-cas'>R{ri+1}: {_fmt(rmean, '.3g')}</text>")
            bp_lines = []
            for bi, bp in enumerate(mr_bps):
                bv = float(bp.get("control_value", mxmin))
                bx = msx(bv)
                bp_lines.append(
                    f"<line x1='{bx:.1f}' y1='{mpt:.1f}' x2='{bx:.1f}' y2='{mpt+mph:.1f}' stroke='#dc2626' stroke-width='2' stroke-dasharray='4 3'/>"
                    f"<text x='{bx:.1f}' y='{mpt-8:.1f}' text-anchor='middle' class='svg-tick-bold' fill='#dc2626'>B{bi+1}={_fmt(bv, '.4g')}</text>"
                )
            mpts = " ".join(f"{msx(float(x)):.2f},{msy(float(y)):.2f}" for x, y in zip(mdx, mdy))
            mr_svg_html = (
                f"<div class='chart-wrap'>"
                f"<div class='chart-head'><span class='chart-title'>Calibrated Multi-Regime Segmentation ({len(mr_bps)} confirmed breaks, {len(mr_regs)} regimes)</span>"
                f"<span class='chart-tooltip'>Marriott-Pope AR(1)/ARIMA surrogates + Holm</span></div>"
                f"<svg id='svg_multi_regime' viewBox='0 0 {mw_w:.0f} {mw_h:.0f}' class='series-svg' style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;'>"
                f"{''.join(bands_svg)}"
                f"<polyline fill='none' stroke='#1d4ed8' stroke-width='1.8' points='{mpts}'/>"
                f"{''.join(bp_lines)}"
                f"<line x1='{mpl:.1f}' y1='{mpt+mph:.1f}' x2='{mpl+mpw:.1f}' y2='{mpt+mph:.1f}' stroke='#94a3b8' stroke-width='1'/>"
                f"<text x='{mpl:.1f}' y='{mw_h-10:.1f}' class='svg-tick'>{_fmt(mxmin, '.4g')}</text>"
                f"<text x='{mpl+mpw:.1f}' y='{mw_h-10:.1f}' text-anchor='end' class='svg-tick'>{_fmt(mxmax, '.4g')}</text>"
                f"</svg></div>"
            )

    if mr_bps:
        mr_bp_rows = "".join(
            f"<tr><td><code>B{i+1}</code></td><td><strong>{_fmt(bp.get('control_value'), '.4g')}</strong> (idx={_esc(bp.get('idx'))})</td>"
            f"<td>{_fmt(bp.get('cohen_d'), '+.2f')}</td><td><code>{_esc(bp.get('surrogate_model'))}</code></td>"
            f"<td>{_fmt(bp.get('p_scan_holm'), '.4f')}</td><td>{_fmt(bp.get('p_surrogate_holm'), '.4f')}</td></tr>"
            for i, bp in enumerate(mr_bps)
        )
        mr_table_html = (
            "<table><thead><tr><th>Break</th><th>Control Value</th><th>Cohen's d</th><th>Surrogate</th><th>p scan (Holm)</th><th>p surr (Holm)</th></tr></thead>"
            f"<tbody>{mr_bp_rows}</tbody></table>"
        )
    else:
        mr_table_html = (
            f"<div class='empty-box'>Multi-regime verdict: <code>{_esc(mr_verdict)}</code> "
            f"(proposed={_esc(mr.get('n_candidates_proposed', 0))}, pruned={_esc(mr.get('n_candidates_pruned', 0))}, confirmed=0).</div>"
        )

    length_policy = uc.get("length_policy", {}) if isinstance(uc.get("length_policy"), dict) else {}
    length_warn_html = ""
    if length_policy.get("below_min_length"):
        length_warn_html = (
            "<div class='warn-banner'>"
            f"<strong>Exploratory sample-size warning:</strong> n={_esc(length_policy.get('n', uc.get('n')))} "
            f"&lt; min_length={_esc(length_policy.get('min_length'))}. "
            "Threshold grades and stability metrics on short series should be treated as exploratory."
            "</div>"
        )

    mv_surr = mv.get("multivariate_surrogate_null", {}) if isinstance(mv, dict) else {}
    mv_summary_html = (
        f"<strong>Multivariate scan (v7.8.0):</strong> status={_esc(mv.get('status', 'N/A'))}, "
        f"verdict=<code>{_esc(mv.get('verdict', 'N/A'))}</code>, T0={_fmt(mv.get('control_value'), '.4g')}, "
        f"composite_d={_fmt(mv.get('composite_effect'), '.3f')}, p_perm={_fmt(mv.get('p_permutation_scan_corrected'), '.4f')}, "
        f"p_surr={_fmt(mv.get('p_multivariate_surrogate'), '.4f')} "
        f"(mean|r|={_fmt(mv_surr.get('mean_abs_cross_corr'), '.2f')})"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>UNIVERSAL_LOG Report — {_esc(target_name)} vs {_esc(control_name)} (Grade {_esc(grade)})</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0;
    --text: #0f172a; --muted: #64748b; --accent: #1d4ed8;
    --grade-fg: {grade_palette[0]}; --grade-bg: {grade_palette[1]}; --grade-bd: {grade_palette[2]};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  .hero {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px 24px; display: flex; flex-wrap: wrap; justify-content: space-between;
    align-items: center; gap: 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 1.35rem; letter-spacing: -0.01em; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin: 0; }}
  .grade-box {{
    display: flex; align-items: center; gap: 14px; padding: 10px 16px; border-radius: 12px;
    background: var(--grade-bg); border: 1.5px solid var(--grade-bd); color: var(--grade-fg);
  }}
  .grade-letter {{ font-size: 2.1rem; font-weight: 800; line-height: 1; }}
  .grade-meta {{ font-size: 0.85rem; max-width: 340px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-val {{ font-size: 1.18rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 16px; }}
  .chart-wrap {{ margin-bottom: 14px; }}
  .chart-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 0.88rem; }}
  .chart-title {{ font-weight: 600; }}
  .chart-tooltip {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.8rem; color: var(--muted); }}
  .series-svg, .bar-svg {{ width: 100%; height: auto; display: block; }}
  .svg-tick {{ font-size: 10.5px; fill: #475569; font-family: ui-monospace, monospace; }}
  .svg-tick-bold {{ font-size: 10.5px; fill: #0f172a; font-weight: 700; font-family: ui-monospace, monospace; }}
  .svg-axis {{ font-size: 11px; fill: #334155; font-weight: 600; }}
  .svg-cas {{ font-size: 10px; fill: #475569; font-weight: 700; }}
  .checks {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }}
  .chk {{ font-size: 0.78rem; padding: 3px 9px; border-radius: 999px; font-weight: 600; }}
  .chk-ok {{ background: #dcfce7; color: #166534; }}
  .chk-fail {{ background: #fee2e2; color: #991b1b; }}
  .ok-msg {{ color: #166534; font-weight: 600; margin: 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  .row-active {{ background: #eff6ff; }}
  .pill-primary {{ background: #1d4ed8; color: #fff; font-size: 0.68rem; padding: 2px 6px; border-radius: 4px; font-weight: 700; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
  .levels-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .lvl {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; background: #fcfdff; }}
  .lvl strong {{ display: block; font-size: 0.84rem; margin-bottom: 4px; color: #1e293b; }}
  .lvl span {{ font-size: 0.82rem; color: #475569; }}
  .est-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 6px; max-height: 260px; overflow-y: auto; }}
  .est-item {{ display: flex; justify-content: space-between; font-size: 0.8rem; padding: 4px 8px; background: #f8fafc; border-radius: 6px; }}
  .est-k {{ color: #334155; }}
  .est-v {{ font-family: ui-monospace, monospace; font-weight: 600; }}
  .empty-box {{ padding: 16px; background: #f1f5f9; border-radius: 8px; color: var(--muted); font-size: 0.86rem; }}
  .warn-banner {{ padding: 11px 16px; background: #fef3c7; border: 1px solid #f59e0b; border-radius: 10px; color: #92400e; font-size: 0.86rem; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.84em; background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.78rem; padding: 8px 0 18px; }}
</style>
</head>
<body>
<div class="container">
  <section class="hero">
    <div>
      <h1>UNIVERSAL_LOG <code>v{_esc(result.get('version', '7.9.0'))}</code></h1>
      <p class="subtitle">
        Control: <strong>{_esc(control_name)}</strong> &middot;
        Target: <strong>{_esc(target_name)}</strong> &middot;
        n = <strong>{_esc(uc.get('n'))}</strong> &middot;
        Fluxes: <strong>{_esc(len(uc.get('fluxes', [])))}</strong> &middot;
        Mode: <strong>{_esc(manifest.get('mode'))}</strong>
      </p>
    </div>
    <div class="grade-box">
      <div class="grade-letter">{_esc(grade)}</div>
      <div class="grade-meta">
        <strong>Evidence Grade {_esc(grade)}</strong><br/>
        {_esc(verdict)}<br/>
        Checks passed: {_esc(grade_info.get('n_checks_passed'))}/5
      </div>
    </div>
  </section>
  {length_warn_html}

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Primary Detector</div><div class="kpi-val">{_esc(detector)}</div><div class="kpi-sub">status: {_esc(scan.get('status'))} &middot; {_esc(scan.get('stat_kind', 'mean'))}</div></div>
    <div class="kpi"><div class="kpi-label">Threshold T0</div><div class="kpi-val">{_fmt(t0_val, '.4g')}</div><div class="kpi-sub">idx = {_esc(scan.get('idx', 'N/A'))}</div></div>
    <div class="kpi"><div class="kpi-label">Effect Size</div><div class="kpi-val">{_fmt(scan.get('cohen_d'), '.3f')}</div><div class="kpi-sub">CI95% [{_fmt(scan.get('cohen_d_ci_low'), '.3f')}, {_fmt(scan.get('cohen_d_ci_high'), '.3f')}]</div></div>
    <div class="kpi"><div class="kpi-label">p Holm (m={_esc(scan.get('n_channels_family', 1))})</div><div class="kpi-val">{_fmt(scan.get('p_channel_adjusted', scan.get('p_scan_null')), '.4f')}</div><div class="kpi-sub">p_screen={_fmt(scan.get('p_screen'), '.4f')} &middot; p_refined={_fmt(scan.get('p_refined'), '.4f')} ({_esc(scan.get('null_model', 'N/A'))})</div></div>
    <div class="kpi"><div class="kpi-label">Walk-Forward Persistence</div><div class="kpi-val">{_fmt(wf.get('persistence_rate', wf.get('mean_f1')), '.3f')}</div><div class="kpi-sub">strictly causal (past-only) &middot; conservative = {_fmt(wf.get('persistence_rate_conservative', wf.get('mean_f1_conservative')), '.3f')} (voted={_esc(wf.get('n_voted', wf.get('n_splits_used', 0)))}, abst={_esc(wf.get('n_abstained', wf.get('n_abstentions', 0)))})</div></div>
    <div class="kpi"><div class="kpi-label">Window Stability</div><div class="kpi-val">{_fmt(mw_info.get('stability'), '.3f')}</div><div class="kpi-sub">Spearman rho = {_fmt(trend_info.get('rho_control_target'), '.3f')}</div></div>
  </section>

  <section class="card">
    <h2>1. Series, Central Threshold T0 &amp; 5-Point Cascade</h2>
    {raw_svg}
    {active_svg_block}
  </section>

  <section class="card">
    <h2>2. Falsification &amp; Grading Diagnostics</h2>
    {reasons_html}
    <div class="checks">{checks_html}</div>
    <div class="two-col" style="margin-top:12px;">
      <div>
        <h3 style="font-size:0.9rem;margin:0 0 6px;">Null Models vs Observed |d|</h3>
        {null_svg}
        <p class="muted">AR(1) within-regime phi={_fmt(ar1_info.get('phi_within'), '.3f')}, simulated phi={_fmt(ar1_info.get('phi_simulated'), '.3f')}, p_ar1={_fmt(ar1_info.get('p_ar1_scan_corrected'), '.4f')}</p>
      </div>
      <div>
        <h3 style="font-size:0.9rem;margin:0 0 6px;">Multi-Window Threshold Consistency</h3>
        {mw_svg}
        <p class="muted">Windows evaluated: {_esc(mw_info.get('n_windows', 0))} &middot; std={_fmt(mw_info.get('std_thresholds'), '.4g')}</p>
      </div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>3. Structural Detection Channels (m={_esc(scan.get('n_channels_family', '?'))})</h2>
      <table>
        <thead><tr><th>Channel</th><th>Status</th><th>T0 Value</th><th>Statistic</th><th>p screen</th><th>p refined</th><th>p Holm</th><th>Null Model / Notes</th></tr></thead>
        <tbody>{''.join(chan_rows)}</tbody>
      </table>
      <p class="muted" style="margin-top:10px;">
        {mv_summary_html}<br/>
        <strong>Multi-threshold splits:</strong> {_esc(mt_html)}
      </p>
    </div>
    <div class="card">
      <h2>4. 5-Point Threshold Cascade</h2>
      <table>
        <thead><tr><th>Point</th><th>Control Value</th><th>Index</th></tr></thead>
        <tbody>
          <tr class="row-active"><td><code>T0_central</code></td><td>{_fmt(t0_val, '.4g')}</td><td>{_esc(scan.get('idx', 'N/A'))}</td></tr>
          {''.join(cas_rows)}
        </tbody>
      </table>
      <p class="muted" style="margin-top:10px;">
        <strong>{'Slope (' + _esc(scan.get('slope_units', uc.get('slope_units', 'per_control_unit'))) + ')' if scan.get('stat_kind') in ('slope_per_step', 'slope_per_control_unit') else _esc(scan.get('stat_kind', 'mean'))}:</strong>
        pre = {_fmt(scan.get('pre_stat', scan.get('mean_pre')), '.4g')} &middot;
        post = {_fmt(scan.get('post_stat', scan.get('mean_post')), '.4g')} &middot;
        <strong>Axis:</strong> {_esc(uc.get('axis_regularity', 'unknown'))} (dt_cv={_fmt(uc.get('dt_cv'), '.3f')})
      </p>
    </div>
  </section>

  <section class="card">
    <h2>4b. Calibrated Falsified Multi-Regime Segmentation (<code>{_esc(mr_verdict)}</code>)</h2>
    {mr_svg_html}
    {mr_table_html}
  </section>

  <section class="card">
    <h2>5. Universal Levels L1–L4 &amp; L5 Roughness Contrast</h2>
    <div class="levels-grid">
      <div class="lvl"><strong>L1 Direction</strong><span>{_esc(l1.get('direction', l1.get('status')))} (d={_fmt(l1.get('cohen_d'), '.3f')})</span></div>
      <div class="lvl"><strong>L2 Magnitude</strong><span>|d|={_fmt(l2.get('abs_cohen_d'), '.3f')} &middot; rel={_fmt(l2.get('relative_change'), '.3f')}</span></div>
      <div class="lvl"><strong>L3 Regime</strong><span>{_esc(l3.get('state', l3.get('status')))} (post={_fmt(l3.get('fraction_post_threshold'), '.2f')})</span></div>
      <div class="lvl"><strong>L4 Signal</strong><span>{_esc(l4.get('level', l4.get('status')))} (p_adj={_fmt(l4.get('p_channel_adjusted', l4.get('p_scan_null')), '.4f')})</span></div>
      <div class="lvl"><strong>L5 Roughness</strong><span>{f"{l5.get('n_estimators_evaluated', 0)} estimators, {l5.get('n_dimension_estimators_finite', 0)} finite dimension contrasts" if l5.get('status') == 'ok' else _esc(l5.get('status', 'N/A'))}</span></div>
      <div class="lvl"><strong>L6 Prediction Gate</strong><span>Locked outside analyze() — use predict_universal() (&ge;5 Grade A/B replications + L7 exploratory enabled)</span></div>
      <div class="lvl"><strong>L7 Interactions (Pre-Holdout Opt-In)</strong><span>{_esc(l7.get('status', 'N/A')) if l7.get('status') != 'ok' else f"pairs={_esc(l7_sum.get('total_complementary_pairs', 'N/A'))}, segs={_esc(l7_sum.get('n_segments', 'N/A'))}"}</span></div>
    </div>
    {l5_rows_html}
  </section>

  <section class="card">
    <h2>6b. Triangulation Holographique (Voie 2 &mdash; 29 Agents)</h2>
    <p class="muted" style="margin:0 0 8px 0;">Note : les indices <code>tlog_*</code> bas&eacute;s sur <code>d=4</code> sont purement descriptifs (non utilis&eacute;s comme r&egrave;gle de classification).</p>
    {"".join([
        '<p class="muted">Statut: <code>' + _esc(result.get("holographic_vo2", {}).get("status", "N/A")) + '</code></p>'
    ]) if result.get("holographic_vo2", {}).get("status") != "ok" else (
        '<table><thead><tr><th>Segment</th><th>n</th><th>d_sat (C1)</th><th>d_crit (C2)</th><th>d_div (C3)</th><th>d_null (C4)</th><th>Tension Gap (&Delta;)</th><th>Signature</th></tr></thead><tbody>'
        + "".join(
            f'<tr><td><strong>{lbl}</strong></td><td>{seg["n_points"]}</td>'
            f'<td>{_fmt(seg.get("d_sat"), ".2f")}</td><td>{_fmt(seg.get("d_crit"), ".2f")}</td>'
            f'<td>{_fmt(seg.get("d_div"), ".2f")}</td><td>{_fmt(seg.get("d_null_score"), ".2f")}</td>'
            f'<td>{_fmt(seg.get("tension_gap"), ".2f")}</td><td><code>{_esc(seg.get("regime_signature"))}</code></td></tr>'
            for lbl, seg in [
                ("Full", result["holographic_vo2"].get("full")),
                ("Pre-Transition", result["holographic_vo2"].get("pre")),
                ("Post-Transition", result["holographic_vo2"].get("post")),
            ] if isinstance(seg, dict)
        )
        + '</tbody></table>'
    )}
  </section>

  <section class="card">
    <h2>6c. Guide d'Interpr&eacute;tation Multi-Vues (Contr&ocirc;le, Cible, Flux &amp; Grades)</h2>
    {"".join([
        '<p style="margin:4px 0;"><strong>Lecture Grade :</strong> ' + _esc(result.get("user_guidance", {}).get("grade_explanation", "N/A")) + '</p>',
        '<p style="margin:4px 0;"><strong>Lecture G&eacute;om&eacute;trique (Sat/Crit/Div) :</strong> ' + _esc(result.get("user_guidance", {}).get("geometry_explanation", "N/A")) + '</p>',
        '<p class="muted" style="margin:4px 0 10px 0;">' + _esc(result.get("user_guidance", {}).get("axis_guidance", "")) + '</p>',
        '<table><thead><tr><th>Flux</th><th>Target?</th><th>d @ T0</th><th>d_sat</th><th>d_crit</th><th>d_div</th><th>Gap (&Delta;)</th><th>Signature</th><th>R&ocirc;le Flux</th></tr></thead><tbody>'
        + "".join(
            f'<tr><td><strong>{_esc(fp.get("flux"))}</strong></td>'
            f'<td>{"Oui" if fp.get("is_target") else "Non"}</td>'
            f'<td>{_fmt(fp.get("cohen_d_at_T0"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("d_sat"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("d_crit"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("d_div"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("tension_gap"), ".2f")}</td>'
            f'<td><code>{_esc(fp.get("regime_signature"))}</code></td>'
            f'<td><code>{_esc(fp.get("flux_role"))}</code></td></tr>'
            for fp in result.get("user_guidance", {}).get("flux_profiles", [])
        )
        + '</tbody></table>'
    ])}
  </section>

  <section class="card">
    <h2>6. Target Flux Complexity Estimators (Exploratory: {len(est_items)})</h2>
    {est_rows}
  </section>

  <section class="card">
    <h2>7. Reproducibility Manifest &amp; Invariance</h2>
    <p class="muted" style="margin:0;">
      <strong>Source:</strong> <code>{_esc(manifest.get('data_source'))}</code> &middot;
      <strong>File SHA-256:</strong> <code>{_esc(manifest.get('data_hash_sha256'))}</code><br/>
      <strong>Values SHA-256 (P3):</strong> <code>{_esc(manifest.get('values_hash_sha256'))}</code><br/>
      <strong>Seed:</strong> {_esc(manifest.get('seed'))} &middot;
      <strong>Elapsed:</strong> {_fmt(manifest.get('elapsed_seconds'), '.2f')}s &middot;
      <strong>Rename Invariance (P3):</strong> {_esc(invar.get('passed'))} &middot;
      <strong>Python:</strong> {_esc(str(manifest.get('python', '')).split()[0])} &middot;
      <strong>NumPy:</strong> {_esc(manifest.get('numpy'))} &middot;
      <strong>Pandas:</strong> {_esc(manifest.get('pandas'))} &middot;
      <strong>SciPy:</strong> {_esc(manifest.get('scipy'))}
    </p>
  </section>

  <footer>
    Generated offline by UNIVERSAL_LOG v{_esc(str(result.get('version', '7.9.0')).lstrip('v'))}. Detection and falsification only; independent replication required prior to deployment.
  </footer>
</div>
<script>
(function() {{
  document.querySelectorAll("svg.series-svg").forEach(function(svg) {{
    var pts = JSON.parse(svg.getAttribute("data-pts") || "[]");
    if (!pts.length) return;
    var xmin = parseFloat(svg.getAttribute("data-xmin"));
    var xmax = parseFloat(svg.getAttribute("data-xmax"));
    var padl = parseFloat(svg.getAttribute("data-padl"));
    var pw = parseFloat(svg.getAttribute("data-pw"));
    var tip = document.getElementById(svg.id + "_tip");
    var cross = document.getElementById(svg.id + "_cross");
    svg.addEventListener("mousemove", function(e) {{
      var rect = svg.getBoundingClientRect();
      var svgX = ((e.clientX - rect.left) / rect.width) * 920.0;
      var frac = Math.max(0, Math.min(1, (svgX - padl) / pw));
      var xTarget = xmin + frac * (xmax - xmin);
      var best = pts[0], bestDist = Math.abs(pts[0][0] - xTarget);
      for (var i = 1; i < pts.length; i++) {{
        var d = Math.abs(pts[i][0] - xTarget);
        if (d < bestDist) {{ bestDist = d; best = pts[i]; }}
      }}
      var cx = padl + ((best[0] - xmin) / (xmax - xmin || 1)) * pw;
      if (cross) {{
        cross.setAttribute("x1", cx.toFixed(1));
        cross.setAttribute("x2", cx.toFixed(1));
        cross.setAttribute("visibility", "visible");
      }}
      if (tip) {{
        tip.textContent = "x=" + best[0].toPrecision(5) + " | y=" + best[1].toPrecision(5);
      }}
    }});
    svg.addEventListener("mouseleave", function() {{
      if (cross) cross.setAttribute("visibility", "hidden");
      if (tip) tip.textContent = "Hover over chart to inspect values";
    }});
  }});
}})();
</script>
</body>
</html>
"""

# ==============================================================================
# MODULE: prediction.py  (sha256 bf3893831bd7ba69d6d786465913f1e764e5451d64991a857cd3fec0baa31c6e)
# ==============================================================================
"""Locked pattern-level prediction across validated analyses."""


import math
from collections import Counter
from typing import Any, Dict, List, Set, Tuple


def _motif_of_analysis(res: Dict[str, Any]) -> Set[Tuple[str, str]]:
    """Extract strictly pre-holdout complementary estimator pairs from the target flux only."""
    target_name = None
    try:
        target_name = res.get("universal_contract", {}).get("target")
    except Exception:
        pass

    pairs: Set[Tuple[str, str]] = set()
    try:
        inter = res.get("levels", {}).get("L7_interactions", {})
        segs = inter.get("segments", [])
        last_idx = len(segs) - 1 if len(segs) >= 3 else None
        per = inter.get("per_flux", {})
        if target_name and target_name in per:
            per = {target_name: per[target_name]}
        for pf in per.values():
            for pr in pf.get("complementary_pairs", []):
                # Reject any pair whose peaks touch the held-out last segment (v7.9.1)
                if last_idx is not None:
                    pa = pr.get("peak_segment_a")
                    pb = pr.get("peak_segment_b")
                    if (pa is not None and int(pa) >= last_idx) or (pb is not None and int(pb) >= last_idx):
                        continue
                if pr.get("estimator_a") and pr.get("estimator_b"):
                    pairs.add((str(pr["estimator_a"]), str(pr["estimator_b"])))
                elif pr.get("estimator_pre") and pr.get("estimator_post"):
                    pairs.add((str(pr["estimator_pre"]), str(pr["estimator_post"])))
    except Exception:
        pass
    return pairs


def _holdout_motif_check(
    res: Dict[str, Any],
    common_pairs: List[Tuple[str, str]] | None = None,
) -> Tuple[bool, str]:
    """Temporal holdout check: build training motif strictly on segments[:last] and verify on segment_last."""
    try:
        inter = res.get("levels", {}).get("L7_interactions", {})
        segs = inter.get("segments", [])
        if len(segs) < 3:
            return False, "fewer than 3 segments"
        last = len(segs) - 1
        per_flux = inter.get("per_flux", {})
        tgt = res.get("universal_contract", {}).get("target")
        if tgt and tgt in per_flux:
            per_flux = {tgt: per_flux[tgt]}
        if not per_flux:
            return False, "missing per_flux interactions"

        oks, tot = 0, 0
        for pf in per_flux.values():
            profiles = pf.get("profiles", {})
            train_candidates: List[Tuple[str, float]] = []
            for name, profile in profiles.items():
                # Strictly prefer leak-free train_only_informativeness when computed (v7.9.0+)
                t_vals_src = profile.get("train_only_informativeness") or profile.get("informativeness_per_segment", [])[:last]
                train_vals = [
                    v for v in t_vals_src if isinstance(v, (int, float)) and math.isfinite(v)
                ]
                if train_vals:
                    train_candidates.append((name, float(max(train_vals))))
            if not train_candidates:
                continue
            train_candidates.sort(key=lambda z: z[1], reverse=True)
            predicted = {name for name, _ in train_candidates[:3]}
            last_top = pf.get("per_segment_top", {}).get(f"segment_{last}", [])
            last_names = {x.get("estimator") for x in last_top}
            tot += 1

            # Verify two-component motif (late b informative AND early a weaker/absent) when common_pairs supplied
            if common_pairs:
                pair_ok = False
                for est_a, est_b in common_pairs:
                    pr_a = profiles.get(est_a, {})
                    pr_b = profiles.get(est_b, {})
                    info_b_ho = pr_b.get("heldout_segment_informativeness")
                    info_a_ho = pr_a.get("heldout_segment_informativeness")
                    b_active = (
                        (est_b in last_names)
                        or (isinstance(info_b_ho, (int, float)) and math.isfinite(info_b_ho) and info_b_ho >= 0.8)
                    )
                    a_not_dom = (
                        (est_a not in last_names)
                        and (
                            not (isinstance(info_a_ho, (int, float)) and math.isfinite(info_a_ho))
                            or info_a_ho < 0.5
                            or (
                                isinstance(info_b_ho, (int, float))
                                and math.isfinite(info_b_ho)
                                and info_a_ho < info_b_ho
                            )
                        )
                    )
                    if b_active and a_not_dom and (est_b in predicted or est_a in predicted):
                        pair_ok = True
                        break
                if pair_ok:
                    oks += 1
            elif predicted & last_names:
                oks += 1
        if tot == 0:
            return False, "no computable motif on training segments"
        return (oks / tot >= 0.5), f"{oks}/{tot} flux(es): isolated training motif verified on held-out segment"
    except Exception as exc:
        return False, f"holdout error: {exc}"


def _analysis_fingerprint(res: Dict[str, Any]) -> Tuple[str, str]:
    """Extract canonical data fingerprint and optional replication_id for deduplication."""
    manifest = res.get("manifest", {}) if isinstance(res, dict) else {}
    fp = str(
        manifest.get("values_hash_sha256")
        or manifest.get("data_hash_sha256")
        or ""
    ).strip()
    md = res.get("prediction_metadata", {}) if isinstance(res, dict) else {}
    rep_id = str(md.get("replication_id") or "").strip()
    return fp, rep_id


def predict_universal(analyses: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
    """Locked cross-study motif prediction; refuses unless >= 5 independent validated replications pass."""
    reasons: List[str] = []
    if not isinstance(question, str) or not question.strip():
        reasons.append(
            "refined research question missing: state the hypothesis and falsification criterion"
        )
    if not isinstance(analyses, list) or len(analyses) < 5:
        n_got = len(analyses) if isinstance(analyses, list) else 0
        reasons.append(f"insufficient analyses: {n_got}/5 minimum required on the same protocol")
    if reasons:
        return {
            "status": "refused",
            "prediction": None,
            "reasons": reasons,
            "note": "prediction refused — gather >= 5 comparable validated analyses first",
        }

    # Deduplication guard (v7.9.0): refuse repeated copies of the same analysis or identical data hash
    seen_obj_ids: Set[int] = set()
    seen_hashes: Set[str] = set()
    seen_rep_ids: Set[str] = set()
    n_dup_obj = 0
    n_dup_hash = 0
    n_dup_rep = 0
    n_missing_hash = 0
    for res in analyses:
        oid = id(res)
        if oid in seen_obj_ids:
            n_dup_obj += 1
        seen_obj_ids.add(oid)
        fp, rep_id = _analysis_fingerprint(res)
        if not fp:
            n_missing_hash += 1
        else:
            if fp in seen_hashes:
                n_dup_hash += 1
            seen_hashes.add(fp)
        if rep_id:
            if rep_id in seen_rep_ids:
                n_dup_rep += 1
            seen_rep_ids.add(rep_id)
    if n_dup_obj > 0 or n_dup_hash > 0 or n_dup_rep > 0 or n_missing_hash > 0:
        reasons.append(
            f"duplicate or unidentifiable replications detected "
            f"(distinct_objects={len(seen_obj_ids)}/{len(analyses)}, "
            f"distinct_data_hashes={len(seen_hashes)}/{len(analyses)}, "
            f"duplicate_rep_ids={n_dup_rep}): requires >= 5 independent datasets"
        )

    metas = []
    for i, res in enumerate(analyses):
        md = res.get("prediction_metadata", {}) if isinstance(res, dict) else {}
        qid, pid = md.get("question_id"), md.get("protocol_id")
        if not qid or not pid:
            reasons.append(f"analysis {i}: missing question_id/protocol_id (protocol identity required)")
        else:
            metas.append((str(qid), str(pid)))
    if metas and (len(metas) != len(analyses) or len(set(metas)) != 1):
        reasons.append("incompatible analyses: question_id or protocol_id mismatch")

    for i, res in enumerate(analyses):
        g = res.get("grade", {}).get("grade") if isinstance(res, dict) else None
        if g not in ("A", "B"):
            reasons.append(f"analysis {i}: grade is {g} (requires A or B)")

        cfg_res = res.get("config", {}) if isinstance(res, dict) else {}
        l7_res = res.get("levels", {}).get("L7_interactions", {}) if isinstance(res, dict) else {}
        if cfg_res.get("run_complexity_diagnostics") is not True or l7_res.get("status") != "ok":
            reasons.append(
                f"analysis {i}: exploratory L7 complexity diagnostics not active/available "
                "(requires run_complexity_diagnostics=True)"
            )

        scan = res.get("scan", {}) if isinstance(res, dict) else {}
        p_corr = scan.get(
            "p_channel_adjusted",
            scan.get("p_scan_null", scan.get("p_permutation_scan_corrected", scan.get("p_permutation"))),
        )
        if not (isinstance(p_corr, (int, float)) and math.isfinite(p_corr) and p_corr <= 0.05):
            reasons.append(f"analysis {i}: adjusted scan p={p_corr} (requires <= 0.05)")

        wf_dict = res.get("walk_forward", {}) if isinstance(res, dict) else {}
        wf = wf_dict.get("persistence_rate", wf_dict.get("mean_f1"))
        wf_votes = wf_dict.get("n_voted", wf_dict.get("n_splits_used", 0))
        if not (isinstance(wf, (int, float)) and wf >= 0.50 and wf_votes >= 2):
            reasons.append(f"analysis {i}: walk-forward persistence={wf}, votes={wf_votes} (requires >= 0.50 and >= 2)")

        stab = (
            res.get("falsification", {}).get("multi_window", {}).get("stability")
            if isinstance(res, dict)
            else None
        )
        if not (isinstance(stab, (int, float)) and stab >= 0.60):
            reasons.append(f"analysis {i}: multi-window stability={stab} (requires >= 0.60)")

    motifs = [_motif_of_analysis(r) for r in analyses]
    cnt: Counter[Tuple[str, str]] = Counter()
    for m in motifs:
        for pair in m:
            cnt[pair] += 1
    common = [pair for pair, c in cnt.items() if c >= 3]
    if not common:
        reasons.append("no shared motif: no complementary pair appears in >= 3 analyses")

    hold_ok: List[bool] = []
    hold_details: List[str] = []
    for i, res in enumerate(analyses):
        ok, det = _holdout_motif_check(res, common_pairs=common)
        hold_ok.append(ok)
        hold_details.append(f"analysis {i}: {det}")
    if sum(hold_ok) / max(len(hold_ok), 1) < 0.5:
        reasons.append(
            f"held-out segment check failed: {sum(hold_ok)}/{len(hold_ok)} pass (requires >= 50%)"
        )

    if reasons:
        return {
            "status": "refused",
            "prediction": None,
            "reasons": reasons,
            "holdout_details": hold_details,
            "note": "prediction refused — motif is not yet independently replicated",
        }

    common_sorted = sorted(common, key=lambda pr: cnt[pr], reverse=True)[:3]
    motif = [
        {"estimator_a": a, "estimator_b": b, "n_analyses_sharing": int(cnt[(a, b)])}
        for a, b in common_sorted
    ]
    all_pre_holdout = all(
        res.get("levels", {}).get("L7_interactions", {}).get("motif_selection_scope")
        == "pre_holdout_segments_only"
        and res.get("levels", {}).get("L7_interactions", {}).get("segment_boundary_scope")
        == "pre_holdout_prefix_only"
        for res in analyses
    )
    return {
        "status": "allowed",
        "question": question,
        "n_independent_replications": len(seen_hashes),
        "motif": motif,
        "prediction": {
            "type": "next_segment_profile",
            "statement": (
                "IF the regime holds, THEN the next segment should show late estimator (b) "
                "informative (|Cohen-d| >= 0.8) and early estimator (a) non-informative (< 0.5)."
            ),
            "pairs": motif,
            "interval": "late informativeness |Cohen-d| >= 0.8, early < 0.5 (never point prediction)",
            "condition": "same protocol, same question, >= 5 independent Grade A/B replications",
        },
        "falsifiable_test": (
            "Analyze the next segment with analyze(): if late estimator (b) is NOT among top "
            "informative estimators, the motif prediction is falsified and rejected."
        ),
        "holdout_details": hold_details,
        "validation_status": "pre_holdout_verified" if all_pre_holdout else "exploratory",
        "motif_selection_scope": (
            "pre_holdout_segments_only" if all_pre_holdout else "legacy_full_series"
        ),
        "segment_boundary_scope": (
            "pre_holdout_prefix_only" if all_pre_holdout else "legacy_full_series"
        ),
        "note": "Interval motif prediction only; must be verified on independent unseen datasets.",
    }

# ==============================================================================
# MODULE: pipeline.py  (sha256 70f6cc6517bd1ce4435b7756c5e4375b1c4edb2de7d4d5ed1412feb1bbfc2f9b)
# ==============================================================================
"""Main analysis pipeline: analyze(), auto-channel selection, and report generation."""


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
            _p1b = apply_four_noise_tests_per_estimator(ds.target, window=max(40, min(128, ds.n // 5)), step=5, seed=cfg.seed)
            _n_exec_mc = min(int(cfg.n_mc_paths), int(cfg.mc_integral_max_paths))
            _p1c = monte_carlo_29_agents_integral(ds.target, n_paths=_n_exec_mc, seed=cfg.seed, tau_strategy=cfg.tau_strategy)
            _p1c["n_paths_requested"] = int(cfg.n_mc_paths)
            _p1c["n_paths_executed"] = _n_exec_mc
            _p1c["cap_applied"] = int(cfg.n_mc_paths) > int(cfg.mc_integral_max_paths)
            _sp1 = best.get("idx") if best.get("status") == "ok" else None
            _det_p1 = str(best.get("detector", "level_shift"))
            _p1d = (
                calibrate_pre_post_iaaft(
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

    user_guidance = build_user_guidance(ds, best, grade, falsif, wf, holographic_vo2)
    l5_info = levels.get("L5_complexity", {})
    t_log_target = l5_info.get(
        "t_log",
        {"status": "not_computed", "calibrated": False, "t_log": float("nan")},
    )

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

# ==============================================================================
# MODULE: regression.py  (sha256 9571862745a8b28bd4c6b545701ddf1546e8313af6dabad5bbe8809ff090fe16)
# ==============================================================================
"""Fast built-in regression test suite (--self-test)."""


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

        ok_all = all(c["passed"] for c in checks)
        print(
            f"[REGRESSION] {'ALL PASSED' if ok_all else 'FAILED'}: "
            f"{sum(c['passed'] for c in checks)}/{len(checks)}"
        )
        for c in checks:
            print(f"  {'PASS' if c['passed'] else 'FAIL'} {c['name']} {c['detail']}")
        return {"all_passed": ok_all, "checks": checks}

# ==============================================================================
# MODULE: cli.py  (sha256 a1d89cb45d7d7dffc4b79dedb31582306ed5dea2f2ccb32ff451a7435bec8d39)
# ==============================================================================
"""Command-line interface for UNIVERSAL_LOG."""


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
    n_stubs = 1  # Danco
    lines += [
        "",
        f"Estimators registered: {len(ESTIMATORS)} total "
        f"(13 unique dimension estimators evaluated in default L5 contrast; "
        f"Danco is a permanent NaN stub; PersistentHomology uses ripser if installed else autonomous H0_UnionFind; "
        f"{n_stubs} stub total).",
        "Surrogate null: Kendall/Marriott-Pope bias-corrected AR(1), integrated ARIMA(1,1,0) when phi_within >= 0.75 and phi_diff1 >= 0.25, "
        "and pipeline-matched raw-to-volatility surrogates (vol_arima_0_1_0 / vol_arima_1_1_0 / vol_ar1) on volatility_shift.",
        "Grading: compound falsification failure (AR/ARIMA + unstable/WF/white-noise/split-half, or unstable + opposite split-half) drops to Grade D.",
        "Multi-regime (v7.7.0): two-pass binary segmentation + isolated adjacent-regime Marriott-Pope AR(1)/ARIMA(1,1,0) surrogate pruning with Holm-Bonferroni correction and smooth-trend jump guard (separate from single-threshold A-D grade).",
        "Multivariate surrogate (v7.8.0): Cholesky-coupled Marriott-Pope AR(1)/ARIMA(1,1,0) surrogate null preserving both per-channel temporal autocorrelation and K x K instantaneous cross-channel innovation covariance.",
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


# ============================================================================
# Contextual Tension Grammar (domain-agnostic, v8.11.3-tg1)
# - No domain names, no hand-tuned composite score, no averaging across anchors.
# - Signature of a target is conditional on the context fluxes.
# - Ablation = remove one context flux, then record the verdict transformation.
# - Verdicts are discrete and falsification-first.
# ============================================================================
import itertools
from scipy.spatial.distance import pdist, squareform

def _tg_higuchi_fd(x, kmax=4):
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
    lengths = np.asarray(lengths, dtype=float)
    ks = np.arange(1, kmax + 1, dtype=float)
    if not np.all(np.isfinite(lengths)) or np.all(lengths <= 0):
        return float("nan")
    slope = float(np.polyfit(np.log(ks), np.log(lengths), 1)[0])
    return -slope


def _tg_permutation_entropy(x, order=3):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < order + 1:
        return float("nan")
    counts = {}
    for i in range(n - order + 1):
        key = tuple(np.argsort(x[i:i + order]))
        counts[key] = counts.get(key, 0) + 1
    values = np.asarray(list(counts.values()), dtype=float)
    p = values / values.sum()
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(order)))


def _tg_levina_bickel_dim(x, m=3, tau=1, k=2):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < m * tau + k + 2:
        return float("nan")
    embedding = np.asarray([x[i:i + m * tau:tau] for i in range(n - (m - 1) * tau)])
    if len(embedding) < k + 2:
        return float("nan")
    distances = squareform(pdist(embedding))
    np.fill_diagonal(distances, np.inf)
    d_k = np.sort(distances, axis=1)[:, k - 1]
    d_1 = np.sort(distances, axis=1)[:, 0]
    mask = (d_1 > 0) & np.isfinite(d_k) & np.isfinite(d_1)
    if int(mask.sum()) < 3:
        return float("nan")
    return float(np.mean(np.log(d_k[mask] / d_1[mask])) ** -1)


def _tg_spectral_slope(x):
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


def _tg_ridge_residual(target, context):
    y = np.asarray(target, dtype=float)
    X = np.asarray(context, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, p = X.shape
    if p == 0:
        return y.copy()
    Xc = X - np.mean(X, axis=0, keepdims=True)
    yc = y - float(np.mean(y))
    scale = max(1.0, float(np.trace(Xc.T @ Xc)) / p)
    ridge = 1e-6 * scale
    matrix = Xc.T @ Xc + ridge * np.eye(p)
    coefficients = np.linalg.solve(matrix, Xc.T @ yc)
    return yc - Xc @ coefficients


def _tg_block_permute(x, block=3, rng=None):
    x = np.asarray(x, dtype=float)
    blocks = [x[i:i + block] for i in range(0, len(x), block)]
    rng.shuffle(blocks)
    return np.concatenate(blocks)


def _tg_contextual_signature(residual, n_permutations=100, block=3, seed=42):
    residual = np.asarray(residual, dtype=float)
    rng = np.random.default_rng(int(seed))
    observed = {
        "dsat": _tg_higuchi_fd(residual),
        "dcrit": _tg_permutation_entropy(residual),
        "ddiv": _tg_levina_bickel_dim(residual),
        "dnull": _tg_spectral_slope(residual),
    }
    nulls = {name: [] for name in observed}
    for _ in range(int(n_permutations)):
        permuted = _tg_block_permute(residual, block=block, rng=rng)
        nulls["dsat"].append(_tg_higuchi_fd(permuted))
        nulls["dcrit"].append(_tg_permutation_entropy(permuted))
        nulls["ddiv"].append(_tg_levina_bickel_dim(permuted))
        nulls["dnull"].append(_tg_spectral_slope(permuted))
    zscores = {}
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


def _tg_verdict(signature, n_points):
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


def run_contextual_tension_grammar(
    df: pd.DataFrame,
    control: Optional[str] = None,
    target: Optional[str] = None,
    fluxes: Optional[Sequence[str]] = None,
    seed: int = 42,
    n_permutations: int = 100,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Domain-agnostic contextual tension grammar.

    For every eligible target, its signature is computed after removing the
    linear projection of the available context fluxes. Removing one context
    flux changes the residual and therefore can change the discrete verdict.
    No composite score, averaging, or domain-specific heuristic is used.
    """
    dataset = load_universal_dataset(
        df,
        control=control,
        target=target,
        fluxes=fluxes,
        source_name="contextual-tension-grammar",
    )
    numeric_columns = [dataset.control_name, dataset.target_name] + list(dataset.flux_names)
    numeric_columns = list(dict.fromkeys(numeric_columns))
    all_fluxes = [name for name in numeric_columns if name != dataset.control_name]
    signature_rows = []
    ablation_rows = []
    pair_rows = []
    for target_name in all_fluxes:
        context_names = [name for name in all_fluxes if name != target_name]
        y = np.asarray(dataset.fluxes[target_name], dtype=float)
        context_matrix = (
            np.column_stack([dataset.fluxes[name] for name in context_names])
            if context_names else np.zeros((len(y), 0))
        )
        residual_full = _tg_ridge_residual(y, context_matrix)
        signature_full = _tg_contextual_signature(
            residual_full,
            n_permutations=n_permutations,
            seed=int(seed) + abs(hash(target_name)) % 1000,
        )
        verdict_full = _tg_verdict(signature_full, len(y))
        signature_rows.append({
            "system": "input",
            "target": target_name,
            "context": "FULL",
            "n_context": len(context_names),
            "dsat": signature_full["observed"]["dsat"],
            "dcrit": signature_full["observed"]["dcrit"],
            "ddiv": signature_full["observed"]["ddiv"],
            "dnull": signature_full["observed"]["dnull"],
            "z_sat": signature_full["zscores"]["dsat"],
            "z_crit": signature_full["zscores"]["dcrit"],
            "z_div": signature_full["zscores"]["ddiv"],
            "z_null": signature_full["zscores"]["dnull"],
            "tension_gap": signature_full["tension_gap"],
            "verdict": verdict_full,
        })
        for removed_name in context_names:
            reduced_context = [name for name in context_names if name != removed_name]
            reduced_matrix = (
                np.column_stack([dataset.fluxes[name] for name in reduced_context])
                if reduced_context else np.zeros((len(y), 0))
            )
            residual_ablated = _tg_ridge_residual(y, reduced_matrix)
            signature_ablated = _tg_contextual_signature(
                residual_ablated,
                n_permutations=n_permutations,
                seed=int(seed) + abs(hash(target_name + removed_name)) % 1000,
            )
            verdict_ablated = _tg_verdict(signature_ablated, len(y))
            signature_rows.append({
                "system": "input",
                "target": target_name,
                "context": f"REMOVED_{removed_name}",
                "n_context": len(reduced_context),
                "dsat": signature_ablated["observed"]["dsat"],
                "dcrit": signature_ablated["observed"]["dcrit"],
                "ddiv": signature_ablated["observed"]["ddiv"],
                "dnull": signature_ablated["observed"]["dnull"],
                "z_sat": signature_ablated["zscores"]["dsat"],
                "z_crit": signature_ablated["zscores"]["dcrit"],
                "z_div": signature_ablated["zscores"]["ddiv"],
                "z_null": signature_ablated["zscores"]["dnull"],
                "tension_gap": signature_ablated["tension_gap"],
                "verdict": verdict_ablated,
            })
            ablation_rows.append({
                "target": target_name,
                "removed_flux": removed_name,
                "verdict_full": verdict_full,
                "verdict_ablated": verdict_ablated,
                "transformation": f"{verdict_full}->{verdict_ablated}",
                "changed": bool(verdict_full != verdict_ablated),
            })
    signature_table = pd.DataFrame(signature_rows)
    ablation_table = pd.DataFrame(ablation_rows)
    full_verdicts = {
        row["target"]: row["verdict"]
        for row in signature_rows
        if row["context"] == "FULL"
    }
    for control_name, target_name in itertools.permutations(all_fluxes, 2):
        pair_rows.append({
            "control": control_name,
            "target": target_name,
            "control_contextual_verdict": full_verdicts[control_name],
            "target_contextual_verdict": full_verdicts[target_name],
            "pair_verdict": full_verdicts[target_name],
        })
    pair_table = pd.DataFrame(pair_rows)
    result = {
        "status": "ok",
        "n_targets": len(all_fluxes),
        "n_contextual_signatures": len(signature_table),
        "n_ablations": len(ablation_table),
        "n_pair_rotations": len(pair_table),
        "verdict_distribution_full": signature_table[signature_table["context"] == "FULL"]["verdict"].value_counts().to_dict(),
        "ablation_transformation_counts": ablation_table["transformation"].value_counts().to_dict(),
        "ablation_change_rate": float(ablation_table["changed"].mean()) if len(ablation_table) else float("nan"),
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
        result_tg = run_contextual_tension_grammar(
            df_tg,
            control=args.control,
            target=args.target,
            seed=args.seed,
            n_permutations=100,
            output_dir=args.output,
        )
        print(json.dumps({
            "status": result_tg["status"],
            "n_targets": result_tg["n_targets"],
            "verdict_distribution_full": result_tg["verdict_distribution_full"],
            "ablation_transformation_counts": result_tg["ablation_transformation_counts"],
            "ablation_change_rate": result_tg["ablation_change_rate"],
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
            df_p = load_dataframe(args.input)
            ds_p = prepare_dataset(df_p, control_col=args.control, target_col=args.target)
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


# ==============================================================================
# MODULE 14 (v8.9.0): 29-ESTIMATOR MULTI-AGENT LAYER & VOIE 2 TRIANGULATION
# ==============================================================================
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
try:
    from scipy.spatial import cKDTree as _cKDTree
    from scipy.spatial.distance import pdist as _scipy_pdist
    from scipy.sparse.csgraph import minimum_spanning_tree as _scipy_mst
    _HAS_CKDTREE = True
except Exception:
    _HAS_CKDTREE = False
    _scipy_pdist = None
    _scipy_mst = None

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree  # type: ignore
    from scipy.spatial.distance import pdist as _scipy_pdist  # type: ignore
    from scipy.sparse.csgraph import minimum_spanning_tree as _scipy_mst  # type: ignore
    _HAS_CKDTREE = True
except Exception:
    _HAS_CKDTREE = False
    _scipy_pdist = None
    _scipy_mst = None


# ==============================================================================
# 1. TAXONOMIE T_LOG & CONTRATS D'AGENTS
# ==============================================================================

class TLogClass(str, Enum):
    C1_SATURATION = "C1_Saturation"     # d < 4 : régimes contraints / intégrables / courbes 1D
    C2_CRITICALITY = "C2_Criticality"   # d ~ 4 : transition / bord du chaos / géométrie locale
    C3_DIVERGENCE = "C3_Divergence"     # d > 4 : explosion combinatoire / haute dim / chaos fort
    C4_NULL = "C4_Null"                 # Hors-dimension : invariants spectraux, moments, entropie


@dataclass(frozen=True)
class EstimatorContract:
    """Agent contract. `bounds` are soft diagnostic alert thresholds (never hard truncations)."""
    name: str
    tlog_class: TLogClass
    is_dimension: bool
    min_points: int
    embedding_dim: int
    bounds: Tuple[float, float]
    complexity_hint: str
    notes: str = ""
    iaaft_calibratable: bool = True
    iaaft_invariant_marginal: bool = False
    iaaft_boundary_sensitive: bool = False


@dataclass
class AgentResult:
    name: str
    tlog_class: TLogClass
    is_dimension: bool
    value: float
    status: str                  # "ok" | "insufficient_data" | "degenerate" | "error"
    runtime_ms: float
    z_vs_null: Optional[float] = None
    p_vs_null: Optional[float] = None
    null_mean: Optional[float] = None
    null_std: Optional[float] = None
    n_surrogates_requested: int = 0
    n_surrogates_valid: int = 0
    n_surrogates_out_of_range: int = 0
    n_surrogates_failed: int = 0
    p_min_effective: Optional[float] = None
    p_vs_null_sym: Optional[float] = None
    surrogate_values: Optional[List[float]] = None
    surrogate_valid_indices: Optional[List[int]] = None
    surrogate_statuses: Optional[List[str]] = None
    surrogate_all_values: Optional[List[Optional[float]]] = None


@dataclass
class HolographicVector:
    n_points: int
    d_sat: float
    d_crit: float
    d_div: float
    d_null_score: float
    tension_gap: float           # d_div - d_sat (signal de non-convergence Voie 2)
    tlog_sat: float
    tlog_crit: float
    tlog_div: float
    regime_signature: str        # "SATURATED" | "NONLINEAR_STRUCTURE" | "TENSION_SPLIT" | ...
    tau_used: int = 1
    tau_strategy: str = "fixed"
    p_maxT_global: Optional[float] = None
    p_maxT_by_agent: Optional[Dict[str, float]] = None
    M_maxT_obs: Optional[float] = None
    M_maxT_null95: Optional[float] = None
    maxT_driver_agent: Optional[str] = None
    n_input: int = 0
    n_dropped_nonfinite: int = 0
    nan_policy: str = "compact_finite"
    results: Dict[str, AgentResult] = field(default_factory=dict)


# ==============================================================================
# 2. CACHE PARTAGÉ PAR FENÊTRE (ÉLIMINE LES RECALCULS O(N^2))
# ==============================================================================

def _acf_tau(arr: np.ndarray, max_lag: int = 30) -> int:
    """First lag where autocorrelation drops <= 1/e (fallback 1)."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc))
    if var <= 1e-12 or len(x) < 20:
        return 1
    thr = math.exp(-1.0)
    for lag in range(1, min(max_lag, len(x) // 6)):
        ac = float(np.dot(xc[:-lag], xc[lag:]) / var)
        if ac <= thr:
            return int(lag)
    return 1


def _ami_tau(arr: np.ndarray, max_lag: int = 30, bins: int = 12) -> int:
    """First local minimum of Average Mutual Information (fallback _acf_tau)."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    n = len(x)
    if n < 30 or float(np.ptp(x)) <= 1e-12:
        return 1
    edges = np.linspace(float(np.min(x)), float(np.max(x)) + 1e-12, bins + 1)
    q = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    lim = min(max_lag, n // 6)
    amis: List[float] = []
    for lag in range(1, lim + 1):
        a = q[:-lag]
        b = q[lag:]
        joint = np.bincount(a * bins + b, minlength=bins * bins).reshape(bins, bins).astype(np.float64)
        p_xy = joint / float(len(a))
        p_x = np.sum(p_xy, axis=1, keepdims=True)
        p_y = np.sum(p_xy, axis=0, keepdims=True)
        nz = p_xy > 0.0
        denom = p_x * p_y
        mi = float(np.sum(p_xy[nz] * np.log(p_xy[nz] / np.maximum(denom[nz], 1e-18))))
        amis.append(mi)
        if len(amis) >= 3 and amis[-2] < amis[-3] and amis[-2] <= amis[-1]:
            return int(lag - 1)
    return _acf_tau(x, max_lag=max_lag)


class SharedSignalContext:
    """
    Calcule paresseusement et met en cache les structures coûteuses partagées
    entre plusieurs agents sur une même fenêtre de signal 1D.
    """

    def __init__(self, series: Sequence[float], max_embed_pts: int = 300, default_tau: int = 1) -> None:
        arr = np.asarray(series, dtype=np.float64).ravel()
        self.finite_mask = np.isfinite(arr)
        self.n_input = int(arr.size)
        self.n_dropped_nonfinite = int((~self.finite_mask).sum())
        self.nan_policy = "compact_finite"
        self.raw = arr[self.finite_mask]
        self.n = int(self.raw.size)
        self.max_embed_pts = int(max_embed_pts)
        self.default_tau = max(1, int(default_tau))

        self._std: Optional[float] = None
        self._ptp: Optional[float] = None
        self._psd: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._embeddings: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        self._knn_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._pdist_cache: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}
        self._vis_adj: Optional[np.ndarray] = None
        self._mfdfa_h: Dict[Tuple[float, ...], Optional[np.ndarray]] = {}

    @property
    def std(self) -> float:
        if self._std is None:
            self._std = float(np.std(self.raw)) if self.n > 0 else 0.0
        return self._std

    @property
    def ptp(self) -> float:
        if self._ptp is None:
            self._ptp = float(np.ptp(self.raw)) if self.n > 0 else 0.0
        return self._ptp

    def embedding(self, dim: int, tau: int = 1, cap: Optional[int] = None) -> Optional[np.ndarray]:
        cap_eff = self.max_embed_pts if cap is None else cap
        key = (dim, tau, cap_eff)
        if key in self._embeddings:
            return self._embeddings[key]
        m = self.n - (dim - 1) * tau
        if m < 10 or dim < 1:
            self._embeddings[key] = None
            return None
        idx = np.arange(m)[:, None] + np.arange(dim)[None, :] * tau
        emb = self.raw[idx]
        if cap_eff > 0 and len(emb) > cap_eff:
            sel = np.linspace(0, len(emb) - 1, cap_eff, dtype=int)
            emb = emb[sel]
        self._embeddings[key] = emb
        return emb

    def knn(self, dim: int, k: int, tau: int = 1, cap: Optional[int] = None) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Retourne (emb, distances_kNN, indices_kNN) en O(N log N) via cKDTree si dispo."""
        emb = self.embedding(dim, tau=tau, cap=cap)
        if emb is None or len(emb) <= k + 1:
            return None
        cap_eff = self.max_embed_pts if cap is None else cap
        key = (dim, k, tau, cap_eff)
        if key in self._knn_cache:
            return self._knn_cache[key]

        k_eff = min(k, len(emb) - 1)
        if _HAS_CKDTREE:
            tree = _cKDTree(emb)
            dists, idxs = tree.query(emb, k=k_eff + 1)
            dists = dists[:, 1:]
            idxs = idxs[:, 1:]
        else:
            diff = emb[:, None, :] - emb[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=2))
            np.fill_diagonal(dmat, np.inf)
            part = np.argpartition(dmat, kth=k_eff - 1, axis=1)[:, :k_eff]
            nd = np.take_along_axis(dmat, part, axis=1)
            order = np.argsort(nd, axis=1)
            idxs = np.take_along_axis(part, order, axis=1)
            dists = np.take_along_axis(nd, order, axis=1)

        self._knn_cache[key] = (emb, dists, idxs)
        return self._knn_cache[key]

    def pdist(self, dim: int, tau: int = 1, cap: Optional[int] = None) -> Optional[np.ndarray]:
        """Distances par paires en C (scipy.spatial.distance.pdist) avec cache par fenêtre."""
        cap_eff = self.max_embed_pts if cap is None else cap
        key = (dim, tau, cap_eff)
        if key in self._pdist_cache:
            return self._pdist_cache[key]
        emb = self.embedding(dim=dim, tau=tau, cap=cap)
        if emb is None or len(emb) < 15:
            self._pdist_cache[key] = None
            return None
        if _scipy_pdist is not None:
            d = _scipy_pdist(emb, metric="euclidean")
        else:
            diff = emb[:, None, :] - emb[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=2))
            d = dmat[np.triu_indices_from(dmat, k=1)]
        d = d[d > 0.0]
        self._pdist_cache[key] = d if len(d) >= 10 else None
        return self._pdist_cache[key]

    def psd(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._psd is None:
            x = self.raw - np.mean(self.raw)
            fft_vals = np.fft.rfft(x)
            power = (np.abs(fft_vals) ** 2) / max(self.n, 1)
            freqs = np.fft.rfftfreq(self.n, d=1.0)
            self._psd = (freqs[1:], power[1:])
        return self._psd

    def visibility_adjacency(self, cap: int = 200) -> Optional[np.ndarray]:
        """Graphe de visibilité naturelle (partagé entre VisibilityGraph et GraphCluster)."""
        if self._vis_adj is not None:
            return self._vis_adj
        if self.n < 20:
            return None
        x = self.raw
        if len(x) > cap:
            x = x[np.linspace(0, len(x) - 1, cap, dtype=int)]
        n = len(x)
        adj = np.zeros((n, n), dtype=np.uint8)
        for i in range(n - 1):
            max_slope = -np.inf
            xi = x[i]
            for j in range(i + 1, n):
                slope = (x[j] - xi) / (j - i)
                if slope > max_slope:
                    max_slope = slope
                    adj[i, j] = 1
                    adj[j, i] = 1
        self._vis_adj = adj
        return adj

    def mfdfa_h(self, q_list: Sequence[float]) -> Optional[np.ndarray]:
        key = tuple(float(q) for q in q_list)
        if key in self._mfdfa_h:
            return self._mfdfa_h[key]
        x = self.raw
        if len(x) < 40 or self.std == 0.0:
            self._mfdfa_h[key] = None
            return None
        y = np.cumsum(x - np.mean(x))
        scales = [s for s in (4, 8, 12, 16, 24, 32) if s <= len(y) // 4]
        if len(scales) < 3:
            self._mfdfa_h[key] = None
            return None

        qs = np.asarray(key, dtype=np.float64)
        fq_mat = np.full((len(qs), len(scales)), np.nan, dtype=np.float64)
        for si, s in enumerate(scales):
            n_seg = len(y) // s
            if n_seg < 2:
                continue
            segs = y[: n_seg * s].reshape(n_seg, s)
            t = np.arange(s, dtype=np.float64)
            t_c = t - t.mean()
            denom = float(np.sum(t_c * t_c))
            slopes = np.sum((segs - segs.mean(axis=1, keepdims=True)) * t_c, axis=1) / denom
            intercepts = segs.mean(axis=1) - slopes * t.mean()
            trends = slopes[:, None] * t[None, :] + intercepts[:, None]
            vars_s = np.maximum(np.mean((segs - trends) ** 2, axis=1), 1e-18)
            for qi, q in enumerate(qs):
                if abs(q) < 1e-9:
                    fq_mat[qi, si] = float(np.exp(0.5 * np.mean(np.log(vars_s))))
                else:
                    fq_mat[qi, si] = float((np.mean(vars_s ** (q / 2.0))) ** (1.0 / q))

        log_s = np.log(np.asarray(scales, dtype=np.float64))
        hs = np.full(len(qs), np.nan, dtype=np.float64)
        for qi in range(len(qs)):
            row = fq_mat[qi]
            ok = np.isfinite(row) & (row > 0.0)
            if int(np.sum(ok)) >= 3:
                hs[qi] = float(np.polyfit(log_s[ok], np.log(row[ok]), 1)[0])
        self._mfdfa_h[key] = hs
        return hs


# ==============================================================================
# 3. GÉNÉRATEUR DE SUBSTITUTS (IAAFT / AR1 / PERMUTATION) ANTI-SURAJUSTEMENT
# ==============================================================================

def generate_surrogate(
    series: np.ndarray,
    mode: str = "iaaft",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(42)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 8:
        return x.copy()

    if mode == "perm":
        return rng.permutation(x)

    if mode == "ar1":
        mu = float(np.mean(x))
        xc = x - mu
        denom = float(np.dot(xc[:-1], xc[:-1]))
        phi = float(np.dot(xc[:-1], xc[1:]) / denom) if denom > 1e-12 else 0.0
        phi = float(np.clip(phi, -0.98, 0.98))
        resid = xc[1:] - phi * xc[:-1]
        out = np.empty(n, dtype=np.float64)
        out[0] = xc[0]
        drawn = rng.choice(resid, size=n - 1, replace=True)
        for i in range(1, n):
            out[i] = phi * out[i - 1] + drawn[i - 1]
        return out + mu

    # Default: Adaptive IAAFT (v8.10.2)
    surr, _ = generate_surrogate_iaaft_adaptive(x, rng, max_iter=100, tol_fft=1e-3, return_projections=False)
    return surr


@dataclass
class IAAFTDiagnostics:
    """Diagnostics de convergence IAAFT par substitut (v8.10.6 enrichi)."""
    n_iterations: int
    stop_reason: str
    eps_fft_final: float
    eps_fft_best: float
    eps_fft_centered_final: float
    eps_fft_band_low: float
    eps_fft_band_mid: float
    eps_fft_band_high: float
    eps_rank_final: float
    eps_rank_spectrum: float
    eps_fft_history: List[float]
    eps_rank_history: List[float]
    spectrum_exact: Optional[np.ndarray] = None
    amplitude_exact: Optional[np.ndarray] = None
    best_iteration: int = 0
    eps_fft_selected: float = float("nan")


def generate_surrogate_iaaft_adaptive(
    series: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 100,
    tol_fft: float = 1e-3,
    plateau_window: int = 5,
    plateau_tol: float = 1e-6,
    return_projections: bool = True,
    return_best: bool = False,
) -> Tuple[np.ndarray, IAAFTDiagnostics]:
    """IAAFT adaptatif v8.10.6 : traçabilité best_iteration et option return_best garantissant
    que le substitut retourné correspond exactement à eps_fft_selected."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 8:
        return x.copy(), IAAFTDiagnostics(0, "insufficient", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [], [], None, None, 0, 0.0)

    sorted_x = np.sort(x)
    amp_target = np.abs(np.fft.rfft(x))
    amp_target_c = np.abs(np.fft.rfft(x - np.mean(x)))
    norm_target = max(float(np.linalg.norm(amp_target)), 1e-18)
    norm_target_c = max(float(np.linalg.norm(amp_target_c[1:])), 1e-18)
    norm_sorted = max(float(np.linalg.norm(sorted_x)), 1e-18)

    n_freq = len(amp_target)
    b_low = max(2, n_freq // 8)
    b_mid = max(b_low + 1, n_freq // 3)

    surr = rng.permutation(x)
    eps_fft_hist: List[float] = []
    eps_rank_hist: List[float] = []
    spectrum_exact = surr.copy()
    amplitude_exact = surr.copy()
    best_amplitude_exact = surr.copy()
    best_spectrum_exact = surr.copy()
    stop_reason = "max_iter"
    n_iter = 0
    best_iter = 0
    eps_fft_best = float("inf")
    diff = np.zeros_like(amp_target)

    for it in range(max_iter):
        n_iter = it + 1
        phases = np.angle(np.fft.rfft(surr))
        spec = amp_target * np.exp(1j * phases)
        spectrum_exact = np.fft.irfft(spec, n=n)

        ranks = np.argsort(np.argsort(spectrum_exact))
        amplitude_exact = sorted_x[ranks]

        amp_curr = np.abs(np.fft.rfft(amplitude_exact))
        diff = amp_target - amp_curr
        eps_fft = float(np.linalg.norm(diff) / norm_target)
        eps_fft_hist.append(eps_fft)
        if eps_fft < eps_fft_best:
            eps_fft_best = eps_fft
            best_iter = n_iter
            best_amplitude_exact = amplitude_exact.copy()
            best_spectrum_exact = spectrum_exact.copy()

        eps_rank = float(np.linalg.norm(np.sort(amplitude_exact) - sorted_x) / norm_sorted)
        eps_rank_hist.append(eps_rank)

        if eps_fft < tol_fft:
            stop_reason = "converged_fft"
            break
        if len(eps_fft_hist) > plateau_window:
            recent = eps_fft_hist[-plateau_window:]
            if max(abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))) < plateau_tol:
                stop_reason = "plateau"
                break
        surr = amplitude_exact

    selected_amp = best_amplitude_exact if return_best else amplitude_exact
    selected_spec = best_spectrum_exact if return_best else spectrum_exact
    amp_sel = np.abs(np.fft.rfft(selected_amp))
    diff_sel = amp_target - amp_sel
    eps_fft_selected = float(np.linalg.norm(diff_sel) / norm_target)
    amp_sel_c = np.abs(np.fft.rfft(selected_amp - np.mean(selected_amp)))
    diff_c = amp_target_c[1:] - amp_sel_c[1:]
    eps_fft_centered = float(np.linalg.norm(diff_c) / norm_target_c)
    eps_band_low = float(np.linalg.norm(diff_sel[1:b_low]) / max(float(np.linalg.norm(amp_target[1:b_low])), 1e-18))
    eps_band_mid = float(np.linalg.norm(diff_sel[b_low:b_mid]) / max(float(np.linalg.norm(amp_target[b_low:b_mid])), 1e-18))
    eps_band_high = float(np.linalg.norm(diff_sel[b_mid:]) / max(float(np.linalg.norm(amp_target[b_mid:])), 1e-18))
    eps_rank_spectrum = float(np.linalg.norm(np.sort(selected_spec) - sorted_x) / norm_sorted)

    diag = IAAFTDiagnostics(
        n_iterations=n_iter,
        stop_reason=stop_reason,
        eps_fft_final=eps_fft_hist[-1] if eps_fft_hist else float("nan"),
        eps_fft_best=eps_fft_best if eps_fft_best < float("inf") else float("nan"),
        eps_fft_centered_final=eps_fft_centered,
        eps_fft_band_low=eps_band_low,
        eps_fft_band_mid=eps_band_mid,
        eps_fft_band_high=eps_band_high,
        eps_rank_final=eps_rank_hist[-1] if eps_rank_hist else float("nan"),
        eps_rank_spectrum=eps_rank_spectrum,
        eps_fft_history=eps_fft_hist,
        eps_rank_history=eps_rank_hist,
        spectrum_exact=selected_spec if return_projections else None,
        amplitude_exact=selected_amp if return_projections else None,
        best_iteration=best_iter,
        eps_fft_selected=eps_fft_selected,
    )
    return selected_amp, diag


def compare_iaaft_projections(
    series: np.ndarray,
    n_surrogates: int = 99,
    seed: int = 42,
    max_iter: int = 100,
    tol_fft: float = 1e-3,
) -> Dict[str, Any]:
    """Compare amplitude-exact vs spectrum-exact IAAFT projections across calibratable agents."""
    from scipy.stats import spearmanr
    orch = MultiAgentOrchestrator(max_workers=1)
    ctx_obs = SharedSignalContext(series)
    rng = np.random.default_rng(seed)

    amp_surrs: List[np.ndarray] = []
    spec_surrs: List[np.ndarray] = []
    diags: List[IAAFTDiagnostics] = []
    for _ in range(n_surrogates):
        amp_s, diag = generate_surrogate_iaaft_adaptive(
            ctx_obs.raw, rng, max_iter=max_iter, tol_fft=tol_fft, return_projections=True
        )
        amp_surrs.append(amp_s)
        spec_surrs.append(diag.spectrum_exact if diag.spectrum_exact is not None else amp_s)
        diags.append(diag)

    amp_ctxs = [SharedSignalContext(s) for s in amp_surrs]
    spec_ctxs = [SharedSignalContext(s) for s in spec_surrs]

    comparison: Dict[str, Dict[str, Any]] = {}
    for nm, agent in orch.agents.items():
        if not agent.contract.iaaft_calibratable:
            continue
        r_obs = agent.run(ctx_obs)
        if r_obs.status not in ("ok", "out_of_expected_range"):
            continue
        amp_vals: List[float] = []
        spec_vals: List[float] = []
        for i in range(n_surrogates):
            r_a = agent.run(amp_ctxs[i])
            r_s = agent.run(spec_ctxs[i])
            if r_a.status in ("ok", "out_of_expected_range") and math.isfinite(r_a.value):
                amp_vals.append(r_a.value)
            if r_s.status in ("ok", "out_of_expected_range") and math.isfinite(r_s.value):
                spec_vals.append(r_s.value)
        if len(amp_vals) >= 10 and len(spec_vals) >= 10:
            m_len = min(len(amp_vals), len(spec_vals))
            rho, p_sp = spearmanr(amp_vals[:m_len], spec_vals[:m_len])
            comparison[nm] = {
                "observed": r_obs.value,
                "amp_mean": float(np.mean(amp_vals)),
                "spec_mean": float(np.mean(spec_vals)),
                "delta_mean": float(np.mean(spec_vals) - np.mean(amp_vals)),
                "spearman_amp_vs_spec": float(rho) if math.isfinite(rho) else 0.0,
                "spearman_p": float(p_sp) if math.isfinite(p_sp) else 1.0,
            }

    return {
        "n_surrogates": n_surrogates,
        "convergence_summary": {
            "mean_iterations": float(np.mean([d.n_iterations for d in diags])),
            "stop_reasons": {
                reason: sum(1 for d in diags if d.stop_reason == reason)
                for reason in ("converged_fft", "plateau", "max_iter")
            },
            "mean_eps_fft_final": float(np.mean([d.eps_fft_final for d in diags])),
            "mean_eps_rank_final": float(np.mean([d.eps_rank_final for d in diags])),
        },
        "agent_comparison": comparison,
    }


# ==============================================================================
# 4. IMPLÉMENTATIONS DES 29 ESTIMATEURS (SUR CONTEXTE PARTAGÉ)
# ==============================================================================

def _fn_higuchi(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    n = ctx.n
    kmax = min(10, n // 4)
    if kmax < 2:
        return float("nan")
    lk, ks = [], []
    for k in range(1, kmax + 1):
        lm = []
        for m in range(k):
            seg = x[m::k]
            if len(seg) < 2:
                continue
            norm = (n - 1.0) / (max(len(seg) - 1, 1) * k)
            length = float(np.sum(np.abs(np.diff(seg))) * norm) / k
            if length > 0.0:
                lm.append(length)
        if lm:
            lk.append(math.log(float(np.mean(lm))))
            ks.append(math.log(1.0 / k))
    if len(ks) < 2:
        return float("nan")
    return float(np.polyfit(ks, lk, 1)[0])


def _fn_dfa_dim(ctx: SharedSignalContext) -> float:
    """Retourne la dimension fractale D = 2 - alpha_DFA (harmonisée C1)."""
    hs = ctx.mfdfa_h((2.0,))
    if hs is None or not np.isfinite(hs[0]):
        return float("nan")
    return float(2.0 - hs[0])


def _fn_katz(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    diffs = np.abs(np.diff(x))
    L = float(np.sum(np.sqrt(1.0 + diffs * diffs)))
    if L <= 0.0:
        return float("nan")
    dists = np.sqrt(np.arange(len(x), dtype=np.float64) ** 2 + (x - x[0]) ** 2)
    d = float(np.max(dists))
    if d <= 0.0:
        return float("nan")
    n = len(x) - 1
    denom = math.log10(n) + math.log10(d / L)
    return float(math.log10(n) / denom) if abs(denom) > 1e-12 else float("nan")


def _fn_petrosian(ctx: SharedSignalContext) -> float:
    dx = np.diff(ctx.raw)
    signs = np.sign(dx)
    signs = signs[signs != 0]
    n = len(ctx.raw)
    if len(signs) < 2:
        return 1.0
    n_delta = int(np.sum(signs[1:] != signs[:-1]))
    denom = math.log10(n) + math.log10(n / (n + 0.4 * n_delta))
    return float(math.log10(n) / denom) if abs(denom) > 1e-12 else float("nan")


def _fn_sevcik(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    ptp = ctx.ptp
    if ptp <= 0.0:
        return 1.0
    n = len(x)
    xn = np.linspace(0.0, 1.0, n)
    yn = (x - np.min(x)) / ptp
    L = float(np.sum(np.sqrt(np.diff(xn) ** 2 + np.diff(yn) ** 2)))
    if L <= 0.0:
        return 1.0
    return float(1.0 + math.log(L) / math.log(2.0 * (n - 1)))


def _fn_boxcount(ctx: SharedSignalContext) -> float:
    """v8.10.6: 2D Minkowski-Bouligand polyline box-counting aligned with est_boxcount."""
    x = ctx.raw
    n = ctx.n
    ptp = ctx.ptp
    if n < 32 or ptp <= 0.0:
        return float("nan")
    xn = (x - float(np.min(x))) / ptp
    counts: List[int] = []
    valid_scales: List[int] = []
    for s in (2, 4, 8, 16):
        if s >= n // 2:
            continue
        bx = np.minimum(s - 1, (np.arange(n, dtype=float) / n * s).astype(int))
        by = np.minimum(s - 1, np.floor(xn * s).astype(int))
        n_boxes = 0
        for col in range(s):
            mask = bx == col
            if not np.any(mask):
                continue
            ys = by[mask]
            lo = int(np.min(ys))
            hi = int(np.max(ys))
            idx_first = int(np.argmax(mask))
            if idx_first > 0:
                prev_y = int(by[idx_first - 1])
                lo = min(lo, prev_y)
                hi = max(hi, prev_y)
            n_boxes += hi - lo + 1
        if n_boxes > 0:
            counts.append(n_boxes)
            valid_scales.append(s)
    if len(counts) < 2:
        return float("nan")
    return float(np.polyfit(np.log(np.asarray(valid_scales, dtype=float)), np.log(np.asarray(counts, dtype=float)), 1)[0])


def _fn_hurst_rs(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    if ctx.std == 0.0:
        return float("nan")
    sizes = [s for s in (8, 16, 32, 64, 128) if s <= ctx.n // 2]
    if len(sizes) < 2:
        return float("nan")
    rs_vals, log_s = [], []
    for s in sizes:
        n_seg = ctx.n // s
        segs = x[: n_seg * s].reshape(n_seg, s)
        centered = segs - segs.mean(axis=1, keepdims=True)
        z = np.cumsum(centered, axis=1)
        r = np.ptp(z, axis=1)
        sd = np.std(segs, axis=1)
        ok = sd > 1e-12
        if np.any(ok):
            rs_vals.append(math.log(float(np.mean(r[ok] / sd[ok]))))
            log_s.append(math.log(s))
    if len(rs_vals) < 2:
        return float("nan")
    return float(np.polyfit(log_s, rs_vals, 1)[0])


def _fn_sample_entropy(ctx: SharedSignalContext, m: int = 2, r_frac: float = 0.2) -> float:
    x = ctx.raw[:300] if ctx.n > 300 else ctx.raw
    sd = float(np.std(x))
    if sd == 0.0 or len(x) < m + 5:
        return float("nan")
    r = r_frac * sd

    def _phi(dim: int) -> float:
        n_v = len(x) - dim
        if n_v < 2:
            return 0.0
        emb = np.lib.stride_tricks.sliding_window_view(x[: len(x) - (1 if dim == m else 0)], dim)[:n_v]
        # Chebychev distance par blocs pour limiter la RAM
        dmat = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        np.fill_diagonal(dmat, np.inf)
        return float(np.sum(dmat <= r)) / (n_v * (n_v - 1))

    a = _phi(m + 1)
    b = _phi(m)
    if a <= 0.0 or b <= 0.0:
        return float("nan")
    return float(-math.log(a / b))


def _fn_perm_entropy(ctx: SharedSignalContext, order: int = 3, tau: Optional[int] = None) -> float:
    t_eff = ctx.default_tau if tau is None else int(tau)
    emb = ctx.embedding(order, tau=t_eff, cap=0)
    if emb is None or len(emb) < 5:
        return float("nan")
    perms = np.argsort(emb, axis=1)
    _, counts = np.unique(perms, axis=0, return_counts=True)
    p = counts / float(np.sum(counts))
    h = -float(np.sum(p * np.log(p)))
    return float(h / math.log(math.factorial(order)))


def _fn_spectral_beta(ctx: SharedSignalContext) -> float:
    freqs, power = ctx.psd()
    ok = (freqs > 0.0) & (power > 0.0)
    if int(np.sum(ok)) < 5:
        return float("nan")
    slope = float(np.polyfit(np.log10(freqs[ok]), np.log10(power[ok]), 1)[0])
    return float(-slope)


def _fn_lz_complexity(ctx: SharedSignalContext) -> float:
    """v8.10.6: Kaspar-Schuster LZ76 complexity aligned with est_lz_complexity."""
    x = ctx.raw
    n = len(x)
    if n < 20 or ctx.ptp == 0.0:
        return float("nan")
    med = float(np.median(x))
    s = "".join("1" if v > med else "0" for v in x)
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return float(c / (n / max(math.log2(n), 1e-9)))


def _fn_autocorr1(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    if ctx.std == 0.0:
        return float("nan")
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    return float(np.dot(xc[:-1], xc[1:]) / denom) if denom > 0.0 else float("nan")


def _fn_skew(ctx: SharedSignalContext) -> float:
    sd = ctx.std
    if sd == 0.0:
        return 0.0
    z = (ctx.raw - np.mean(ctx.raw)) / sd
    return float(np.mean(z ** 3))


def _fn_kurtosis(ctx: SharedSignalContext) -> float:
    sd = ctx.std
    if sd == 0.0:
        return 0.0
    z = (ctx.raw - np.mean(ctx.raw)) / sd
    return float(np.mean(z ** 4) - 3.0)


def _fn_corr_dim_d2(ctx: SharedSignalContext) -> float:
    d = ctx.pdist(dim=5, tau=ctx.default_tau)
    if d is None or len(d) < 15:
        return float("nan")
    rs = np.percentile(d, [10, 25, 50, 75])
    if np.any(rs <= 0.0) or len(np.unique(rs)) < 2:
        return float("nan")
    cs = [float(np.mean(d < r)) for r in rs]
    if any(c <= 0.0 for c in cs):
        return float("nan")
    return float(np.polyfit(np.log(rs), np.log(cs), 1)[0])


def _fn_grassberger_procaccia(ctx: SharedSignalContext) -> float:
    slopes = []
    for dim in (3, 4, 5):
        d = ctx.pdist(dim=dim, tau=ctx.default_tau)
        if d is None or len(d) < 15:
            continue
        rs = np.percentile(d, [10, 25, 50, 75])
        if np.any(rs <= 0.0) or len(np.unique(rs)) < 2:
            continue
        cs = [float(np.mean(d < r)) for r in rs]
        if all(c > 0.0 for c in cs):
            slopes.append(float(np.polyfit(np.log(rs), np.log(cs), 1)[0]))
    return float(np.median(slopes)) if slopes else float("nan")


def _fn_information_d1(ctx: SharedSignalContext, dim: int = 3, bins: int = 8) -> float:
    if ctx.ptp == 0.0:
        return float("nan")
    emb = ctx.embedding(dim=dim, tau=ctx.default_tau)
    if emb is None:
        return float("nan")
    hist, _ = np.histogramdd(emb, bins=bins)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist.ravel() / tot
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)) / math.log(bins))


def _fn_two_nn(ctx: SharedSignalContext) -> float:
    res = ctx.knn(dim=5, k=2, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    _, dists, _ = res
    ratio = dists[:, 1] / np.maximum(dists[:, 0], 1e-12)
    ratio = ratio[np.isfinite(ratio) & (ratio > 1.0)]
    if len(ratio) < 10:
        return float("nan")
    return float(1.0 / np.mean(np.log(ratio)))


def _fn_danco(ctx: SharedSignalContext) -> float:
    res = ctx.knn(dim=5, k=6, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    emb, nd, nn_idx = res
    ok = (nd[:, 0] > 1e-12) & np.isfinite(nd[:, -1])
    if int(np.sum(ok)) < 10:
        return float("nan")
    ratios = np.log(nd[ok, -1:] / np.maximum(nd[ok, :-1], 1e-12))
    means = np.mean(ratios, axis=1)
    means = means[means > 0.0]
    if len(means) < 10:
        return float("nan")
    d_mle = float(np.mean(1.0 / means))

    v1 = emb[nn_idx[:, 0]] - emb
    v2 = emb[nn_idx[:, 1]] - emb
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-12) & (n2 > 1e-12)
    if int(np.sum(valid)) >= 10:
        cos_v = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
        mean_cos2 = float(np.mean(cos_v ** 2))
        if mean_cos2 > 1e-8:
            d_ang = 1.0 / mean_cos2
            d_val = 2.0 / (1.0 / d_mle + 1.0 / d_ang) if d_ang < d_mle else d_mle
            return float(min(d_val, float(emb.shape[1])))
    return float(min(d_mle, float(emb.shape[1])))


def _fn_visibility_graph(ctx: SharedSignalContext) -> float:
    adj = ctx.visibility_adjacency()
    if adj is None:
        return float("nan")
    deg = np.sum(adj, axis=1)
    deg = deg[deg >= 2]
    if len(deg) < 10:
        return float("nan")
    dmin = float(np.min(deg))
    denom = float(np.sum(np.log(deg / (dmin - 0.5))))
    return float(1.0 + len(deg) / denom) if denom > 1e-12 else float("nan")


def _fn_fisher_dimension(ctx: SharedSignalContext, bins: int = 16) -> float:
    if ctx.std == 0.0:
        return float("nan")
    hist, _ = np.histogram(ctx.raw, bins=bins, density=True)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist / tot
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p)))) if len(p) else float("nan")


def _fn_levina_bickel(ctx: SharedSignalContext) -> float:
    """Classe 3 : embed=8 pour ne pas brider artificiellement d <= 2."""
    res = ctx.knn(dim=8, k=10, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    _, dists, _ = res
    dists = np.maximum(dists, 1e-12)
    vals = np.mean(np.log(dists[:, -1:] / dists[:, :-1]), axis=1)
    vals = vals[vals > 0.0]
    return float(1.0 / np.mean(vals)) if len(vals) else float("nan")


def _fn_pca_participation(ctx: SharedSignalContext) -> float:
    """Classe 3 : embed=8 pour autoriser PR > 4 en haute dimension."""
    emb = ctx.embedding(dim=8, tau=ctx.default_tau)
    if emb is None:
        return float("nan")
    w = np.linalg.eigvalsh(np.cov(emb.T))
    w = w[w > 0.0]
    if len(w) == 0:
        return float("nan")
    p = w / np.sum(w)
    return float(1.0 / np.sum(p * p))


def _fn_local_pca(ctx: SharedSignalContext) -> float:
    """Classe 3 : embed=8, k=20."""
    res = ctx.knn(dim=8, k=20, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    emb, _, nn_idx = res
    neighbors = emb[nn_idx]
    centered = neighbors - np.mean(neighbors, axis=1, keepdims=True)
    covs = np.einsum("nki,nkj->nij", centered, centered) / max(nn_idx.shape[1] - 1, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(covs), 0.0)
    sums = np.sum(eigvals, axis=1)
    ok = sums > 0.0
    if not np.any(ok):
        return float("nan")
    q = eigvals[ok] / sums[ok, None]
    pr = 1.0 / np.sum(q * q, axis=1)
    return float(np.median(pr))


def _fn_graph_cluster(ctx: SharedSignalContext) -> float:
    adj = ctx.visibility_adjacency()
    if adj is None:
        return float("nan")
    A = adj.astype(np.float64)
    deg = np.sum(A, axis=1)
    tri = np.diag(A @ A @ A)
    denom = deg * (deg - 1.0)
    ok = denom > 0.0
    if not np.any(ok):
        return 0.0
    return float(np.mean(tri[ok] / denom[ok]))


def _fn_persistent_homology(ctx: SharedSignalContext) -> float:
    """H0 entropie persistante via MST en C (scipy.sparse.csgraph) avec repli Union-Find."""
    emb = ctx.embedding(dim=2, tau=ctx.default_tau, cap=180)
    if emb is None or len(emb) < 20:
        return float("nan")
    n = len(emb)
    if _scipy_pdist is not None and _scipy_mst is not None:
        from scipy.spatial.distance import squareform
        dmat = squareform(_scipy_pdist(emb, metric="euclidean"))
        mst = _scipy_mst(dmat)
        d_arr = mst.data
    else:
        diff = emb[:, None, :] - emb[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=2))
        iu, ju = np.triu_indices(n, k=1)
        weights = dmat[iu, ju]
        order = np.argsort(weights)
        parent = np.arange(n, dtype=int)

        def _find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        deaths = []
        for idx in order:
            ra = _find(int(iu[idx]))
            rb = _find(int(ju[idx]))
            if ra != rb:
                parent[rb] = ra
                deaths.append(float(weights[idx]))
                if len(deaths) == n - 1:
                    break
        d_arr = np.asarray(deaths, dtype=np.float64)
    d_arr = d_arr[d_arr > 0.0]
    if len(d_arr) < 3:
        return float("nan")
    p = d_arr / np.sum(d_arr)
    return float(-np.sum(p * np.log(p)))


def _fn_mfa(ctx: SharedSignalContext) -> float:
    h = ctx.mfdfa_h((-4.0, -2.0, 0.0, 2.0, 4.0))
    if h is None or int(np.sum(np.isfinite(h))) < 3:
        return float("nan")
    return float(np.nanmax(h) - np.nanmin(h))


def _fn_mfdfa_spectrum(ctx: SharedSignalContext) -> float:
    qs = (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0)
    h = ctx.mfdfa_h(qs)
    if h is None or int(np.sum(np.isfinite(h))) < 4:
        return float("nan")
    tau = np.asarray(qs) * h - 1.0
    ok = np.isfinite(tau)
    return float(np.nanmax(tau[ok]) - np.nanmin(tau[ok]))


def _fn_lyapunov_rosenstein(ctx: SharedSignalContext, max_t: int = 10) -> float:
    res = ctx.knn(dim=3, k=1, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    emb, _, nn_idx = res
    n = len(emb)
    if n <= max_t + 5:
        return float("nan")
    nn = nn_idx[:, 0]
    divs, ts = [], []
    for dt in range(1, max_t + 1):
        valid = (np.arange(n) + dt < n) & (nn + dt < n) & (np.abs(np.arange(n) - nn) > 2)
        if int(np.sum(valid)) < 5:
            continue
        i_idx = np.where(valid)[0]
        dist = np.linalg.norm(emb[i_idx + dt] - emb[nn[i_idx] + dt], axis=1)
        dist = dist[dist > 1e-12]
        if len(dist) >= 5:
            divs.append(float(np.mean(np.log(dist))))
            ts.append(float(dt))
    if len(ts) < 3:
        return float("nan")
    return float(np.polyfit(ts, divs, 1)[0])


# ==============================================================================
# 5. CLASSE AGENT & REGISTRE COMPLET DES 29 AGENTS
# ==============================================================================

class EstimatorAgent:
    """Agent autonome encapsulant un estimateur, son contrat, son exécution et son audit nul."""

    def __init__(self, contract: EstimatorContract, fn: Callable[[SharedSignalContext], float]) -> None:
        self.contract = contract
        self._fn = fn

    def run(self, ctx: SharedSignalContext) -> AgentResult:
        t0 = time.perf_counter()
        if ctx.n < self.contract.min_points:
            return AgentResult(
                name=self.contract.name,
                tlog_class=self.contract.tlog_class,
                is_dimension=self.contract.is_dimension,
                value=float("nan"),
                status="insufficient_data",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if ctx.std == 0.0:
            return AgentResult(
                name=self.contract.name,
                tlog_class=self.contract.tlog_class,
                is_dimension=self.contract.is_dimension,
                value=float("nan"),
                status="degenerate",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        try:
            val = float(self._fn(ctx))
            if not math.isfinite(val):
                status = "error"
            else:
                lo_b, hi_b = self.contract.bounds
                status = "ok" if (lo_b <= val <= hi_b) else "out_of_expected_range"
        except Exception:
            val = float("nan")
            status = "error"
        return AgentResult(
            name=self.contract.name,
            tlog_class=self.contract.tlog_class,
            is_dimension=self.contract.is_dimension,
            value=val,
            status=status,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def audit_against_null(
        self,
        ctx: SharedSignalContext,
        surrogate_contexts: Sequence[SharedSignalContext],
    ) -> AgentResult:
        res = self.run(ctx)
        n_req = len(surrogate_contexts)
        res.n_surrogates_requested = n_req
        if res.status not in ("ok", "out_of_expected_range"):
            res.n_surrogates_failed = n_req
            return res
        null_vals: List[float] = []
        valid_indices: List[int] = []
        all_statuses: List[str] = []
        all_vals: List[Optional[float]] = []
        n_oor = 0
        n_fail = 0
        for idx_s, sctx in enumerate(surrogate_contexts):
            sr = self.run(sctx)
            all_statuses.append(sr.status)
            if sr.status in ("ok", "out_of_expected_range") and math.isfinite(sr.value):
                null_vals.append(sr.value)
                valid_indices.append(idx_s)
                all_vals.append(float(sr.value))
                if sr.status == "out_of_expected_range":
                    n_oor += 1
            else:
                all_vals.append(None)
                n_fail += 1
        n_val = len(null_vals)
        res.n_surrogates_valid = n_val
        res.n_surrogates_out_of_range = n_oor
        res.n_surrogates_failed = n_fail
        res.p_min_effective = (1.0 / (n_val + 1.0)) if n_val > 0 else None
        res.surrogate_valid_indices = valid_indices
        res.surrogate_statuses = all_statuses
        res.surrogate_all_values = all_vals
        if n_val >= 3:
            arr = np.asarray(null_vals, dtype=np.float64)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1))
            res.null_mean = mu
            res.null_std = sd
            res.z_vs_null = (res.value - mu) / sd if sd > 1e-12 else 0.0
            exceed = int(np.sum(np.abs(arr - mu) >= abs(res.value - mu)))
            res.p_vs_null = (exceed + 1.0) / (n_val + 1.0)
            # Symmetric rank statistic on S = {S_obs, S_1, ..., S_B} centered at median(S)
            combined = np.concatenate(([res.value], arr))
            c_med = float(np.median(combined))
            exceed_sym = int(np.sum(np.abs(combined - c_med) >= abs(res.value - c_med)))
            res.p_vs_null_sym = exceed_sym / float(n_val + 1)
            res.surrogate_values = null_vals
        return res


def build_29_estimator_agents() -> Dict[str, EstimatorAgent]:
    """Construit les 29 agents canoniques alignés sur les 4 classes T_log."""
    specs: List[Tuple[EstimatorContract, Callable[[SharedSignalContext], float]]] = [
        # --- Classe 1 : Saturation (d < 4, courbes 1D) ---
        (EstimatorContract("Higuchi", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N*kmax)"), _fn_higuchi),
        (EstimatorContract("DFA", TLogClass.C1_SATURATION, True, 40, 1, (0.0, 2.0), "O(N)", "D = 2 - alpha_DFA"), _fn_dfa_dim),
        (EstimatorContract("Katz", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N)", "Boundary-sensitive under circular IAAFT on autocorrelated processes", True, False, True), _fn_katz),
        (EstimatorContract("Petrosian", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N)"), _fn_petrosian),
        (EstimatorContract("Sevcik", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N)"), _fn_sevcik),
        (EstimatorContract("BoxCounting", TLogClass.C1_SATURATION, True, 30, 1, (1.0, 2.0), "O(N)"), _fn_boxcount),
        (EstimatorContract("PermutationEntropy", TLogClass.C1_SATURATION, False, 20, 3, (0.0, 1.0), "O(N)"), _fn_perm_entropy),

        # --- Classe 2 : Criticité (d ~ 4, géométrie locale & transitions) ---
        (EstimatorContract("CorrelationD2", TLogClass.C2_CRITICALITY, True, 50, 5, (0.0, 5.0), "O(M^2)"), _fn_corr_dim_d2),
        (EstimatorContract("GrassbergerProcaccia", TLogClass.C2_CRITICALITY, True, 50, 5, (0.0, 5.0), "O(M^2)"), _fn_grassberger_procaccia),
        (EstimatorContract("InformationD1", TLogClass.C2_CRITICALITY, True, 50, 3, (0.0, 3.0), "O(N)"), _fn_information_d1),
        (EstimatorContract("TwoNN", TLogClass.C2_CRITICALITY, True, 30, 5, (0.0, 5.0), "O(M log M)"), _fn_two_nn),
        (EstimatorContract("Danco", TLogClass.C2_CRITICALITY, True, 30, 5, (0.0, 5.0), "O(M log M)"), _fn_danco),
        (EstimatorContract("VisibilityGraph", TLogClass.C2_CRITICALITY, False, 30, 1, (1.0, 6.0), "O(N^2)"), _fn_visibility_graph),
        (EstimatorContract("FisherDimension", TLogClass.C2_CRITICALITY, False, 20, 1, (1.0, 16.0), "O(N)", "Invariant under exact-amplitude IAAFT", True, True), _fn_fisher_dimension),

        # --- Classe 3 : Divergence (d > 4, haute dimension & complexité combinatoire) ---
        (EstimatorContract("LevinaBickel", TLogClass.C3_DIVERGENCE, True, 40, 8, (0.0, 8.0), "O(M log M)"), _fn_levina_bickel),
        (EstimatorContract("PCA_Participation", TLogClass.C3_DIVERGENCE, True, 30, 8, (1.0, 8.0), "O(M*d^2)"), _fn_pca_participation),
        (EstimatorContract("LocalPCA", TLogClass.C3_DIVERGENCE, True, 40, 8, (1.0, 8.0), "O(M*k*d^2)"), _fn_local_pca),
        (EstimatorContract("GraphCluster", TLogClass.C3_DIVERGENCE, False, 30, 1, (0.0, 1.0), "O(N^2)"), _fn_graph_cluster),
        (EstimatorContract("PersistentHomology", TLogClass.C3_DIVERGENCE, False, 25, 2, (0.0, 6.0), "O(M^2 log M)"), _fn_persistent_homology),
        (EstimatorContract("MFA", TLogClass.C3_DIVERGENCE, False, 40, 1, (0.0, 3.0), "O(N)"), _fn_mfa),
        (EstimatorContract("KolmogorovLZ", TLogClass.C3_DIVERGENCE, False, 20, 1, (0.0, 2.0), "O(N^2)"), _fn_lz_complexity),

        # --- Classe 4 : Null & Dynamique non-dimensionnelle ---
        (EstimatorContract("Hurst", TLogClass.C4_NULL, False, 40, 1, (0.0, 1.0), "O(N)"), _fn_hurst_rs),
        (EstimatorContract("SampleEn", TLogClass.C4_NULL, False, 30, 2, (0.0, 5.0), "O(M^2)"), _fn_sample_entropy),
        (EstimatorContract("SpectralBeta", TLogClass.C4_NULL, False, 20, 1, (-4.0, 4.0), "O(N log N)", "Unreliable under IAAFT (approx spectrum)", False), _fn_spectral_beta),
        (EstimatorContract("LyapunovRosenstein", TLogClass.C4_NULL, False, 40, 3, (-1.0, 2.0), "O(M log M)"), _fn_lyapunov_rosenstein),
        (EstimatorContract("MFDFASpectrum", TLogClass.C4_NULL, False, 40, 1, (0.0, 30.0), "O(N)", "Soft alert bounds; non-truncating"), _fn_mfdfa_spectrum),
        (EstimatorContract("Autocorr1", TLogClass.C4_NULL, False, 15, 1, (-1.0, 1.0), "O(N)"), _fn_autocorr1),
        (EstimatorContract("Skewness", TLogClass.C4_NULL, False, 15, 1, (-10.0, 10.0), "O(N)", "Invariant under exact-amplitude IAAFT", True, True), _fn_skew),
        (EstimatorContract("Kurtosis", TLogClass.C4_NULL, False, 15, 1, (-3.0, 50.0), "O(N)", "Invariant under exact-amplitude IAAFT", True, True), _fn_kurtosis),
    ]
    agents = {contract.name: EstimatorAgent(contract, fn) for contract, fn in specs}
    assert len(agents) == 29
    return agents


# ==============================================================================
# 6. ORCHESTRATEUR & TRIANGULATION HOLOGRAPHIQUE (VOIE 2)
# ==============================================================================


def compute_maxT_global_pvalue(
    results: Dict[str, AgentResult],
    agents: Dict[str, EstimatorAgent],
    n_surrogates_requested: Optional[int] = None,
    n_surrogates_generated: Optional[int] = None,
    alpha: float = 0.03,
    exclude_boundary_sensitive: bool = False,
) -> Dict[str, Any]:
    """
    v8.10.2 : MaxT symétrique avec préservation stricte de l'appariement
    inter-substituts par intersection des indices valides.
    """
    candidates: Dict[str, Dict[int, float]] = {}
    for nm, ag in agents.items():
        if not ag.contract.iaaft_calibratable:
            continue
        if exclude_boundary_sensitive and ag.contract.iaaft_boundary_sensitive:
            continue
        r = results.get(nm)
        if (
            r is None
            or not math.isfinite(r.value)
            or r.surrogate_values is None
            or r.surrogate_valid_indices is None
            or len(r.surrogate_values) < 10
        ):
            continue
        candidates[nm] = dict(zip(r.surrogate_valid_indices, r.surrogate_values))

    if len(candidates) < 2:
        return {
            "status": "unavailable",
            "p_maxT_global": None,
            "p_maxT_by_agent": {},
            "M_observed": None,
            "M_null_95": None,
            "driver_agent": None,
            "agents_tested": len(candidates),
            "n_surrogates_used": 0,
            "alignment_method": "index_intersection_v8.10.6",
        }

    common_indices = sorted(set.intersection(*(set(m.keys()) for m in candidates.values())))
    if len(common_indices) < 10:
        return {
            "status": "insufficient_aligned_surrogates",
            "p_maxT_global": None,
            "p_maxT_by_agent": {},
            "M_observed": None,
            "M_null_95": None,
            "driver_agent": None,
            "agents_tested": len(candidates),
            "n_surrogates_used": len(common_indices),
            "alignment_method": "index_intersection_v8.10.6",
        }

    valid_names = sorted(candidates.keys())
    obs_vec = np.array([float(results[nm].value) for nm in valid_names], dtype=np.float64)
    mat = np.array([[candidates[nm][idx] for nm in valid_names] for idx in common_indices], dtype=np.float64)

    comb = np.vstack([obs_vec[None, :], mat])
    med = np.median(comb, axis=0)
    mad = np.median(np.abs(comb - med), axis=0) * 1.4826
    std_c = np.std(comb, axis=0)
    scale = np.where(mad > 1e-12, mad, np.where(std_c > 1e-12, std_c, 0.0))

    z_comb = np.zeros_like(comb)
    nonzero = scale > 0.0
    z_comb[:, nonzero] = (comb[:, nonzero] - med[nonzero]) / scale[nonzero]

    m_all = np.max(np.abs(z_comb), axis=1)
    m_obs = float(m_all[0])
    m_surr = m_all[1:]
    p_glob = float(np.sum(m_all >= m_obs)) / float(len(m_all))
    abs_obs_z = np.abs(z_comb[0])
    p_by_agent: Dict[str, float] = {
        valid_names[j]: float(np.sum(m_all >= abs_obs_z[j])) / float(len(m_all))
        for j in range(len(valid_names))
    }
    driver_idx = int(np.argmax(abs_obs_z))
    n_common = len(common_indices)
    n_req = int(n_surrogates_requested) if n_surrogates_requested is not None else max(
        (int(r.n_surrogates_requested) for r in results.values()), default=0
    )
    n_gen = int(n_surrogates_generated) if n_surrogates_generated is not None else n_req
    min_b_req = int(math.ceil(1.0 / max(float(alpha), 1e-12) - 1.0))
    retention = float(n_common / max(n_req, 1))
    return {
        "status": "ok",
        "p_maxT_global": p_glob,
        "p_maxT_by_agent": p_by_agent,
        "M_observed": m_obs,
        "M_null_95": float(np.percentile(m_surr, 95)),
        "driver_agent": valid_names[driver_idx],
        "agents_tested": len(valid_names),
        "n_surrogates_used": n_common,
        "n_surrogates_dropped": max(n_req - n_common, 0),
        "alignment_method": "index_intersection_v8.10.6",
        "p_min_effective": 1.0 / (n_common + 1.0),
        "alpha": float(alpha),
        "min_surrogates_required_for_alpha": min_b_req,
        "n_surrogates_requested": n_req,
        "n_surrogates_generated": n_gen,
        "n_surrogates_common": n_common,
        "common_surrogate_indices": common_indices,
        "surrogate_retention_ratio": retention,
        "surrogate_retention_vs_generated": float(n_common / max(n_gen, 1)),
        "maxT_inference_status": "ok" if n_common >= min_b_req else f"underpowered_for_alpha_{alpha}",
        "retention_warning": "intersection retention < 0.80" if retention < 0.80 else None,
        "agents_excluded_non_calibratable": [nm for nm, ag in agents.items() if not ag.contract.iaaft_calibratable],
        "agents_iaaft_invariant_marginal": [nm for nm, ag in agents.items() if ag.contract.iaaft_invariant_marginal],
        "agents_iaaft_boundary_sensitive": [nm for nm, ag in agents.items() if ag.contract.iaaft_boundary_sensitive],
        "exclude_boundary_sensitive": bool(exclude_boundary_sensitive),
        "agents_excluded_insufficient": [nm for nm in agents if nm not in candidates],
    }


def _rk4_rossler(n: int, dt: float = 0.05, warmup: int = 1000, seed: int = 42) -> np.ndarray:
    """4th-order Runge-Kutta integration for Rossler attractor (avoids Euler geometric distortion)."""
    rg = np.random.default_rng(seed)
    state = np.array([0.1 + rg.normal(0.0, 0.02), 0.1, 0.1], dtype=np.float64)

    def _f(s: np.ndarray) -> np.ndarray:
        x, y, z = s
        return np.array([-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)], dtype=np.float64)

    for _ in range(warmup):
        k1 = _f(state)
        k2 = _f(state + 0.5 * dt * k1)
        k3 = _f(state + 0.5 * dt * k2)
        k4 = _f(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k1 = _f(state)
        k2 = _f(state + 0.5 * dt * k1)
        k3 = _f(state + 0.5 * dt * k2)
        k4 = _f(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[i] = state[0]
    return (out - np.mean(out)) / max(float(np.std(out)), 1e-9)


def audit_iaaft_spectral_leakage(
    n: int = 300,
    n_surrogates: int = 99,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Measure relative L2 FFT amplitude error (eps_FFT) introduced by IAAFT rank-matching
    on RK4 Rossler@15dB and AR(2)@warm300, and correlate eps_FFT with agent values across surrogates.
    """
    from scipy.stats import spearmanr
    orch = MultiAgentOrchestrator(max_workers=1)
    rg = np.random.default_rng(seed)

    ross = _rk4_rossler(n=n, seed=seed) + rg.normal(0.0, 10.0 ** (-15.0 / 20.0), n)
    tot_ar = n + 300
    ar2 = np.zeros(tot_ar)
    for i in range(2, tot_ar):
        ar2[i] = 1.2 * ar2[i - 1] - 0.5 * ar2[i - 2] + rg.normal(0.0, 0.3)
    ar2 = ar2[300:]

    watch_agents = ("PCA_Participation", "Higuchi", "Katz", "LevinaBickel", "SampleEn", "PermutationEntropy", "SpectralBeta")
    out: Dict[str, Any] = {}
    for label, sig in (("rossler_rk4_15db", ross), ("ar2_warm300", ar2)):
        ctx = SharedSignalContext(sig)
        amp_orig = np.abs(np.fft.rfft(ctx.raw))
        norm_orig = max(float(np.linalg.norm(amp_orig)), 1e-12)
        rng_s = np.random.default_rng(seed + 101)
        surrs = [generate_surrogate(ctx.raw, mode="iaaft", rng=rng_s) for _ in range(n_surrogates)]
        s_ctxs = [SharedSignalContext(s) for s in surrs]
        eps_fft = [float(np.linalg.norm(amp_orig - np.abs(np.fft.rfft(sc.raw))) / norm_orig) for sc in s_ctxs]

        agent_corrs: Dict[str, Dict[str, Any]] = {}
        for an in watch_agents:
            ag = orch.agents[an]
            obs_r = ag.audit_against_null(ctx, s_ctxs)
            vals = obs_r.surrogate_values or []
            if len(vals) == len(eps_fft) and len(vals) >= 10 and float(np.std(vals)) > 1e-12:
                rho, p_sp = spearmanr(eps_fft, vals)
                agent_corrs[an] = {
                    "p_vs_null": obs_r.p_vs_null,
                    "spearman_rho_eps_fft": float(rho) if math.isfinite(rho) else 0.0,
                    "spearman_p": float(p_sp) if math.isfinite(p_sp) else 1.0,
                }
            else:
                agent_corrs[an] = {"p_vs_null": obs_r.p_vs_null, "spearman_rho_eps_fft": 0.0, "spearman_p": 1.0}
        out[label] = {
            "mean_eps_fft": float(np.mean(eps_fft)),
            "max_eps_fft": float(np.max(eps_fft)),
            "agents": agent_corrs,
        }
    return out


class MultiAgentOrchestrator:
    """
    Exécute les 29 agents sur un contexte partagé et construit le vecteur
    holographique Voie 2 [d_sat, d_crit, d_div, d_null] sans moyennage inter-classes.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self.agents = build_29_estimator_agents()
        self.max_workers = max_workers

    def analyze(
        self,
        series: Sequence[float],
        n_surrogates: int = 0,
        surrogate_mode: str = "iaaft",
        seed: int = 42,
        parallel: bool = False,
        tau_strategy: str = "fixed",
        tau: Optional[int] = None,
        alpha: float = 0.03,
    ) -> HolographicVector:
        arr_raw = np.asarray(series, dtype=np.float64).ravel()
        arr_fin = arr_raw[np.isfinite(arr_raw)]
        if tau is not None:
            tau_eff = max(1, int(tau))
        elif tau_strategy == "acf":
            tau_eff = _acf_tau(arr_fin)
        elif tau_strategy == "ami":
            tau_eff = _ami_tau(arr_fin)
        else:
            tau_eff = 1
        ctx = SharedSignalContext(arr_fin, default_tau=tau_eff)
        surr_ctxs: List[SharedSignalContext] = []
        if n_surrogates > 0 and ctx.n >= 20:
            rng = np.random.default_rng(seed)
            surr_ctxs = [
                SharedSignalContext(generate_surrogate(ctx.raw, mode=surrogate_mode, rng=rng), default_tau=tau_eff)
                for _ in range(n_surrogates)
            ]

        def _exec(agent: EstimatorAgent) -> AgentResult:
            if surr_ctxs:
                return agent.audit_against_null(ctx, surr_ctxs)
            return agent.run(ctx)

        if parallel and self.max_workers > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                res_list = list(pool.map(_exec, self.agents.values()))
        else:
            res_list = [_exec(ag) for ag in self.agents.values()]

        results = {r.name: r for r in res_list}

        def _class_median(cls: TLogClass, dim_only: bool = True) -> float:
            vals = [
                r.value for r in res_list
                if r.tlog_class == cls and r.status in ("ok", "out_of_expected_range") and (not dim_only or r.is_dimension)
            ]
            return float(np.median(vals)) if vals else float("nan")

        d_sat = _class_median(TLogClass.C1_SATURATION, dim_only=True)
        d_crit = _class_median(TLogClass.C2_CRITICALITY, dim_only=True)
        d_div = _class_median(TLogClass.C3_DIVERGENCE, dim_only=True)
        c4_vals = [abs(r.value) for r in res_list if r.tlog_class == TLogClass.C4_NULL and r.status in ("ok", "out_of_expected_range")]
        d_null_score = float(np.median(c4_vals)) if c4_vals else float("nan")

        log_n = math.log(max(ctx.n, 2))
        tlog_sat = (d_sat - 4.0) * log_n if math.isfinite(d_sat) else float("nan")
        tlog_crit = (d_crit - 4.0) * log_n if math.isfinite(d_crit) else float("nan")
        tlog_div = (d_div - 4.0) * log_n if math.isfinite(d_div) else float("nan")

        tension_gap = (d_div - d_sat) if (math.isfinite(d_div) and math.isfinite(d_sat)) else float("nan")

        # v8.9.5: NONLINEAR_STRUCTURE uses PermutationEntropy empirical IAAFT p-value only (Levina kept secondary)
        p_perm_en = results["PermutationEntropy"].p_vs_null if "PermutationEntropy" in results else None
        has_nl = (p_perm_en is not None and p_perm_en <= 0.03)

        # Calibrated surrogate check for DIVERGENT / TENSION_SPLIT when surrogates are available
        surr_div_p = results["LevinaBickel"].p_vs_null if "LevinaBickel" in results else None
        perm_valid_n = results["PermutationEntropy"].n_surrogates_valid if "PermutationEntropy" in results else 0
        lev_valid_n = results["LevinaBickel"].n_surrogates_valid if "LevinaBickel" in results else 0
        if surr_ctxs and ((len(surr_ctxs) + 1) * 0.03 < 1.0):
            sig = "UNDERPOWERED_SURROGATES"
        elif surr_ctxs and ((perm_valid_n + 1) * 0.03 < 1.0):
            sig = "INSUFFICIENT_VALID_SURROGATES"
        elif has_nl:
            sig = "NONLINEAR_STRUCTURE"
        elif surr_ctxs:
            if (lev_valid_n + 1) * 0.03 < 1.0:
                sig = "INSUFFICIENT_VALID_SURROGATES"
            elif surr_div_p is not None and surr_div_p <= 0.03:
                sig = "DIM_ANOMALY_VS_SURROGATE"
            else:
                sig = "LINEAR_OR_STOCHASTIC_NULL"
        else:
            # Descriptive heuristic thresholds when n_surrogates == 0 (exploratory only)
            if math.isfinite(tension_gap) and tension_gap > 2.5:
                sig = "TENSION_SPLIT"
            elif math.isfinite(d_div) and d_div > 4.2:
                sig = "DIVERGENT"
            else:
                sig = "SATURATED"

        maxt_info = compute_maxT_global_pvalue(results, self.agents, n_surrogates_requested=len(surr_ctxs), n_surrogates_generated=len(surr_ctxs), alpha=0.03) if surr_ctxs else {}
        return HolographicVector(
            n_points=ctx.n,
            d_sat=d_sat,
            d_crit=d_crit,
            d_div=d_div,
            d_null_score=d_null_score,
            tension_gap=tension_gap,
            tlog_sat=tlog_sat,
            tlog_crit=tlog_crit,
            tlog_div=tlog_div,
            regime_signature=sig,
            tau_used=tau_eff,
            tau_strategy=tau_strategy,
            p_maxT_global=maxt_info.get("p_maxT_global"),
            p_maxT_by_agent=maxt_info.get("p_maxT_by_agent"),
            M_maxT_obs=maxt_info.get("M_observed"),
            M_maxT_null95=maxt_info.get("M_null_95"),
            maxT_driver_agent=maxt_info.get("driver_agent"),
            n_input=ctx.n_input,
            n_dropped_nonfinite=ctx.n_dropped_nonfinite,
            nan_policy=ctx.nan_policy,
            results=results,
        )




def batch_evaluate_windows(
    windows: Sequence[Sequence[float]],
    max_workers: int = 4,
    n_surrogates: int = 0,
    surrogate_mode: str = "iaaft",
) -> List[HolographicVector]:
    """Evaluate multiple windows concurrently with SharedSignalContext per window."""
    orch = MultiAgentOrchestrator(max_workers=1)
    if max_workers > 1 and len(windows) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(
                lambda w: orch.analyze(w, n_surrogates=n_surrogates, surrogate_mode=surrogate_mode, parallel=False),
                windows,
            ))
    return [orch.analyze(w, n_surrogates=n_surrogates, surrogate_mode=surrogate_mode, parallel=False) for w in windows]



# ==============================================================================
# MODULE 15 (v8.9.2): COLUMN ROLE ADVISOR, MULTI-VIEW GUIDANCE & MULTI-TARGET SCAN
# ==============================================================================

def recommend_column_roles(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit all numeric columns to guide control / target / flux selection without collapsing signals."""
    orch = MultiAgentOrchestrator(max_workers=2)
    rows: List[Dict[str, Any]] = []
    for col in df.columns:
        s_num = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        fin = s_num[np.isfinite(s_num)]
        n_fin = int(len(fin))
        if n_fin < 20 or float(np.std(fin)) <= 1e-12:
            rows.append({
                "column": str(col),
                "n_finite": n_fin,
                "std": float(np.std(fin)) if n_fin else 0.0,
                "is_monotone": False,
                "dt_cv": float("nan"),
                "autocorr1": float("nan"),
                "d_sat": float("nan"),
                "d_crit": float("nan"),
                "d_div": float("nan"),
                "tension_gap": float("nan"),
                "regime_signature": "DEGENERATE",
                "suggested_role": "exclude",
                "reason": "insufficient finite values or near-zero variance",
            })
            continue

        diffs = np.diff(fin)
        is_mono = bool(np.all(diffs >= 0.0) and np.any(diffs > 0.0))
        pos_diffs = diffs[diffs > 0.0]
        dt_cv = float(np.std(pos_diffs) / np.mean(pos_diffs)) if (is_mono and len(pos_diffs) >= 2 and np.mean(pos_diffs) > 0.0) else float("nan")

        if is_mono:
            rows.append({
                "column": str(col),
                "n_finite": n_fin,
                "std": float(np.std(fin)),
                "is_monotone": True,
                "dt_cv": dt_cv,
                "autocorr1": 1.0,
                "d_sat": 1.0,
                "d_crit": 1.0,
                "d_div": 1.0,
                "tension_gap": 0.0,
                "regime_signature": "MONOTONE_AXIS",
                "suggested_role": "control_candidate",
                "reason": f"monotone increasing axis (dt_cv={dt_cv:.3f})" if math.isfinite(dt_cv) else "monotone increasing axis",
            })
            continue

        hv = orch.analyze(fin, n_surrogates=0)
        ac1 = hv.results["Autocorr1"].value if "Autocorr1" in hv.results else float("nan")
        gap = hv.tension_gap
        if math.isfinite(gap) and gap > 2.5:
            role = "flux_geometric"
            reason = f"high tension_gap={gap:.2f} (stochastic/multi-scale; best as volatility or vo2_tension_shift flux)"
        elif math.isfinite(hv.d_crit) and abs(hv.d_crit - 4.0) <= 0.6:
            role = "target_or_flux_critical"
            reason = f"critical geometry d_crit={hv.d_crit:.2f}; test with --mode full IAAFT"
        else:
            role = "target_structural"
            reason = f"low/moderate dimension tension (d_sat={hv.d_sat:.2f}, d_div={hv.d_div:.2f}); strong candidate for level/slope target"

        rows.append({
            "column": str(col),
            "n_finite": n_fin,
            "std": float(np.std(fin)),
            "is_monotone": False,
            "dt_cv": float("nan"),
            "autocorr1": float(ac1),
            "d_sat": hv.d_sat,
            "d_crit": hv.d_crit,
            "d_div": hv.d_div,
            "tension_gap": gap,
            "regime_signature": hv.regime_signature,
            "suggested_role": role,
            "reason": reason,
        })

    controls = [r["column"] for r in rows if r["suggested_role"] == "control_candidate"]
    targets = [r["column"] for r in rows if r["suggested_role"] in ("target_structural", "target_or_flux_critical")]
    fluxes = [r["column"] for r in rows if r["suggested_role"] in ("flux_geometric", "target_or_flux_critical", "target_structural")]
    return {
        "recommended_control": controls[0] if controls else None,
        "control_candidates": controls,
        "recommended_targets": targets,
        "recommended_fluxes": fluxes,
        "columns": rows,
    }


def build_user_guidance(
    ds: UniversalDataset,
    best: Dict[str, Any],
    grade: Dict[str, Any],
    falsif: Dict[str, Any],
    wf: Dict[str, Any],
    holographic_vo2: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate multi-view user guidance explaining Grade, Sat/Crit/Div geometry, and per-flux behavior."""
    g_letter = str(grade.get("grade", "D"))
    det = str(best.get("detector", "none"))
    p_adj = best.get("p_channel_adjusted", best.get("p_scan_null"))

    # 1. Why this grade?
    blockers: List[str] = []
    checks = falsif.get("checks", {}) if isinstance(falsif, dict) else {}
    for chk_name, chk_val in checks.items():
        if isinstance(chk_val, dict) and chk_val.get("passed") is False:
            blockers.append(chk_name)
    wf_pers = wf.get("persistence") if isinstance(wf, dict) else None
    if isinstance(wf_pers, (int, float)) and math.isfinite(float(wf_pers)) and float(wf_pers) < 0.7:
        blockers.append(f"walk_forward_persistence={float(wf_pers):.2f}")

    if g_letter in ("A", "B"):
        grade_expl = f"Grade {g_letter}: {det} confirmed (p_adj={_fmt_num(p_adj, 4)}) and survived falsification checks."
    elif g_letter == "C":
        blk = ", ".join(blockers) if blockers else "moderate effect or borderline persistence"
        grade_expl = f"Grade C: {det} found a candidate break, but robustness was capped by: {blk}."
    else:
        blk = ", ".join(blockers) if blockers else "no significant break above null/surrogates"
        grade_expl = f"Grade D: no reliable break confirmed ({blk}). Treat segment as stationary/noisy or inspect geometric fluxes."

    # 2. Sat / Crit / Div interpretation
    full_vo2 = holographic_vo2.get("full", {}) if isinstance(holographic_vo2, dict) else {}
    sig = str(full_vo2.get("regime_signature", "UNKNOWN"))
    gap = full_vo2.get("tension_gap", float("nan"))
    if sig == "SATURATED":
        geom_expl = (
            f"SATURATED (gap={_fmt_num(gap, 2)}): C1 and C3 agree at low dimension. "
            "Classical mean/slope detectors (level_shift, slope_break) are well-suited."
        )
    elif sig == "NONLINEAR_STRUCTURE":
        geom_expl = (
            "NONLINEAR_STRUCTURE (PermutationEntropy IAAFT p <= 0.03): structure beyond linear autocorrelation "
            "(covers deterministic chaos and nonlinear volatility clustering; note: power drops below ~8 dB SNR)."
        )
    elif sig == "UNDERPOWERED_SURROGATES":
        geom_expl = (
            "UNDERPOWERED_SURROGATES: fewer than 33 surrogates provided; p <= 0.03 is mathematically unattainable "
            "(increase n_surrogates >= 99)."
        )
    elif sig in ("DIM_ANOMALY_VS_SURROGATE", "LINEAR_OR_STOCHASTIC_NULL"):
        geom_expl = (
            f"{sig}: surrogate-calibrated geometric classification (no fixed 2.5/4.2 threshold; "
            "tlog_* values remain descriptive heuristics)."
        )
    elif sig in ("TENSION_SPLIT", "DIVERGENT"):
        geom_expl = (
            f"{sig} (gap={_fmt_num(gap, 2)}): strong scale divergence (d_div >> d_sat). "
            "Simple mean shifts can mislead; prioritize volatility_shift or vo2_tension_shift."
        )
    else:
        geom_expl = "Geometric signature unavailable."

    # 3. Per-flux individual profiles (without collapsing fluxes together)
    orch = MultiAgentOrchestrator(max_workers=1)
    split_idx = best.get("idx")
    flux_profiles: List[Dict[str, Any]] = []
    for fname in ds.flux_names:
        arr = np.asarray(ds.fluxes[fname], dtype=float)
        hv = orch.analyze(arr, n_surrogates=0)
        d_at_t0 = float("nan")
        if isinstance(split_idx, (int, np.integer)) and 5 <= int(split_idx) <= len(arr) - 5:
            si = int(split_idx)
            d_at_t0 = float(cohen_d(arr[:si], arr[si:]))
        flux_role = "signal_carrier" if (math.isfinite(d_at_t0) and abs(d_at_t0) >= 0.8) else (
            "geometric_volatility_flux" if (math.isfinite(hv.tension_gap) and hv.tension_gap > 2.5) else "background_or_weak"
        )
        flux_profiles.append({
            "flux": fname,
            "is_target": bool(fname == ds.target_name),
            "cohen_d_at_T0": d_at_t0,
            "d_sat": hv.d_sat,
            "d_crit": hv.d_crit,
            "d_div": hv.d_div,
            "tension_gap": hv.tension_gap,
            "regime_signature": hv.regime_signature,
            "flux_role": flux_role,
        })

    return {
        "grade_explanation": grade_expl,
        "geometry_explanation": geom_expl,
        "blockers": blockers,
        "axis_guidance": (
            f"Control '{ds.control_name}' is {ds.metadata.get('axis_regularity', 'unknown')} "
            f"(dt_cv={_fmt_num(ds.metadata.get('dt_cv'), 3)})."
        ),
        "flux_profiles": flux_profiles,
    }


def _fmt_num(v: Any, dec: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{dec}f}"
    return "N/A"


def scan_all_targets(
    df: pd.DataFrame,
    control: Optional[str] = None,
    mode: str = "fast",
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate every eligible column as target without collapsing to a single winner."""
    roles = recommend_column_roles(df)
    ctrl_col = control or roles.get("recommended_control")
    candidates = [
        r for r in roles["columns"]
        if r["column"] != ctrl_col and r["suggested_role"] != "exclude"
    ]
    cfg = UniversalConfig(mode=mode, seed=seed, verbose=False)
    summary_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ulog_multi_tgt_") as td:
        for r in candidates:
            tgt = r["column"]
            flux_cols = [c["column"] for c in candidates if c["column"] != tgt]
            res = analyze(
                df,
                control=ctrl_col,
                target=tgt,
                fluxes=flux_cols if flux_cols else None,
                config=cfg,
                output_dir=str(Path(td) / tgt),
            )
            sc = res.get("scan", {})
            vo2 = res.get("holographic_vo2", {}).get("full", {})
            summary_rows.append({
                "target": tgt,
                "control": res["universal_contract"]["control"],
                "grade": res["grade"]["grade"],
                "detector": sc.get("detector"),
                "T0": sc.get("control_value"),
                "cohen_d": sc.get("cohen_d"),
                "p_adj": sc.get("p_channel_adjusted"),
                "d_sat": vo2.get("d_sat"),
                "d_crit": vo2.get("d_crit"),
                "d_div": vo2.get("d_div"),
                "tension_gap": vo2.get("tension_gap"),
                "regime_signature": vo2.get("regime_signature"),
                "suggested_role": r["suggested_role"],
            })
    return {
        "control_used": ctrl_col,
        "column_roles": roles,
        "targets_evaluated": summary_rows,
    }



# ==============================================================================
# MODULE 16 (v8.9.4): HARDENED ABLATION BENCHMARK (20 SEEDS, 99 IAAFT SURROGATES)
# ==============================================================================

def _roc_auc_binary(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact Mann-Whitney ROC-AUC for binary labels {0, 1}."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if math.isfinite(float(s))]
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    auc = wins / (len(pos) * len(neg))
    return float(max(auc, 1.0 - auc))


def _generate_benchmark_systems(n: int, seed: int) -> Dict[str, Tuple[np.ndarray, str]]:
    """Generate hard deterministic (0) vs stochastic (1) systems, including noisy chaos and AR(1) phi=0.97."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0 * np.pi, n)
    out: Dict[str, Tuple[np.ndarray, str]] = {}

    # --- Deterministic (0), including noisy regimes ---
    out["sine"] = (np.sin(t), "det")

    xs = np.zeros(n, dtype=float)
    x, y, z = 1.0 + rng.normal(0, 0.05), 1.0, 1.0
    for i in range(n):
        dx = 10.0 * (y - x)
        dy = x * (28.0 - z) - y
        dz = x * y - (8.0 / 3.0) * z
        x += dx * 0.02; y += dy * 0.02; z += dz * 0.02
        xs[i] = x
    xs_std = (xs - np.mean(xs)) / max(float(np.std(xs)), 1e-9)
    out["lorenz63"] = (xs_std, "det")
    out["lorenz_noisy_snr8db"] = (xs_std + rng.normal(0.0, 0.40, n), "det")

    lx = np.zeros(n, dtype=float)
    xl = 0.37 + rng.uniform(-0.05, 0.05)
    for i in range(n):
        xl = 3.99 * xl * (1.0 - xl)
        lx[i] = xl
    lx_std = (lx - np.mean(lx)) / max(float(np.std(lx)), 1e-9)
    out["logistic_chaos"] = (lx_std, "det")
    out["logistic_noisy"] = (lx_std + rng.normal(0.0, 0.45, n), "det")

    # --- Stochastic (1), including near-unit-root AR(1) ---
    out["white_noise"] = (rng.normal(0.0, 1.0, n), "stoch")

    ar85 = np.zeros(n, dtype=float)
    for i in range(1, n):
        ar85[i] = 0.85 * ar85[i - 1] + rng.normal(0.0, 0.4)
    out["ar1_085"] = (ar85, "stoch")

    ar97 = np.zeros(n, dtype=float)
    for i in range(1, n):
        ar97[i] = 0.97 * ar97[i - 1] + rng.normal(0.0, 0.25)
    out["ar1_097"] = (ar97, "stoch")

    garch = np.zeros(n, dtype=float)
    sig2 = 1.0
    for i in range(n):
        sig2 = 0.10 + 0.12 * (garch[i - 1] ** 2 if i > 0 else 0.5) + 0.80 * sig2
        garch[i] = math.sqrt(sig2) * rng.normal()
    out["garch11"] = (garch, "stoch")

    out["random_walk"] = (np.cumsum(rng.normal(0.0, 1.0, n)), "stoch")
    return out


def run_ablation_benchmark(
    seed: int = 42,
    n_trials: int = 20,
    sizes: Sequence[int] = (200, 500),
    iaaft_trials: int = 50,
    n_surrogates: int = 99,
) -> Dict[str, Any]:
    """
    Hardened benchmark:
    - 20 seeds on hard noisy-chaos vs near-unit-root stochastic systems
    - 99 IAAFT surrogates over multiple seeds to measure true TPR & FPR of NONLINEAR_STRUCTURE (p <= 0.03)
    """
    orch = MultiAgentOrchestrator(max_workers=2)
    by_size: Dict[int, Dict[str, Any]] = {}

    for n in sizes:
        records: List[Dict[str, Any]] = []
        for tr in range(n_trials):
            sys_map = _generate_benchmark_systems(int(n), seed=seed + tr * 131 + int(n))
            for sname, (arr, grp) in sys_map.items():
                hv = orch.analyze(arr, n_surrogates=0)
                records.append({
                    "system": sname,
                    "group": grp,
                    "PermEn": hv.results["PermutationEntropy"].value,
                    "Hurst": hv.results["Hurst"].value,
                    "d_sat": hv.d_sat,
                    "d_crit": hv.d_crit,
                    "d_div": hv.d_div,
                    "tension_gap": hv.tension_gap,
                })

        y_bin = [1 if r["group"] == "stoch" else 0 for r in records]
        aucs = {
            feat: _roc_auc_binary([r[feat] for r in records], y_bin)
            for feat in ("PermEn", "Hurst", "d_sat", "d_crit", "d_div", "tension_gap")
        }

        d0_grid = (2.0, 2.5, 3.0, 4.0, 5.0)
        d0_acc: Dict[float, float] = {}
        for d0 in d0_grid:
            preds = [1 if (math.isfinite(r["d_div"]) and r["d_div"] > d0) else 0 for r in records]
            d0_acc[d0] = float(np.mean([p == y for p, y in zip(preds, y_bin)]))

        by_size[int(n)] = {
            "aucs_det_vs_stoch": aucs,
            "d0_accuracy_det_vs_stoch": d0_acc,
        }

    # Empirical IAAFT rate audit (n=300, n_surrogates=99, p <= 0.03 over 50 seeds; GARCH separated as stoch_nonlinear)
    iaaft_rates: Dict[str, Dict[str, Any]] = {}
    target_systems = [
        ("lorenz63", "det_nonlinear"),
        ("lorenz_noisy_snr8db", "det_noisy_8db"),
        ("logistic_chaos", "det_nonlinear"),
        ("ar1_085", "stoch_linear"),
        ("ar1_097", "stoch_linear"),
        ("garch11", "stoch_nonlinear"),
    ]
    ag_perm = orch.agents["PermutationEntropy"]
    ag_lev = orch.agents["LevinaBickel"]
    for sname, scat in target_systems:
        nl_hits = 0
        perm_hits = 0
        lev_hits = 0
        for tr in range(iaaft_trials):
            arr, _ = _generate_benchmark_systems(300, seed=seed + 5000 + tr * 37)[sname]
            ctx = SharedSignalContext(arr)
            rng_s = np.random.default_rng(seed + tr)
            s_ctxs = [SharedSignalContext(generate_surrogate(ctx.raw, mode="iaaft", rng=rng_s)) for _ in range(n_surrogates)]
            r_perm = ag_perm.audit_against_null(ctx, s_ctxs)
            r_lev = ag_lev.audit_against_null(ctx, s_ctxs)
            p_p = r_perm.p_vs_null if r_perm.p_vs_null is not None else 1.0
            p_l = r_lev.p_vs_null if r_lev.p_vs_null is not None else 1.0
            if p_p <= 0.03:
                nl_hits += 1
                perm_hits += 1
            if p_l <= 0.03:
                lev_hits += 1
        iaaft_rates[sname] = {
            "category": scat,
            "nonlinear_rate": nl_hits / max(iaaft_trials, 1),
            "perm_p03_rate": perm_hits / max(iaaft_trials, 1),
            "levina_p03_rate": lev_hits / max(iaaft_trials, 1),
        }

    # Paired SNR power sweep on identical Lorenz 63 realizations (tau=1 vs tau=acf vs tau=ami) + McNemar
    snr_sweep: Dict[str, Dict[int, float]] = {m: {} for m in ("tau=1", "tau=acf", "tau=ami")}
    mcnemar_10db: Dict[str, Tuple[int, int]] = {"acf_vs_1": (0, 0), "ami_vs_1": (0, 0)}  # (b01, b10)
    snr_trials = iaaft_trials
    n_snr = 500
    for snr_db in (30, 20, 15, 10, 8, 5, 3):
        hits = {"tau=1": 0, "tau=acf": 0, "tau=ami": 0}
        b_acf_01 = b_acf_10 = b_ami_01 = b_ami_10 = 0
        sigma_noise = 10.0 ** (-snr_db / 20.0)
        for tr in range(snr_trials):
            arr_l = _generate_benchmark_systems(n_snr, seed=seed + 7000 + tr * 41)["lorenz63"][0]
            rng_n = np.random.default_rng(seed + 8000 + tr * 17 + snr_db)
            arr_noisy = arr_l + rng_n.normal(0.0, sigma_noise, n_snr)
            ctx_s = SharedSignalContext(arr_noisy)
            rng_s = np.random.default_rng(seed + tr)
            surr_ctxs_s = [SharedSignalContext(generate_surrogate(ctx_s.raw, mode="iaaft", rng=rng_s)) for _ in range(n_surrogates)]
            taus = {"tau=1": 1, "tau=acf": _acf_tau(arr_noisy), "tau=ami": _ami_tau(arr_noisy)}
            dec: Dict[str, bool] = {}
            for m_key, t_val in taus.items():
                obs_pe = _fn_perm_entropy(ctx_s, order=3, tau=t_val)
                arr_pe = np.asarray([_fn_perm_entropy(sc, order=3, tau=t_val) for sc in surr_ctxs_s], dtype=float)
                mu_pe = float(np.mean(arr_pe))
                exceed = int(np.sum(np.abs(arr_pe - mu_pe) >= abs(obs_pe - mu_pe)))
                p_pe = (exceed + 1.0) / (len(arr_pe) + 1.0)
                ok_hit = p_pe <= 0.03
                dec[m_key] = ok_hit
                if ok_hit:
                    hits[m_key] += 1
            if snr_db == 10:
                if (not dec["tau=1"]) and dec["tau=acf"]:
                    b_acf_01 += 1
                elif dec["tau=1"] and (not dec["tau=acf"]):
                    b_acf_10 += 1
                if (not dec["tau=1"]) and dec["tau=ami"]:
                    b_ami_01 += 1
                elif dec["tau=1"] and (not dec["tau=ami"]):
                    b_ami_10 += 1
        for m_key in snr_sweep:
            snr_sweep[m_key][snr_db] = hits[m_key] / max(snr_trials, 1)
        if snr_db == 10:
            mcnemar_10db["acf_vs_1"] = (b_acf_01, b_acf_10)
            mcnemar_10db["ami_vs_1"] = (b_ami_01, b_ami_10)

    # Non-stationary false-rejection audit under IAAFT (step jump & linear ramp + white noise)
    nonstat_trials = min(20, max(iaaft_trials, 1))
    nonstat_audit: Dict[str, float] = {}
    for ns_name in ("step_jump_wn", "linear_trend_wn"):
        hits_ns = 0
        for tr in range(nonstat_trials):
            rng_ns = np.random.default_rng(seed + 9000 + tr * 29)
            if ns_name == "step_jump_wn":
                arr_ns = np.where(np.arange(300) < 150, 0.0, 3.0) + rng_ns.normal(0.0, 0.5, 300)
            else:
                arr_ns = np.linspace(0.0, 5.0, 300) + rng_ns.normal(0.0, 0.5, 300)
            ctx_ns = SharedSignalContext(arr_ns)
            rng_s = np.random.default_rng(seed + tr)
            s_ctxs = [SharedSignalContext(generate_surrogate(ctx_ns.raw, mode="iaaft", rng=rng_s)) for _ in range(n_surrogates)]
            r_p = ag_perm.audit_against_null(ctx_ns, s_ctxs)
            if (r_p.p_vs_null if r_p.p_vs_null is not None else 1.0) <= 0.03:
                hits_ns += 1
        nonstat_audit[ns_name] = hits_ns / max(nonstat_trials, 1)

    # Extended FPR & Power matrix across tau=1, tau=acf, tau=ami (cond), tau=ami_sym (recomputed per surrogate)
    def _gen_ext(name: str, n_e: int, s_e: int) -> np.ndarray:
        rg = np.random.default_rng(s_e)
        if name == "white_noise":
            return rg.normal(0.0, 1.0, n_e)
        if name == "pink_1f":
            fr = np.fft.rfftfreq(n_e, d=1.0); fr[0] = 1.0
            am = 1.0 / np.sqrt(fr); am[0] = 0.0
            return np.fft.irfft(am * np.exp(1j * rg.uniform(0, 2 * np.pi, len(fr))), n=n_e)
        if name == "ar1_085":
            a = np.zeros(n_e)
            for i in range(1, n_e):
                a[i] = 0.85 * a[i - 1] + rg.normal(0.0, 0.4)
            return a
        if name == "ar1_097":
            a = np.zeros(n_e)
            for i in range(1, n_e):
                a[i] = 0.97 * a[i - 1] + rg.normal(0.0, 0.25)
            return a
        if name == "ar2_osc":
            a = np.zeros(n_e)
            for i in range(2, n_e):
                a[i] = 1.2 * a[i - 1] - 0.5 * a[i - 2] + rg.normal(0.0, 0.3)
            return a
        if name == "rossler":
            xr, yr, zr = 0.1 + rg.normal(0, 0.02), 0.1, 0.1
            out = np.zeros(n_e)
            for i in range(n_e):
                dx = -yr - zr
                dy = xr + 0.2 * yr
                dz = 0.2 + zr * (xr - 5.7)
                xr += dx * 0.05; yr += dy * 0.05; zr += dz * 0.05
                out[i] = xr
            return out
        if name == "henon":
            xh, yh = 0.1 + rg.normal(0, 0.01), 0.1
            out = np.zeros(n_e)
            for i in range(n_e):
                xn = 1.0 - 1.4 * xh * xh + yh
                yh = 0.3 * xh
                xh = xn
                out[i] = xh
            return out
        return _generate_benchmark_systems(n_e, s_e)["lorenz63"][0]

    tau_fpr_power: Dict[str, Dict[str, float]] = {}
    ext_systems = ("white_noise", "pink_1f", "ar1_085", "ar1_097", "ar2_osc", "lorenz63", "rossler", "henon")
    ext_trials = iaaft_trials
    for sname in ext_systems:
        cnt = {"tau=1": 0, "tau=acf": 0, "tau=ami": 0, "tau=ami_sym": 0}
        for tr in range(ext_trials):
            arr = _gen_ext(sname, 400, seed + 12000 + tr * 53)
            ctx_e = SharedSignalContext(arr)
            rng_s = np.random.default_rng(seed + tr)
            surr_arrs = [generate_surrogate(ctx_e.raw, mode="iaaft", rng=rng_s) for _ in range(n_surrogates)]
            surr_ctxs_e = [SharedSignalContext(sa) for sa in surr_arrs]
            t_acf = _acf_tau(arr)
            t_ami = _ami_tau(arr)
            for m_k, t_o in (("tau=1", 1), ("tau=acf", t_acf), ("tau=ami", t_ami)):
                obs_pe = _fn_perm_entropy(ctx_e, order=3, tau=t_o)
                arr_pe = np.asarray([_fn_perm_entropy(sc, order=3, tau=t_o) for sc in surr_ctxs_e], dtype=float)
                mu_pe = float(np.mean(arr_pe))
                exc = int(np.sum(np.abs(arr_pe - mu_pe) >= abs(obs_pe - mu_pe)))
                if (exc + 1.0) / (len(arr_pe) + 1.0) <= 0.03:
                    cnt[m_k] += 1
            # Symmetric AMI protocol: recompute _ami_tau on each surrogate individually
            obs_ami_s = _fn_perm_entropy(ctx_e, order=3, tau=t_ami)
            arr_ami_s = np.asarray([_fn_perm_entropy(sc, order=3, tau=_ami_tau(sc.raw)) for sc in surr_ctxs_e], dtype=float)
            mu_as = float(np.mean(arr_ami_s))
            exc_as = int(np.sum(np.abs(arr_ami_s - mu_as) >= abs(obs_ami_s - mu_as)))
            if (exc_as + 1.0) / (len(arr_ami_s) + 1.0) <= 0.03:
                cnt["tau=ami_sym"] += 1
        tau_fpr_power[sname] = {k: v / max(ext_trials, 1) for k, v in cnt.items()}

    return {
        "seed": seed,
        "n_trials": n_trials,
        "iaaft_trials": iaaft_trials,
        "n_surrogates": n_surrogates,
        "by_size": by_size,
        "iaaft_nonlinearity_audit": iaaft_rates,
        "snr_sweep": snr_sweep,
        "mcnemar_10db": mcnemar_10db,
        "nonstationary_audit": nonstat_audit,
        "tau_fpr_power": tau_fpr_power,
    }



def audit_29_agents_fpr_and_power(
    n: int = 400,
    n_seeds: int = 100,
    n_surr: int = 99,
    seed: int = 42,
    alpha: float = 0.03,
) -> Dict[str, Any]:
    """Audit all 29 estimator agents on white_noise, ar2_warm300, rossler@15dB, and henon@15dB with BH-FDR."""
    orch = MultiAgentOrchestrator(max_workers=1)
    agent_names = list(orch.agents.keys())

    def _gen_series(kind: str, s: int) -> np.ndarray:
        rg = np.random.default_rng(s)
        if kind == "white_noise":
            return rg.normal(0.0, 1.0, n)
        if kind == "ar2_warm300":
            tot = n + 300
            a = np.zeros(tot)
            for i in range(2, tot):
                a[i] = 1.2 * a[i - 1] - 0.5 * a[i - 2] + rg.normal(0.0, 0.3)
            return a[300:]
        if kind == "rossler_15db":
            return _rk4_rossler(n=n, seed=s) + rg.normal(0.0, 10.0 ** (-15.0 / 20.0), n)
        # henon_15db
        xh, yh = 0.1 + rg.normal(0, 0.01), 0.1
        for _ in range(100):
            xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
        out = np.zeros(n)
        for i in range(n):
            xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
            out[i] = xh
        std_o = (out - out.mean()) / max(float(out.std()), 1e-9)
        return std_o + rg.normal(0.0, 10.0 ** (-15.0 / 20.0), n)

    systems = ("white_noise", "ar2_warm300", "rossler_15db", "henon_15db")
    raw_hits: Dict[str, Dict[str, int]] = {sn: {an: 0 for an in agent_names} for sn in systems}
    bh_hits: Dict[str, Dict[str, int]] = {sn: {an: 0 for an in agent_names} for sn in systems}

    for sn in systems:
        for tr in range(n_seeds):
            arr = _gen_series(sn, seed + 25000 + tr * 43)
            hv = orch.analyze(arr, n_surrogates=n_surr, surrogate_mode="iaaft", seed=seed + tr)
            p_list: List[Tuple[str, float]] = []
            for an in agent_names:
                pv = hv.results[an].p_vs_null
                if pv is not None and math.isfinite(pv):
                    if pv <= alpha:
                        raw_hits[sn][an] += 1
                    if orch.agents[an].contract.iaaft_calibratable:
                        p_list.append((an, float(pv)))
            # Benjamini-Hochberg across the 29 agents per trial
            p_list.sort(key=lambda x: x[1])
            m_tot = len(p_list)
            max_k = -1
            for rank_1, (_, pv) in enumerate(p_list, 1):
                if pv <= (rank_1 / float(max(m_tot, 1))) * alpha:
                    max_k = rank_1
            if max_k > 0:
                for an, _ in p_list[:max_k]:
                    bh_hits[sn][an] += 1

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sn in systems:
        summary[sn] = {
            an: {
                "raw_rate": raw_hits[sn][an] / float(n_seeds),
                "bh_rate": bh_hits[sn][an] / float(n_seeds),
                "iaaft_calibratable": orch.agents[an].contract.iaaft_calibratable,
            }
            for an in agent_names
        }
    return {"n": n, "n_seeds": n_seeds, "n_surr": n_surr, "alpha": alpha, "summary": summary}



# ==============================================================================
# MODULE 17 (v8.10.3 - P1): CONVERGENCE MATRIX, 29x4 NOISE TESTS, MC INTEGRAL & PRE/POST IAAFT
# ==============================================================================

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



# ==============================================================================
# MODULE 18 (v8.10.7): CONFIRMATORY CALIBRATION & SCIENTIFIC INTEGRITY ENGINE
# ==============================================================================
import os as _os
from collections import OrderedDict as _OrderedDict
from concurrent.futures import ProcessPoolExecutor as _ProcessPoolExecutor, as_completed as _as_completed

_CODE_SHA256_CACHE: Optional[str] = None


def _code_sha256() -> str:
    """Stable SHA-256 of the running source file (cached; falls back to VERSION if unavailable)."""
    global _CODE_SHA256_CACHE
    if _CODE_SHA256_CACHE is not None:
        return _CODE_SHA256_CACHE
    try:
        p = Path(__file__)
        if p.is_file():
            _CODE_SHA256_CACHE = hashlib.sha256(p.read_bytes()).hexdigest()
            return _CODE_SHA256_CACHE
    except Exception:
        pass
    _CODE_SHA256_CACHE = hashlib.sha256(VERSION.encode("utf-8")).hexdigest()
    return _CODE_SHA256_CACHE


def _env_fingerprint() -> str:
    """Compact runtime dependency fingerprint for provenance & cache keys."""
    return (
        f"py={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        f"|np={np.__version__}|pd={pd.__version__}|sp={_pkg_version('scipy')}"
    )


def _stable_system_id(system_name: str) -> int:
    """Position-independent 64-bit integer ID derived from canonical system name SHA-256."""
    return int.from_bytes(hashlib.sha256(str(system_name).encode("utf-8")).digest()[:8], "little")


def _limit_blas_threads(limit: int = 1) -> Dict[str, Any]:
    """Limit BLAS/OpenMP threads via explicit env override and threadpoolctl when installed."""
    lim_str = str(max(1, int(limit)))
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        _os.environ[env_k] = lim_str
    used_tpc = False
    try:
        from threadpoolctl import threadpool_limits  # type: ignore
        threadpool_limits(limits=int(limit))
        used_tpc = True
    except Exception:
        used_tpc = False
    return {"limit": int(limit), "threadpoolctl_applied": used_tpc}


def canonical_ordered_hash(series: Sequence[float]) -> str:
    """SHA-256 over IEEE-754 float64 values in their exact analyzed order (NOT sorted).

    Explicitly distinguishes finite values (0), NaN (1), +Inf (2), and -Inf (3),
    and normalizes -0.0 to +0.0.
    """
    arr = np.ascontiguousarray(np.asarray(series, dtype=np.float64).ravel())
    tags = np.where(
        np.isnan(arr),
        1,
        np.where(np.isposinf(arr), 2, np.where(np.isneginf(arr), 3, 0)),
    ).astype(np.uint8)
    clean = np.where(tags == 0, arr + 0.0, 0.0).astype("<f8", copy=False)
    h = hashlib.sha256()
    h.update(len(arr).to_bytes(8, "little"))
    h.update(tags.tobytes())
    h.update(clean.tobytes())
    return h.hexdigest()


def _safe_cache_encode(obj: Any) -> Any:
    """Safe JSON-compatible encoder (no pickle) preserving HolographicVector, AgentResult, NaN/Inf."""
    if isinstance(obj, HolographicVector):
        return {
            "__type__": "HolographicVector",
            "data": {k: _safe_cache_encode(v) for k, v in obj.__dict__.items()},
        }
    if isinstance(obj, AgentResult):
        return {
            "__type__": "AgentResult",
            "data": {k: _safe_cache_encode(v) for k, v in obj.__dict__.items()},
        }
    if isinstance(obj, TLogClass):
        return {"__type__": "TLogClass", "value": obj.value}
    if isinstance(obj, np.ndarray):
        return {"__type__": "ndarray", "dtype": str(obj.dtype), "data": _safe_cache_encode(obj.tolist())}
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if math.isnan(fv):
            return {"__float__": "nan"}
        if math.isinf(fv):
            return {"__float__": "+inf" if fv > 0 else "-inf"}
        return fv
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_cache_encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_cache_encode(v) for v in obj]
    return obj


def _safe_cache_decode(obj: Any) -> Any:
    """Inverse of _safe_cache_encode (strictly safe JSON decoding, zero code execution)."""
    if isinstance(obj, dict):
        if "__float__" in obj and len(obj) == 1:
            tag = obj["__float__"]
            return float("nan") if tag == "nan" else (float("inf") if tag == "+inf" else float("-inf"))
        t = obj.get("__type__")
        if t == "TLogClass":
            return TLogClass(obj["value"])
        if t == "ndarray":
            return np.asarray(_safe_cache_decode(obj["data"]), dtype=obj.get("dtype", "float64"))
        if t == "AgentResult":
            d = _safe_cache_decode(obj["data"])
            return AgentResult(**d)
        if t == "HolographicVector":
            d = _safe_cache_decode(obj["data"])
            return HolographicVector(**d)
        return {k: _safe_cache_decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_cache_decode(v) for v in obj]
    return obj


class DeterministicAnalysisCache:
    """Targeted deterministic cache (v8.11.0): safe SHA-256-verified JSON disk persistence
    (no pickle), LRU entry cap, and optional byte-size limit."""

    def __init__(
        self,
        enabled: bool = True,
        max_entries: Optional[int] = 1024,
        max_bytes: Optional[int] = None,
        disk_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_entries = int(max_entries) if (max_entries is not None and int(max_entries) > 0) else None
        self.max_bytes = int(max_bytes) if (max_bytes is not None and int(max_bytes) > 0) else None
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self.disk_dir is not None and self.enabled:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._store: "_OrderedDict[str, Tuple[Any, int]]" = _OrderedDict()
        self._current_bytes: int = 0
        self.hits: int = 0
        self.disk_hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.integrity_failures: int = 0

    def make_key(
        self,
        series: Sequence[float],
        *,
        tau_strategy: str = "fixed",
        tau: Optional[int] = None,
        order_id: str = "analyzed",
        normalization_id: str = "raw",
        null_model_id: str = "none",
        n_surrogates: int = 0,
        seed: int = 42,
        extra: str = "",
    ) -> str:
        sig_h = canonical_ordered_hash(series)
        payload = (
            f"{VERSION}|{_code_sha256()}|{_env_fingerprint()}|{sig_h}|{tau_strategy}|{tau}|"
            f"{order_id}|{normalization_id}|{null_model_id}|{int(n_surrogates)}|{int(seed)}|{extra}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _put_mem(self, key: str, val: Any, n_bytes: int) -> None:
        if key in self._store:
            _, old_b = self._store.pop(key)
            self._current_bytes -= old_b
        self._store[key] = (copy.deepcopy(val), n_bytes)
        self._current_bytes += n_bytes
        while (self.max_entries is not None and len(self._store) > self.max_entries) or (
            self.max_bytes is not None and self._current_bytes > self.max_bytes and len(self._store) > 1
        ):
            _, (_, ev_b) = self._store.popitem(last=False)
            self._current_bytes -= ev_b
            self.evictions += 1

    def get_or_compute(self, key: str, compute_fn: Callable[[], Any]) -> Any:
        if self.enabled:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return copy.deepcopy(self._store[key][0])
            if self.disk_dir is not None:
                f_json = self.disk_dir / f"{key}.json"
                if f_json.is_file():
                    try:
                        raw_env = json.loads(f_json.read_text(encoding="utf-8"))
                        payload_str = raw_env.get("payload_json", "")
                        expected_h = raw_env.get("sha256", "")
                        actual_h = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
                        if expected_h and actual_h == expected_h:
                            val = _safe_cache_decode(json.loads(payload_str))
                            self._put_mem(key, val, len(payload_str.encode("utf-8")))
                            self.hits += 1
                            self.disk_hits += 1
                            return copy.deepcopy(val)
                        self.integrity_failures += 1
                    except Exception:
                        self.integrity_failures += 1
        self.misses += 1
        val = compute_fn()
        if self.enabled:
            payload_str = json.dumps(_safe_cache_encode(val), separators=(",", ":"), allow_nan=False)
            n_b = len(payload_str.encode("utf-8"))
            self._put_mem(key, val, n_b)
            if self.disk_dir is not None:
                f_json = self.disk_dir / f"{key}.json"
                f_tmp = self.disk_dir / f".{key}.{_os.getpid()}.tmp"
                try:
                    env = {
                        "sha256": hashlib.sha256(payload_str.encode("utf-8")).hexdigest(),
                        "payload_json": payload_str,
                    }
                    f_tmp.write_text(json.dumps(env, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                    _os.replace(f_tmp, f_json)
                except Exception:
                    pass
        return val

    def stats(self) -> Dict[str, int]:
        return {
            "enabled": int(self.enabled),
            "entries": len(self._store),
            "bytes": int(self._current_bytes),
            "hits": self.hits,
            "disk_hits": self.disk_hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "integrity_failures": self.integrity_failures,
        }


def generate_iaaft_multistart(
    series: np.ndarray,
    rng: np.random.Generator,
    n_starts: int = 5,
    max_iter: int = 100,
    tol_fft: float = 1e-3,
    return_projections: bool = False,
) -> Tuple[np.ndarray, IAAFTDiagnostics, Dict[str, Any]]:
    """v8.10.6+ Bloc A: IAAFT multi-start garantissant l'alignement exact entre le substitut
    retourné et le critère de sélection (eps_fft_selected == eps_fft_best de l'itéré retourné)."""
    x = np.asarray(series, dtype=np.float64).ravel()
    best_surr = x.copy()
    best_diag: Optional[IAAFTDiagnostics] = None
    best_eps = float("inf")
    selected_start_index = 0
    selected_start_seed = 0
    all_starts: List[Dict[str, Any]] = []
    n_s = max(1, int(n_starts))
    for s in range(n_s):
        start_seed = int(rng.integers(0, 2**62))
        rng_s = np.random.default_rng(start_seed)
        surr, diag = generate_surrogate_iaaft_adaptive(
            x,
            rng_s,
            max_iter=max_iter,
            tol_fft=tol_fft,
            return_projections=return_projections,
            return_best=True,
        )
        all_starts.append({
            "start_index": s,
            "start_seed": start_seed,
            "best_iteration": diag.best_iteration,
            "eps_fft_selected": diag.eps_fft_selected,
            "eps_fft_best": diag.eps_fft_best,
            "eps_fft_final": diag.eps_fft_final,
            "eps_fft_centered_final": diag.eps_fft_centered_final,
            "n_iterations": diag.n_iterations,
            "stop_reason": diag.stop_reason,
        })
        if diag.eps_fft_selected < best_eps:
            best_eps = diag.eps_fft_selected
            best_surr, best_diag = surr, diag
            selected_start_index = s
            selected_start_seed = start_seed
    assert best_diag is not None
    report = {
        "n_starts": n_s,
        "selected_start_index": selected_start_index,
        "selected_start_seed": selected_start_seed,
        "best_iteration": best_diag.best_iteration,
        "eps_fft_selected": best_eps,
        "eps_fft_final": best_diag.eps_fft_final,
        "best_start_eps_fft": best_eps,
        "all_starts": all_starts,
        "null_model_label": f"iaaft_multistart_{n_s}",
    }
    return best_surr, best_diag, report


def _min_circular_shift_l2_dist(x: np.ndarray, s: np.ndarray, norm_x: float) -> float:
    """Minimum normalized L2 distance between x and all circular shifts of s in O(n log n)."""
    xc = x - float(np.mean(x))
    sc = s - float(np.mean(s))
    n = len(xc)
    if n == 0 or norm_x <= 0.0:
        return float("nan")
    cc = np.fft.irfft(np.fft.rfft(xc) * np.conj(np.fft.rfft(sc)), n=n)
    energy = float(np.dot(xc, xc) + np.dot(sc, sc))
    min_sq = max(0.0, energy - 2.0 * float(np.max(cc)))
    return float(math.sqrt(min_sq) / norm_x)


def surrogate_diversity_diagnostics(
    original: np.ndarray,
    surrogates: Sequence[np.ndarray],
    max_pairs: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """v8.10.6+ Bloc B: Comptage exhaustif des doublons exacts via SHA-256, échantillonnage
    sans remplacement de paires uniques pour les quasi-doublons, et distance circulaire."""
    x = np.asarray(original, dtype=np.float64).ravel()
    norm_x = max(float(np.linalg.norm(x - np.mean(x))), 1e-18)
    arrs = [np.asarray(s, dtype=np.float64).ravel() for s in surrogates]
    n_surr = len(arrs)

    dists_to_orig = [float(np.linalg.norm(s - x) / norm_x) for s in arrs]
    circ_dists = [_min_circular_shift_l2_dist(x, s, norm_x) for s in arrs]

    hash_counts: Dict[str, int] = {}
    for s in arrs:
        h = canonical_ordered_hash(s)
        hash_counts[h] = hash_counts.get(h, 0) + 1
    n_exact_dup_pairs = sum(c * (c - 1) // 2 for c in hash_counts.values() if c > 1)
    n_exact_dup_surrogates = sum(c - 1 for c in hash_counts.values() if c > 1)

    inter_dists: List[float] = []
    n_near_dup_sampled = 0
    total_pairs = n_surr * (n_surr - 1) // 2
    n_pairs_sampled = 0
    if n_surr >= 2:
        if total_pairs <= int(max_pairs):
            pairs = [(i, j) for i in range(n_surr) for j in range(i + 1, n_surr)]
        else:
            rng_idx = np.random.default_rng(seed)
            flat_ids = rng_idx.choice(total_pairs, size=int(max_pairs), replace=False)
            pairs = []
            for fid in flat_ids:
                k = int(fid)
                i = n_surr - 2 - int(math.floor(math.sqrt(-8 * k + 4 * n_surr * (n_surr - 1) - 7) / 2.0 - 0.5))
                j = k + i + 1 - n_surr * (n_surr - 1) // 2 + (n_surr - i) * ((n_surr - i) - 1) // 2
                pairs.append((i, j))
        n_pairs_sampled = len(pairs)
        for i, j in pairs:
            d = float(np.linalg.norm(arrs[i] - arrs[j]) / norm_x)
            inter_dists.append(d)
            if 0.0 < d < 1e-6:
                n_near_dup_sampled += 1

    return {
        "n_surrogates": n_surr,
        "n_unique_hashes": len(hash_counts),
        "n_exact_duplicates": int(n_exact_dup_pairs),
        "n_exact_duplicate_surrogates": int(n_exact_dup_surrogates),
        "n_near_duplicates": int(n_near_dup_sampled),
        "total_unique_pairs": int(total_pairs),
        "n_pairs_sampled": int(n_pairs_sampled),
        "pairs_sampled_without_replacement": True,
        "mean_dist_to_original": float(np.mean(dists_to_orig)) if dists_to_orig else float("nan"),
        "min_dist_to_original": float(np.min(dists_to_orig)) if dists_to_orig else float("nan"),
        "mean_min_circshift_dist_to_orig": float(np.mean(circ_dists)) if circ_dists else float("nan"),
        "min_circshift_dist_to_orig": float(np.min(circ_dists)) if circ_dists else float("nan"),
        "mean_inter_surrogate_dist": float(np.mean(inter_dists)) if inter_dists else float("nan"),
    }


CALIBRATION_HYPOTHESIS_ROLES: Dict[str, str] = {
    "white_noise": "H0_null",
    "pink_noise": "H0_null",
    "ar1_085": "H0_null",
    "ar2_osc": "H0_null",
    "arma11": "H0_null",
    "brown_noise": "nonstationary_control",
    "structural_break": "nonstationary_control",
    "garch11": "H1_nonlinear_volatility",
    "sine_pure": "H1_harmonic",
    "quasiperiodic": "H1_harmonic",
    "multiharmonic": "H1_harmonic",
    "lorenz63": "H1_nonlinear_deterministic",
    "rossler_rk4": "H1_nonlinear_deterministic",
    "logistic_chaos": "H1_nonlinear_deterministic",
    "henon": "H1_nonlinear_deterministic",
    "constant": "edge_case",
    "all_zeros": "edge_case",
    "nan_fragmented": "edge_case",
}


def get_calibration_role(system_name: str, surrogate_mode: str = "iaaft") -> str:
    """Return hypothesis role conditioned on BOTH the generating system and the null model."""
    sn = str(system_name)
    sm = str(surrogate_mode).lower()
    if sn in ("constant", "all_zeros", "nan_fragmented"):
        return "edge_case"
    if sn in ("brown_noise", "structural_break"):
        return "nonstationary_control"
    if sn == "white_noise":
        return "H0_null"
    if sn in ("ar1_085", "ar2_osc", "arma11", "pink_noise"):
        return "H1_linear_autocorrelated" if sm == "perm" else "H0_null"
    if sn in ("sine_pure", "quasiperiodic", "multiharmonic"):
        return "H0_spectral_preserving" if sm.startswith("iaaft") else "H1_harmonic"
    if sn == "garch11":
        return "H1_nonlinear_volatility"
    if sn in ("lorenz63", "rossler_rk4", "logistic_chaos", "henon"):
        return "H1_nonlinear_deterministic"
    return CALIBRATION_HYPOTHESIS_ROLES.get(sn, "unknown")


def _generate_gaussian_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Strict stationary Gaussian 1/f linear process via complex Gaussian Fourier coefficients."""
    fr = np.fft.rfftfreq(n, d=1.0)
    scale = np.zeros_like(fr)
    scale[1:] = 1.0 / np.sqrt(fr[1:])
    re = rng.normal(0.0, 1.0, len(fr))
    im = rng.normal(0.0, 1.0, len(fr))
    im[0] = 0.0
    if n % 2 == 0:
        im[-1] = 0.0
    spec = scale * (re + 1j * im)
    pink = np.fft.irfft(spec, n=n)
    sd = float(np.std(pink))
    return (pink - float(np.mean(pink))) / max(sd, 1e-9)


def generate_calibration_library(n: int = 300, seed: int = 42) -> Dict[str, Tuple[np.ndarray, str, str]]:
    """v8.10.7 Bloc C: Bibliothèque multi-familles (pink_noise gaussien complexe linéaire)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    lib: Dict[str, Tuple[np.ndarray, str, str]] = {}
    lib["white_noise"] = (rng.normal(0, 1, n), "noise", "stationary_iid")
    lib["pink_noise"] = (_generate_gaussian_pink_noise(n, rng), "noise", "stationary_gaussian_1f")
    lib["brown_noise"] = (np.cumsum(rng.normal(0, 1, n)) / math.sqrt(n), "noise", "nonstationary")

    bm = _generate_benchmark_systems(n, seed=seed)
    lib["ar1_085"] = (bm["ar1_085"][0], "linear", "stationary_ar1")

    tot = n + 300
    ar2 = np.zeros(tot, dtype=np.float64)
    for i in range(2, tot):
        ar2[i] = 1.2 * ar2[i - 1] - 0.5 * ar2[i - 2] + rng.normal(0.0, 0.3)
    lib["ar2_osc"] = (ar2[300:], "linear", "stationary_ar2")

    eps_arma = rng.normal(0.0, 1.0, tot)
    arma = np.zeros(tot, dtype=np.float64)
    for i in range(1, tot):
        arma[i] = 0.7 * arma[i - 1] + eps_arma[i] + 0.4 * eps_arma[i - 1]
    lib["arma11"] = (arma[300:], "linear", "stationary_arma11")

    lib["garch11"] = (bm["garch11"][0], "nonlinear_stochastic", "volatility_clustering")
    lib["sine_pure"] = (np.sin(2 * np.pi * t / 50.0), "harmonic", "periodic_deterministic")
    lib["quasiperiodic"] = (np.sin(2 * np.pi * t / 31.0) + 0.7 * np.sin(2 * np.pi * t / (31.0 * PHI)), "harmonic", "quasiperiodic_incommensurate")
    lib["multiharmonic"] = (np.sin(2 * np.pi * t / 40.0) + 0.5 * np.sin(4 * np.pi * t / 40.0) + 0.25 * np.cos(6 * np.pi * t / 40.0), "harmonic", "multiharmonic")
    lib["lorenz63"] = (bm["lorenz63"][0], "chaos_continuous", "strange_attractor_3d")
    lib["rossler_rk4"] = (_rk4_rossler(n, seed=seed), "chaos_continuous", "strange_attractor_3d")
    lib["logistic_chaos"] = (bm["logistic_chaos"][0], "chaos_discrete", "fully_chaotic")

    xh, yh = 0.1 + float(rng.normal(0, 0.01)), 0.1
    for _ in range(100):
        xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
    hen = np.zeros(n, dtype=np.float64)
    for i in range(n):
        xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
        hen[i] = xh
    lib["henon"] = ((hen - np.mean(hen)) / max(float(np.std(hen)), 1e-9), "chaos_discrete", "henon_map")

    sb_sig = np.where(t < n // 2, 0.0, 2.5) + rng.normal(0.0, 0.5, n)
    lib["structural_break"] = (sb_sig, "nonstationary", "level_shift_step")
    lib["constant"] = (np.ones(n) * 5.0, "edge_case", "degenerate_constant")
    lib["all_zeros"] = (np.zeros(n), "edge_case", "degenerate_zero")
    nan_sig = rng.normal(0.0, 1.0, n)
    nan_sig[::15] = np.nan
    lib["nan_fragmented"] = (nan_sig, "edge_case", "missing_values_fragmented")
    return lib


def _generate_calibration_signal(system_name: str, n_points: int, trial_seed: int) -> np.ndarray:
    """Deterministic single-system generator for calibration trials (fast, no unrelated RNG draws)."""
    rg = np.random.default_rng(trial_seed)
    if system_name == "white_noise":
        return rg.normal(0.0, 1.0, n_points)
    if system_name == "ar1_085":
        tot = n_points + 200
        a_arr = np.zeros(tot, dtype=np.float64)
        for i in range(1, tot):
            a_arr[i] = 0.85 * a_arr[i - 1] + rg.normal(0.0, 0.4)
        return a_arr[200:]
    if system_name == "ar2_osc":
        tot = n_points + 300
        a_arr = np.zeros(tot, dtype=np.float64)
        for i in range(2, tot):
            a_arr[i] = 1.2 * a_arr[i - 1] - 0.5 * a_arr[i - 2] + rg.normal(0.0, 0.3)
        return a_arr[300:]
    if system_name == "arma11":
        tot = n_points + 300
        eps = rg.normal(0.0, 1.0, tot)
        a_arr = np.zeros(tot, dtype=np.float64)
        for i in range(1, tot):
            a_arr[i] = 0.7 * a_arr[i - 1] + eps[i] + 0.4 * eps[i - 1]
        return a_arr[300:]
    if system_name == "pink_noise":
        return _generate_gaussian_pink_noise(n_points, rg)
    lib = generate_calibration_library(n=n_points, seed=trial_seed)
    if system_name in lib:
        return lib[system_name][0]
    raise ValueError(f"Unknown calibration system: {system_name}")


def _calibration_trial_provenance(
    system_name: str,
    trial_id: int,
    n_points: int,
    n_surrogates: int,
    tau_strategy: str,
    surrogate_mode: str,
    master_seed: int,
    store_null_distributions: bool = False,
) -> str:
    sys_id = _stable_system_id(system_name)
    payload = (
        f"{VERSION}|{_code_sha256()}|{_env_fingerprint()}|{system_name}|{sys_id}|"
        f"{trial_id}|{n_points}|{n_surrogates}|{tau_strategy}|{surrogate_mode}|"
        f"{master_seed}|{int(store_null_distributions)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


CHECKPOINT_REUSE_STATUSES = frozenset({"ok", "not_applicable", "insufficient_data", "invalid_maxt"})
CHECKPOINT_RETRY_STATUSES = frozenset({"error", "numerical_error", "execution_error", "interrupted"})


def _run_maxt_calibration_trial(task: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable worker executing a single independent MaxT calibration trial."""
    _limit_blas_threads(1)
    t0 = time.perf_counter()
    sn = str(task["system"])
    sys_id = _stable_system_id(sn)
    trial_id = int(task["trial_id"])
    master_seed = int(task["master_seed"])
    n_points = int(task["n_points"])
    n_surrogates = int(task["n_surrogates"])
    tau_strategy = str(task["tau_strategy"])
    surrogate_mode = str(task["surrogate_mode"])
    prov_hash = str(task["provenance_hash"])
    store_nulls = bool(task.get("store_null_distributions", False))
    alpha_levels = [float(a) for a in task.get("alpha_levels", (0.01, 0.03, 0.05))]
    prev_attempts = list(task.get("attempt_history", []))

    ss_trial = np.random.SeedSequence([master_seed, sys_id, trial_id, 0])
    ss_iaaft = np.random.SeedSequence([master_seed, sys_id, trial_id, 1])
    trial_seed = int(ss_trial.generate_state(1)[0])
    iaaft_seed = int(ss_iaaft.generate_state(1)[0])

    rec: Dict[str, Any] = {
        "system": sn,
        "system_id": sys_id,
        "hypothesis_role": get_calibration_role(sn, surrogate_mode),
        "trial_id": trial_id,
        "trial_seed": trial_seed,
        "iaaft_seed": iaaft_seed,
        "n_points": n_points,
        "n_surrogates_requested": n_surrogates,
        "tau_strategy": tau_strategy,
        "tau_used": 1,
        "surrogate_mode": surrogate_mode,
        "provenance_hash": prov_hash,
        "status": "execution_error",
        "error": None,
        "p_maxT_global": None,
        "p_min_effective": None,
        "alpha_admissibility": {},
        "p_maxT_by_agent": {},
        "p_vs_null_raw": {},
        "p_vs_null_sym": {},
        "M_observed": None,
        "M_null_95": None,
        "driver_agent": None,
        "agents_tested": 0,
        "n_surrogates_common": 0,
        "common_surrogate_indices": [],
        "surrogate_retention_ratio": 0.0,
        "agent_values": {},
        "agent_statuses": {},
        "attempt_number": len(prev_attempts) + 1,
        "attempt_history": prev_attempts,
        "elapsed_seconds": 0.0,
    }
    try:
        sig = _generate_calibration_signal(sn, n_points, trial_seed)
        orch = MultiAgentOrchestrator(max_workers=1)
        hv = orch.analyze(
            sig,
            n_surrogates=n_surrogates,
            surrogate_mode=surrogate_mode,
            seed=iaaft_seed,
            tau_strategy=tau_strategy,
        )
        maxt_detail = compute_maxT_global_pvalue(
            hv.results,
            orch.agents,
            n_surrogates_requested=n_surrogates,
            n_surrogates_generated=n_surrogates,
            alpha=min(alpha_levels) if alpha_levels else 0.03,
        )
        p_m = hv.p_maxT_global
        n_common = int(maxt_detail.get("n_surrogates_common", maxt_detail.get("n_surrogates_used", 0)))
        p_min_eff = (1.0 / float(n_common + 1)) if n_common > 0 else None
        rec["tau_used"] = int(hv.tau_used)
        rec["p_maxT_global"] = float(p_m) if (p_m is not None and math.isfinite(p_m)) else None
        rec["p_min_effective"] = p_min_eff
        rec["alpha_admissibility"] = {
            str(af): bool(p_min_eff is not None and p_min_eff <= af + 1e-12)
            for af in alpha_levels
        }
        rec["p_maxT_by_agent"] = hv.p_maxT_by_agent or {}
        rec["p_vs_null_raw"] = {
            nm: (float(r.p_vs_null) if (r.p_vs_null is not None and math.isfinite(r.p_vs_null)) else None)
            for nm, r in hv.results.items()
        }
        rec["p_vs_null_sym"] = {
            nm: (float(r.p_vs_null_sym) if (r.p_vs_null_sym is not None and math.isfinite(r.p_vs_null_sym)) else None)
            for nm, r in hv.results.items()
        }
        rec["M_observed"] = hv.M_maxT_obs
        rec["M_null_95"] = hv.M_maxT_null95
        rec["driver_agent"] = hv.maxT_driver_agent
        rec["agents_tested"] = int(maxt_detail.get("agents_tested", 0))
        rec["n_surrogates_common"] = n_common
        rec["common_surrogate_indices"] = list(maxt_detail.get("common_surrogate_indices", []))
        rec["surrogate_retention_ratio"] = float(maxt_detail.get("surrogate_retention_ratio", 0.0))
        rec["agent_values"] = {
            nm: (float(r.value) if math.isfinite(r.value) else None)
            for nm, r in hv.results.items()
        }
        rec["agent_statuses"] = {nm: r.status for nm, r in hv.results.items()}
        if store_nulls:
            rec["null_distributions"] = {
                nm: list(r.surrogate_values) if r.surrogate_values is not None else []
                for nm, r in hv.results.items()
            }
        rec["status"] = "ok" if rec["p_maxT_global"] is not None else "invalid_maxt"
    except Exception as exc:
        rec["status"] = "execution_error"
        rec["error"] = str(exc)
    rec["elapsed_seconds"] = float(time.perf_counter() - t0)
    return rec


def validate_maxT_calibration(
    n_seeds: int = 200,
    n_surrogates: int = 199,
    alpha_levels: Sequence[float] = (0.01, 0.03, 0.05),
    n_points: int = 300,
    seed: int = 42,
    systems: Sequence[str] = ("white_noise", "ar1_085"),
    n_workers: int = 1,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    tau_strategy: str = "fixed",
    surrogate_mode: str = "iaaft",
    store_null_distributions: bool = False,
    profile: str = "fast_exploration",
    retry_failed_checkpoints: bool = True,
) -> Dict[str, Any]:
    """v8.11.0: Calibration confirmatoire déterministe de MaxT avec profils explicites
    (fast_exploration vs full_scientific), métriques simultanées R_conditional/R_global/R_failure,
    admissibilité par alpha découplée, et reprise par statut préservant attempt_history."""
    if profile not in ("fast_exploration", "full_scientific"):
        raise ValueError(f"Unknown conservation profile: {profile}")
    store_nulls_eff = bool(store_null_distributions or (profile == "full_scientific"))
    sys_tuple = tuple(systems)
    alpha_tuple = tuple(float(a) for a in alpha_levels)
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_path is not None:
        ckpt_path.mkdir(parents=True, exist_ok=True)

    tasks_to_run: List[Dict[str, Any]] = []
    loaded_trials: Dict[Tuple[str, int], Dict[str, Any]] = {}
    n_resumed = 0
    n_retried = 0

    for sn in sys_tuple:
        for tr in range(int(n_seeds)):
            prov = _calibration_trial_provenance(
                sn,
                tr,
                int(n_points),
                int(n_surrogates),
                tau_strategy,
                surrogate_mode,
                int(seed),
                store_null_distributions=store_nulls_eff,
            )
            prev_attempts: List[Dict[str, Any]] = []
            if ckpt_path is not None:
                f_ckpt = ckpt_path / f"{sn}__trial_{tr:05d}.json"
                if f_ckpt.exists():
                    try:
                        saved = json.loads(f_ckpt.read_text(encoding="utf-8"))
                        if saved.get("provenance_hash") == prov:
                            st_saved = str(saved.get("status", "execution_error"))
                            if st_saved in CHECKPOINT_REUSE_STATUSES or not retry_failed_checkpoints:
                                loaded_trials[(sn, tr)] = saved
                                n_resumed += 1
                                continue
                            if st_saved in CHECKPOINT_RETRY_STATUSES:
                                prev_attempts = list(saved.get("attempt_history", []))
                                prev_attempts.append({
                                    "attempt_number": int(saved.get("attempt_number", len(prev_attempts) + 1)),
                                    "status": st_saved,
                                    "error": saved.get("error"),
                                    "elapsed_seconds": saved.get("elapsed_seconds"),
                                })
                                n_retried += 1
                    except Exception:
                        pass
            tasks_to_run.append({
                "system": sn,
                "trial_id": tr,
                "master_seed": int(seed),
                "n_points": int(n_points),
                "n_surrogates": int(n_surrogates),
                "tau_strategy": tau_strategy,
                "surrogate_mode": surrogate_mode,
                "provenance_hash": prov,
                "store_null_distributions": store_nulls_eff,
                "alpha_levels": alpha_tuple,
                "attempt_history": prev_attempts,
            })

    def _save_trial(rec: Dict[str, Any]) -> None:
        if ckpt_path is None:
            return
        target_f = ckpt_path / f"{rec['system']}__trial_{int(rec['trial_id']):05d}.json"
        tmp_f = ckpt_path / f".{rec['system']}__trial_{int(rec['trial_id']):05d}.{_os.getpid()}.tmp"
        tmp_f.write_text(json.dumps(_strict_json(rec), ensure_ascii=False, allow_nan=False), encoding="utf-8")
        _os.replace(tmp_f, target_f)

    workers_eff = max(1, int(n_workers))
    if workers_eff > 1 and len(tasks_to_run) > 1:
        _limit_blas_threads(1)
        with _ProcessPoolExecutor(max_workers=workers_eff) as pool:
            futures = [pool.submit(_run_maxt_calibration_trial, t) for t in tasks_to_run]
            for fut in _as_completed(futures):
                rec = fut.result()
                _save_trial(rec)
                loaded_trials[(rec["system"], int(rec["trial_id"]))] = rec
    else:
        for task in tasks_to_run:
            rec = _run_maxt_calibration_trial(task)
            _save_trial(rec)
            loaded_trials[(rec["system"], int(rec["trial_id"]))] = rec

    all_trials: List[Dict[str, Any]] = [
        loaded_trials[(sn, tr)] for sn in sys_tuple for tr in range(int(n_seeds))
    ]

    summary: Dict[str, Any] = {}
    for sn in sys_tuple:
        sys_trials = [t for t in all_trials if t["system"] == sn]
        valid_trials = [
            t for t in sys_trials
            if t.get("status") == "ok" and t.get("p_maxT_global") is not None and math.isfinite(float(t["p_maxT_global"]))
        ]
        valid_p = [float(t["p_maxT_global"]) for t in valid_trials]
        n_req = len(sys_trials)
        nv = len(valid_p)
        n_fail = n_req - nv
        fail_rate = float(n_fail / max(n_req, 1))
        summary[sn] = {}
        for af in alpha_tuple:
            adm_trials = [
                t for t in valid_trials
                if (t.get("p_min_effective") is not None and float(t["p_min_effective"]) <= af + 1e-12)
            ]
            n_adm = len(adm_trials)
            def _wci(k_cnt: int, n_cnt: int) -> Tuple[float, float]:
                if n_cnt <= 0:
                    return float("nan"), float("nan")
                p_hat = float(k_cnt / n_cnt)
                z = 1.96
                den = 1.0 + z * z / n_cnt
                ctr = (p_hat + z * z / (2.0 * n_cnt)) / den
                hlf = z * math.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n_cnt)) / n_cnt) / den
                return max(0.0, ctr - hlf), min(1.0, ctr + hlf)

            w_fail = _wci(n_fail, n_req)
            if nv > 0:
                n_rej = int(sum(1 for p in valid_p if p <= af))
                n_rej_adm = int(sum(1 for t in adm_trials if float(t["p_maxT_global"]) <= af))
                r_cond = float(n_rej / nv)
                r_adm = float(n_rej_adm / n_adm) if n_adm > 0 else float("nan")
                r_glob = float(n_rej / max(n_req, 1))
                w_cond = _wci(n_rej, nv)
                w_adm = _wci(n_rej_adm, n_adm)
                w_glob = _wci(n_rej, n_req)
                summary[sn][af] = {
                    "n_seeds_requested": n_req,
                    "n_seeds_valid": nv,
                    "n_seeds_failed": n_fail,
                    "n_alpha_admissible": n_adm,
                    "alpha_admissible_fraction": float(n_adm / nv),
                    "n_rejected": n_rej,
                    "n_rejected_admissible": n_rej_adm,
                    "empirical_rejection_rate": r_cond,
                    "R_conditional": r_cond,
                    "R_admissible": r_adm,
                    "R_global": r_glob,
                    "R_failure": fail_rate,
                    "protocol_failure_rate": fail_rate,
                    "nominal_alpha": af,
                    "wilson_95_lower": w_cond[0],
                    "wilson_95_upper": w_cond[1],
                    "wilson_95_R_conditional": [w_cond[0], w_cond[1]],
                    "wilson_95_R_admissible": [w_adm[0], w_adm[1]],
                    "wilson_95_R_global": [w_glob[0], w_glob[1]],
                    "wilson_95_R_failure": [w_fail[0], w_fail[1]],
                }
            else:
                summary[sn][af] = {
                    "n_seeds_requested": n_req,
                    "n_seeds_valid": 0,
                    "n_seeds_failed": n_fail,
                    "n_alpha_admissible": 0,
                    "alpha_admissible_fraction": 0.0,
                    "n_rejected": 0,
                    "n_rejected_admissible": 0,
                    "empirical_rejection_rate": float("nan"),
                    "R_conditional": float("nan"),
                    "R_admissible": float("nan"),
                    "R_global": 0.0,
                    "R_failure": fail_rate,
                    "protocol_failure_rate": fail_rate,
                    "nominal_alpha": af,
                    "wilson_95_lower": float("nan"),
                    "wilson_95_upper": float("nan"),
                    "wilson_95_R_conditional": [float("nan"), float("nan")],
                    "wilson_95_R_admissible": [float("nan"), float("nan")],
                    "wilson_95_R_global": [0.0, _wci(0, n_req)[1]],
                    "wilson_95_R_failure": [w_fail[0], w_fail[1]],
                }

    return {
        "version": VERSION,
        "profile": profile,
        "store_null_distributions": store_nulls_eff,
        "code_sha256": _code_sha256(),
        "env_fingerprint": _env_fingerprint(),
        "n_seeds_requested": int(n_seeds),
        "n_surrogates": int(n_surrogates),
        "n_points": int(n_points),
        "n_workers": workers_eff,
        "n_resumed_from_checkpoint": int(n_resumed),
        "n_retried_from_checkpoint": int(n_retried),
        "tau_strategy": tau_strategy,
        "surrogate_mode": surrogate_mode,
        "systems": list(sys_tuple),
        "summary": summary,
        "trials": all_trials,
    }


def export_calibration_parquet(cal_result: Dict[str, Any], output_dir: Union[str, Path]) -> Dict[str, Any]:
    """v8.11.0: Exporte la calibration MaxT en schéma Parquet P2 (incluant calibration_agent_observations
    et surrogate_results en profil full_scientific), avec repli CSV propre si pyarrow est absent."""
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    engine = _parquet_engine_available()
    ext = "parquet" if engine is not None else "csv"
    paths: Dict[str, Any] = {
        "status": "ok" if engine is not None else "parquet_engine_unavailable",
        "parquet_engine": engine,
        "format": ext,
    }

    manifest = {
        "version": cal_result.get("version", VERSION),
        "profile": cal_result.get("profile", "fast_exploration"),
        "code_sha256": cal_result.get("code_sha256", _code_sha256()),
        "env_fingerprint": cal_result.get("env_fingerprint", _env_fingerprint()),
        "n_seeds_requested": cal_result.get("n_seeds_requested"),
        "n_surrogates": cal_result.get("n_surrogates"),
        "n_points": cal_result.get("n_points"),
        "n_workers": cal_result.get("n_workers"),
        "tau_strategy": cal_result.get("tau_strategy"),
        "surrogate_mode": cal_result.get("surrogate_mode"),
        "systems": cal_result.get("systems"),
        "parquet_engine": engine,
    }
    p_man = outdir / "manifest.json"
    p_man.write_text(json.dumps(_strict_json(manifest), indent=2, allow_nan=False), encoding="utf-8")
    paths["manifest"] = p_man

    def _write_df(df_out: pd.DataFrame, stem: str) -> Path:
        p = outdir / f"{stem}.{ext}"
        if engine is not None:
            df_out.to_parquet(p, index=False, engine=engine)
        else:
            df_out.to_csv(p, index=False)
        return p

    trials = cal_result.get("trials", [])
    if trials:
        flat_rows = []
        long_rows = []
        surr_rows = []
        for t in trials:
            flat_rows.append({
                "system": t.get("system"),
                "system_id": t.get("system_id"),
                "hypothesis_role": t.get("hypothesis_role"),
                "trial_id": t.get("trial_id"),
                "trial_seed": t.get("trial_seed"),
                "iaaft_seed": t.get("iaaft_seed"),
                "n_points": t.get("n_points"),
                "tau_used": t.get("tau_used"),
                "status": t.get("status"),
                "attempt_number": t.get("attempt_number", 1),
                "p_maxT_global": t.get("p_maxT_global"),
                "p_min_effective": t.get("p_min_effective"),
                "M_observed": t.get("M_observed"),
                "M_null_95": t.get("M_null_95"),
                "driver_agent": t.get("driver_agent"),
                "agents_tested": t.get("agents_tested"),
                "n_surrogates_requested": t.get("n_surrogates_requested"),
                "n_surrogates_common": t.get("n_surrogates_common"),
                "surrogate_retention_ratio": t.get("surrogate_retention_ratio"),
                "elapsed_seconds": t.get("elapsed_seconds"),
                "provenance_hash": t.get("provenance_hash"),
            })
            vals_d = t.get("agent_values", {}) or {}
            st_d = t.get("agent_statuses", {}) or {}
            p_raw_d = t.get("p_vs_null_raw", {}) or {}
            p_sym_d = t.get("p_vs_null_sym", {}) or {}
            p_maxt_d = t.get("p_maxT_by_agent", {}) or {}
            for an in sorted(vals_d.keys()):
                long_rows.append({
                    "system": t.get("system"),
                    "hypothesis_role": t.get("hypothesis_role"),
                    "trial_id": t.get("trial_id"),
                    "trial_seed": t.get("trial_seed"),
                    "tau_used": t.get("tau_used"),
                    "agent": an,
                    "value": vals_d.get(an),
                    "status": st_d.get(an),
                    "p_vs_null_raw": p_raw_d.get(an),
                    "p_vs_null_sym": p_sym_d.get(an),
                    "p_maxT_by_agent": p_maxt_d.get(an),
                })
            nulls_d = t.get("null_distributions")
            if isinstance(nulls_d, dict):
                for an, s_vals in nulls_d.items():
                    for s_idx, sv in enumerate(s_vals):
                        surr_rows.append({
                            "system": t.get("system"),
                            "trial_id": t.get("trial_id"),
                            "agent": an,
                            "surrogate_idx": s_idx,
                            "value": sv,
                        })
        paths["calibration_trials"] = _write_df(pd.DataFrame(flat_rows), "calibration_trials")
        if long_rows:
            paths["calibration_agent_observations"] = _write_df(pd.DataFrame(long_rows), "calibration_agent_observations")
        if surr_rows:
            paths["surrogate_results"] = _write_df(pd.DataFrame(surr_rows), "surrogate_results")

    summ_rows = []
    for sn, lvls in cal_result.get("summary", {}).items():
        for af, info in lvls.items():
            summ_rows.append({"system": sn, "alpha": float(af), **info})
    if summ_rows:
        paths["calibration_summary"] = _write_df(pd.DataFrame(summ_rows), "calibration_summary")

    return paths


def falsify_multidimensional_interactions(
    series: np.ndarray,
    split_idx: Optional[int] = None,
    n_surrogates: int = 39,
    seed: int = 42,
    tau_strategy: str = "fixed",
    series_original: Optional[np.ndarray] = None,
    tau_mode: str = "fixed_from_raw",
    cache: Optional[DeterministicAnalysisCache] = None,
) -> Dict[str, Any]:
    """v8.10.7 Bloc F: Deltas par estimateur (delta_z, delta_m, delta_c, et contrastes d'ordre
    strictement séparés : delta_o_control_sorted_minus_original vs delta_o_value_sorted_minus_analyzed)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)

    def _run_cached(arr: np.ndarray, *, order_id: str, norm_id: str, tau_override: Optional[int]) -> HolographicVector:
        if cache is None:
            return orch.analyze(arr, n_surrogates=0, tau_strategy=tau_strategy, tau=tau_override)
        key = cache.make_key(
            arr,
            tau_strategy=tau_strategy,
            tau=tau_override,
            order_id=order_id,
            normalization_id=norm_id,
            null_model_id="none",
            n_surrogates=0,
            seed=seed,
        )
        return cache.get_or_compute(
            key,
            lambda: orch.analyze(arr, n_surrogates=0, tau_strategy=tau_strategy, tau=tau_override),
        )

    hv_raw = _run_cached(x, order_id="analyzed", norm_id="raw", tau_override=None)
    tau_fixed: Optional[int] = hv_raw.tau_used if tau_mode == "fixed_from_raw" else None

    zc = zscore_by_cohort(x, split_idx=split_idx)
    hv_z = _run_cached(zc["z"], order_id="analyzed", norm_id="zscore", tau_override=tau_fixed)

    # Order contrasts kept strictly distinct (never conflate amplitude sorting with control sorting)
    hv_orig: Optional[HolographicVector] = None
    if series_original is not None:
        x_orig = np.asarray(series_original, dtype=np.float64).ravel()
        hv_orig = _run_cached(x_orig, order_id="original_order", norm_id="raw", tau_override=tau_fixed)
    x_val_sorted = np.sort(x)
    hv_val_sorted = _run_cached(x_val_sorted, order_id="target_value_sorted_order", norm_id="raw", tau_override=tau_fixed)

    hv_pre: Optional[HolographicVector] = None
    hv_post: Optional[HolographicVector] = None
    if split_idx is not None and 20 <= int(split_idx) <= n - 20:
        si = int(split_idx)
        hv_pre = _run_cached(x[:si], order_id="pre_cohort", norm_id="raw", tau_override=tau_fixed)
        hv_post = _run_cached(x[si:], order_id="post_cohort", norm_id="raw", tau_override=tau_fixed)

    rng = np.random.default_rng(seed)
    surr_ctxs = [
        SharedSignalContext(generate_surrogate(x, mode="iaaft", rng=rng), default_tau=hv_raw.tau_used)
        for _ in range(n_surrogates)
    ]
    surr_vals: Dict[str, List[float]] = {nm: [] for nm in orch.agents}
    for sctx in surr_ctxs:
        for nm, ag in orch.agents.items():
            r = ag.run(sctx)
            if r.status in ("ok", "out_of_expected_range") and math.isfinite(r.value):
                surr_vals[nm].append(r.value)

    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    for nm in orch.agents:
        d_entry: Dict[str, Optional[float]] = {}
        v_raw = hv_raw.results[nm].value
        v_z = hv_z.results[nm].value
        v_vsrt = hv_val_sorted.results[nm].value
        d_entry["delta_z_raw_vs_zscore"] = float(v_z - v_raw) if (math.isfinite(v_raw) and math.isfinite(v_z)) else None
        d_entry["delta_o_value_sorted_minus_analyzed"] = float(v_vsrt - v_raw) if (math.isfinite(v_vsrt) and math.isfinite(v_raw)) else None
        if hv_orig is not None:
            v_orig = hv_orig.results[nm].value
            d_ctrl_o = float(v_raw - v_orig) if (math.isfinite(v_raw) and math.isfinite(v_orig)) else None
        else:
            d_ctrl_o = None
        d_entry["delta_o_control_sorted_minus_original"] = d_ctrl_o
        d_entry["delta_o_sorted_minus_original"] = d_ctrl_o
        sv = surr_vals.get(nm, [])
        d_entry["delta_m_obs_vs_null_median"] = float(v_raw - float(np.median(sv))) if (sv and math.isfinite(v_raw)) else None
        if hv_pre is not None and hv_post is not None:
            vp = hv_pre.results[nm].value
            vq = hv_post.results[nm].value
            d_entry["delta_c_post_minus_pre"] = float(vq - vp) if (math.isfinite(vp) and math.isfinite(vq)) else None
        else:
            d_entry["delta_c_post_minus_pre"] = None
        deltas[nm] = d_entry

    return {
        "status": "ok",
        "n_points": n,
        "tau_mode": tau_mode,
        "order_contrast_mode": "control_sorted_vs_original_and_value_sorted" if series_original is not None else "value_sorted_only",
        "tau_used_by_view": {
            "analyzed": hv_raw.tau_used,
            "zscore": hv_z.tau_used,
            "original_order": hv_orig.tau_used if hv_orig is not None else None,
            "target_value_sorted_order": hv_val_sorted.tau_used,
            "pre": hv_pre.tau_used if hv_pre is not None else None,
            "post": hv_post.tau_used if hv_post is not None else None,
        },
        "cache_stats": cache.stats() if cache is not None else None,
        "per_agent_deltas": deltas,
    }


# ==============================================================================
# MODULE 19 (v8.11.1): HOLOGRAPHIC INTEGRITY (P2) & INTER-AGENT DYNAMICS
# ==============================================================================

HOLOGRAPHIC_DIMENSIONS: Tuple[str, ...] = (
    "j_agent",
    "tau",
    "c_cohort",
    "a_control",
    "f_target",
    "r_realization",
    "m_null_model",
    "o_order",
    "z_norm",
    "w_window",
)


@dataclass
class HolographicCell:
    """Single sparse cell of H_{j,tau,c,a,f,r,m,o,z,w}. Uncomputed cells are absent, never zero."""

    j_agent: str
    tau: str
    c_cohort: str
    a_control: str
    f_target: str
    r_realization: str
    m_null_model: str
    o_order: str
    z_norm: str
    w_window: str
    value: Optional[float]
    status: str
    provenance_hash: str
    effective_params: Dict[str, Any] = field(default_factory=dict)

    def key(self) -> Tuple[str, ...]:
        return (
            self.j_agent,
            self.tau,
            self.c_cohort,
            self.a_control,
            self.f_target,
            self.r_realization,
            self.m_null_model,
            self.o_order,
            self.z_norm,
            self.w_window,
        )

    def to_flat_dict(self) -> Dict[str, Any]:
        return {
            "j_agent": self.j_agent,
            "tau": self.tau,
            "c_cohort": self.c_cohort,
            "a_control": self.a_control,
            "f_target": self.f_target,
            "r_realization": self.r_realization,
            "m_null_model": self.m_null_model,
            "o_order": self.o_order,
            "z_norm": self.z_norm,
            "w_window": self.w_window,
            "value": self.value,
            "status": self.status,
            "provenance_hash": self.provenance_hash,
            "series_hash": self.effective_params.get("series_hash"),
            "seed": self.effective_params.get("seed"),
            "tau_used": self.effective_params.get("tau_used"),
            "n_points": self.effective_params.get("n_points"),
            "p_vs_null": self.effective_params.get("p_vs_null"),
            "p_vs_null_sym": self.effective_params.get("p_vs_null_sym"),
            "p_maxT_by_agent": self.effective_params.get("p_maxT_by_agent"),
        }


class SparseHolographicTensor:
    """Sparse 10-dimensional holographic tensor H_{j,tau,c,a,f,r,m,o,z,w} (v8.11.1).

    - Uncomputed combinations are absent (never materialized as 0.0).
    - Silent cell overwrite is forbidden by default (`allow_overwrite=False` raises ValueError);
      when `allow_overwrite=True`, prior cells are archived in `_cell_history`.
    - Projections via `slice_matrix()` enforce strict uniqueness (never silently collapse via aggfunc='first').
    """

    def __init__(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._cells: Dict[Tuple[str, ...], HolographicCell] = {}
        self._cell_history: Dict[Tuple[str, ...], List[HolographicCell]] = {}
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.metadata.setdefault("version", VERSION)
        self.metadata.setdefault("code_sha256", _code_sha256())
        self.metadata.setdefault("env_fingerprint", _env_fingerprint())

    def set_cell(self, cell: HolographicCell, *, allow_overwrite: bool = False) -> None:
        k = cell.key()
        if k in self._cells:
            if not allow_overwrite:
                raise ValueError(
                    f"Silent overwrite forbidden for holographic cell {k}; "
                    "pass allow_overwrite=True to record a new attempt in cell_history."
                )
            self._cell_history.setdefault(k, []).append(self._cells[k])
        self._cells[k] = cell

    def get_cell(self, key: Tuple[str, ...]) -> Optional[HolographicCell]:
        return self._cells.get(key)

    def has_cell(self, key: Tuple[str, ...]) -> bool:
        return key in self._cells

    def cell_history(self, key: Tuple[str, ...]) -> List[HolographicCell]:
        return list(self._cell_history.get(key, []))

    @property
    def n_overwrites(self) -> int:
        return sum(len(v) for v in self._cell_history.values())

    @property
    def n_cells(self) -> int:
        return len(self._cells)

    def dimension_cardinalities(self) -> Dict[str, int]:
        sets = [set() for _ in HOLOGRAPHIC_DIMENSIONS]
        for k in self._cells.keys():
            for idx, v in enumerate(k):
                sets[idx].add(v)
        return {dim: len(sets[i]) for i, dim in enumerate(HOLOGRAPHIC_DIMENSIONS)}

    def theoretical_cartesian_cardinality(self) -> int:
        cards = self.dimension_cardinalities()
        if not self._cells:
            return 0
        prod = 1
        for c in cards.values():
            prod *= max(1, c)
        return int(prod)

    def sparsity_ratio(self) -> float:
        tot = self.theoretical_cartesian_cardinality()
        if tot == 0:
            return 1.0
        return float(1.0 - len(self._cells) / float(tot))

    def ingest_holographic_vector(
        self,
        hv: HolographicVector,
        *,
        c_cohort: str = "full",
        a_control: str = "__index__",
        f_target: str = "target",
        r_realization: str = "observed",
        m_null_model: str = "none",
        o_order: str = "analyzed",
        z_norm: str = "raw",
        w_window: str = "full",
        series_hash: str = "",
        seed: Optional[int] = None,
        provenance_hash: str = "",
        include_surrogates: bool = False,
        allow_overwrite: bool = False,
    ) -> int:
        """Populate 29 agent cells (and optionally ALL surrogate attempts, including invalid ones)
        with series-bound provenance_hash."""
        added = 0
        p_maxt_map = hv.p_maxT_by_agent or {}
        s_hash = series_hash or str(self.metadata.get("ordered_hash", ""))
        eff_seed = seed if seed is not None else self.metadata.get("seed")
        prov = provenance_hash or hashlib.sha256(
            f"{VERSION}|{_code_sha256()}|{s_hash}|{eff_seed}|{hv.tau_strategy}|{hv.tau_used}|"
            f"{c_cohort}|{a_control}|{f_target}|{r_realization}|{m_null_model}|{o_order}|{z_norm}|{w_window}".encode("utf-8")
        ).hexdigest()
        for nm, r in hv.results.items():
            val = float(r.value) if math.isfinite(r.value) else None
            cell = HolographicCell(
                j_agent=nm,
                tau=str(hv.tau_strategy),
                c_cohort=str(c_cohort),
                a_control=str(a_control),
                f_target=str(f_target),
                r_realization=str(r_realization),
                m_null_model=str(m_null_model),
                o_order=str(o_order),
                z_norm=str(z_norm),
                w_window=str(w_window),
                value=val,
                status=r.status,
                provenance_hash=prov,
                effective_params={
                    "series_hash": s_hash,
                    "seed": eff_seed,
                    "tau_used": int(hv.tau_used),
                    "n_points": int(hv.n_points),
                    "p_vs_null": r.p_vs_null,
                    "p_vs_null_sym": r.p_vs_null_sym,
                    "p_maxT_by_agent": p_maxt_map.get(nm),
                },
            )
            self.set_cell(cell, allow_overwrite=allow_overwrite)
            added += 1
            if include_surrogates:
                if r.surrogate_statuses is not None and r.surrogate_all_values is not None:
                    for s_idx, (s_st, s_val) in enumerate(zip(r.surrogate_statuses, r.surrogate_all_values)):
                        s_prov = hashlib.sha256(f"{prov}|surr_{s_idx}".encode("utf-8")).hexdigest()
                        scell = HolographicCell(
                            j_agent=nm,
                            tau=str(hv.tau_strategy),
                            c_cohort=str(c_cohort),
                            a_control=str(a_control),
                            f_target=str(f_target),
                            r_realization=f"surr_{int(s_idx):04d}",
                            m_null_model=str(m_null_model),
                            o_order=str(o_order),
                            z_norm=str(z_norm),
                            w_window=str(w_window),
                            value=float(s_val) if (s_val is not None and math.isfinite(s_val)) else None,
                            status=str(s_st),
                            provenance_hash=s_prov,
                            effective_params={"series_hash": s_hash, "seed": eff_seed, "tau_used": int(hv.tau_used), "n_points": int(hv.n_points)},
                        )
                        self.set_cell(scell, allow_overwrite=allow_overwrite)
                        added += 1
                elif r.surrogate_values and r.surrogate_valid_indices:
                    for s_idx, s_val in zip(r.surrogate_valid_indices, r.surrogate_values):
                        s_prov = hashlib.sha256(f"{prov}|surr_{s_idx}".encode("utf-8")).hexdigest()
                        scell = HolographicCell(
                            j_agent=nm,
                            tau=str(hv.tau_strategy),
                            c_cohort=str(c_cohort),
                            a_control=str(a_control),
                            f_target=str(f_target),
                            r_realization=f"surr_{int(s_idx):04d}",
                            m_null_model=str(m_null_model),
                            o_order=str(o_order),
                            z_norm=str(z_norm),
                            w_window=str(w_window),
                            value=float(s_val) if math.isfinite(s_val) else None,
                            status="ok" if math.isfinite(s_val) else "error",
                            provenance_hash=s_prov,
                            effective_params={"series_hash": s_hash, "seed": eff_seed, "tau_used": int(hv.tau_used), "n_points": int(hv.n_points)},
                        )
                        self.set_cell(scell, allow_overwrite=allow_overwrite)
                        added += 1
        return added

    def to_agent_results_dataframe(self) -> pd.DataFrame:
        if not self._cells:
            return pd.DataFrame(columns=list(HOLOGRAPHIC_DIMENSIONS) + ["value", "status", "provenance_hash"])
        return pd.DataFrame([c.to_flat_dict() for c in self._cells.values()])

    def to_index_dataframe(self) -> pd.DataFrame:
        if not self._cells:
            return pd.DataFrame(columns=list(HOLOGRAPHIC_DIMENSIONS) + ["status", "provenance_hash"])
        rows = [
            {
                **{dim: c.key()[i] for i, dim in enumerate(HOLOGRAPHIC_DIMENSIONS)},
                "status": c.status,
                "provenance_hash": c.provenance_hash,
            }
            for c in self._cells.values()
        ]
        return pd.DataFrame(rows)

    def slice_matrix(
        self,
        row_dim: str = "r_realization",
        col_dim: str = "j_agent",
        exclude_realizations: Optional[Sequence[str]] = None,
        **filters: str,
    ) -> pd.DataFrame:
        """Strict non-ambiguous 2D projection of the sparse tensor.

        Raises ValueError if multiple cells share the same (row_dim, col_dim) coordinates
        after filtering (never silently collapses via aggfunc='first'). Missing cells stay NaN.
        """
        df = self.to_agent_results_dataframe()
        if df.empty:
            return pd.DataFrame()
        for k, v in filters.items():
            if k in df.columns:
                df = df[df[k] == str(v)]
        if exclude_realizations and "r_realization" in df.columns:
            excl = {str(x) for x in exclude_realizations}
            df = df[~df["r_realization"].isin(excl)]
        if df.empty:
            return pd.DataFrame()
        if df.duplicated([row_dim, col_dim]).any():
            raise ValueError(
                f"Ambiguous holographic projection on ({row_dim}, {col_dim}): "
                "multiple cells share identical projection coordinates; add explicit dimension filters."
            )
        return df.pivot(index=row_dim, columns=col_dim, values="value")

    def export_p2_tables(
        self,
        output_dir: Union[str, Path],
        extra_tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, Any]:
        """Export sparse holographic tensor and optional P2 tables to Parquet (or CSV fallback)."""
        outdir = Path(output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        engine = _parquet_engine_available()
        ext = "parquet" if engine is not None else "csv"
        out: Dict[str, Any] = {
            "status": "ok" if engine is not None else "parquet_engine_unavailable",
            "parquet_engine": engine,
            "format": ext,
        }

        def _write(df_t: pd.DataFrame, stem: str) -> Path:
            p = outdir / f"{stem}.{ext}"
            if engine is not None:
                df_t.to_parquet(p, index=False, engine=engine)
            else:
                df_t.to_csv(p, index=False)
            return p

        tables_written = ["holographic_index", "agent_results", "agent_contracts"]
        hist_df = self.to_cell_history_dataframe()
        if not hist_df.empty:
            tables_written.append("cell_history")
        if extra_tables:
            for tname, tdf in extra_tables.items():
                if isinstance(tdf, pd.DataFrame) and not tdf.empty:
                    tables_written.append(tname)

        manifest = {
            **self.metadata,
            "n_cells": self.n_cells,
            "n_overwrites": self.n_overwrites,
            "dimension_cardinalities": self.dimension_cardinalities(),
            "theoretical_cartesian_cardinality": self.theoretical_cartesian_cardinality(),
            "sparsity_ratio": self.sparsity_ratio(),
            "parquet_engine": engine,
            "tables": sorted(set(tables_written)),
        }
        p_man = outdir / "manifest.json"
        p_man.write_text(json.dumps(_strict_json(manifest), indent=2, allow_nan=False), encoding="utf-8")
        out["manifest"] = p_man
        out["holographic_index"] = _write(self.to_index_dataframe(), "holographic_index")
        out["agent_results"] = _write(self.to_agent_results_dataframe(), "agent_results")
        out["agent_contracts"] = _write(export_agent_contracts_dataframe(), "agent_contracts")
        if not hist_df.empty:
            out["cell_history"] = _write(hist_df, "cell_history")

        if extra_tables:
            for tname, tdf in extra_tables.items():
                if isinstance(tdf, pd.DataFrame) and not tdf.empty:
                    out[tname] = _write(tdf, tname)
        return out

    def to_cell_history_dataframe(self) -> pd.DataFrame:
        """Export all archived prior cell attempts (never lost on disk export)."""
        rows: List[Dict[str, Any]] = []
        for k, hist in self._cell_history.items():
            for attempt_idx, cell in enumerate(hist, start=1):
                d = cell.to_flat_dict()
                d["attempt_index"] = attempt_idx
                rows.append(d)
        if not rows:
            return pd.DataFrame(columns=["attempt_index"] + list(HOLOGRAPHIC_DIMENSIONS) + ["value", "status", "provenance_hash"])
        return pd.DataFrame(rows)


def _bh_by_adjust(p_values: Sequence[Optional[float]]) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Benjamini-Hochberg (BH) and Benjamini-Yekutieli (BY) step-up adjusted p-values."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    m = len(valid_idx)
    bh_out: List[Optional[float]] = [None] * len(p_values)
    by_out: List[Optional[float]] = [None] * len(p_values)
    if m == 0:
        return bh_out, by_out
    c_m = sum(1.0 / k for k in range(1, m + 1))
    order = sorted(valid_idx, key=lambda i: float(p_values[i]))  # type: ignore[arg-type]
    bh_run = 1.0
    by_run = 1.0
    for rank_rev in range(m, 0, -1):
        idx = order[rank_rev - 1]
        p = float(p_values[idx])  # type: ignore[arg-type]
        bh_val = min(1.0, p * m / float(rank_rev))
        by_val = min(1.0, p * m * c_m / float(rank_rev))
        bh_run = min(bh_run, bh_val)
        by_run = min(by_run, by_val)
        bh_out[idx] = float(bh_run)
        by_out[idx] = float(by_run)
    return bh_out, by_out


def compute_agent_interaction_matrix(
    tensor_or_df: Union[SparseHolographicTensor, pd.DataFrame],
    *,
    min_obs: int = 5,
    row_dim: str = "r_realization",
    filters: Optional[Dict[str, str]] = None,
    exclude_observed: bool = True,
) -> Dict[str, Any]:
    """v8.11.1: Calcule les 406 paires non orientées entre les 29 estimateurs avec étiquetage
    honnête (weak_monotonic_association), exclusion par défaut de 'observed' sur les tranches
    substituts, corrections multiples BH/BY, et identification des agents invariants IAAFT."""
    from scipy.stats import spearmanr, kendalltau

    orch = MultiAgentOrchestrator(max_workers=1)
    canonical_agents = sorted(orch.agents.keys())
    iaaft_inv_agents = {nm for nm, ag in orch.agents.items() if ag.contract.iaaft_invariant_marginal}
    flt = dict(filters or {})
    is_iaaft_slice = str(flt.get("m_null_model", "")).lower().startswith("iaaft")

    if isinstance(tensor_or_df, SparseHolographicTensor):
        excl = ["observed"] if (exclude_observed and row_dim == "r_realization") else None
        mat = tensor_or_df.slice_matrix(row_dim=row_dim, col_dim="j_agent", exclude_realizations=excl, **flt)
    else:
        mat = tensor_or_df.copy()
        if exclude_observed and "observed" in mat.index and len(mat.index) > 1:
            mat = mat.drop(index=["observed"], errors="ignore")

    pairs: List[Dict[str, Any]] = []
    counts = {
        "redundant_positive": 0,
        "redundant_negative": 0,
        "moderate_coupled": 0,
        "weak_monotonic_association": 0,
        "unclassified": 0,
    }
    n_comp = 0
    for i in range(len(canonical_agents)):
        a_i = canonical_agents[i]
        for j in range(i + 1, len(canonical_agents)):
            a_j = canonical_agents[j]
            involves_iaaft_inv = (a_i in iaaft_inv_agents) or (a_j in iaaft_inv_agents)
            if a_i not in mat.columns or a_j not in mat.columns:
                pairs.append({
                    "agent_a": a_i,
                    "agent_b": a_j,
                    "n_common_finite": 0,
                    "spearman_rho": None,
                    "spearman_p": None,
                    "kendall_tau": None,
                    "kendall_p": None,
                    "status": "not_present",
                    "relationship_class": "unclassified",
                })
                counts["unclassified"] += 1
                continue
            va = pd.to_numeric(mat[a_i], errors="coerce").to_numpy(dtype=float)
            vb = pd.to_numeric(mat[a_j], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(va) & np.isfinite(vb)
            n_ok = int(ok.sum())
            if n_ok < int(min_obs):
                pairs.append({
                    "agent_a": a_i,
                    "agent_b": a_j,
                    "n_common_finite": n_ok,
                    "spearman_rho": None,
                    "spearman_p": None,
                    "kendall_tau": None,
                    "kendall_p": None,
                    "status": "insufficient_data",
                    "relationship_class": "unclassified",
                })
                counts["unclassified"] += 1
                continue
            xa, xb = va[ok], vb[ok]
            if float(np.std(xa)) <= 1e-12 or float(np.std(xb)) <= 1e-12:
                st_c = "iaaft_invariant_marginal" if (is_iaaft_slice and involves_iaaft_inv) else "constant"
                pairs.append({
                    "agent_a": a_i,
                    "agent_b": a_j,
                    "n_common_finite": n_ok,
                    "spearman_rho": None,
                    "spearman_p": None,
                    "kendall_tau": None,
                    "kendall_p": None,
                    "status": st_c,
                    "relationship_class": "unclassified",
                })
                counts["unclassified"] += 1
                continue
            rho, p_sp = spearmanr(xa, xb)
            ktau, p_kt = kendalltau(xa, xb)
            rho_f = float(rho) if math.isfinite(rho) else None
            ktau_f = float(ktau) if math.isfinite(ktau) else None
            if rho_f is None:
                rel = "unclassified"
                st = "error"
            else:
                st = "ok"
                n_comp += 1
                if abs(rho_f) >= 0.85:
                    rel = "redundant_positive" if rho_f > 0 else "redundant_negative"
                elif abs(rho_f) >= 0.40:
                    rel = "moderate_coupled"
                else:
                    rel = "weak_monotonic_association"
            counts[rel] += 1
            pairs.append({
                "agent_a": a_i,
                "agent_b": a_j,
                "n_common_finite": n_ok,
                "spearman_rho": rho_f,
                "spearman_p": float(p_sp) if math.isfinite(p_sp) else None,
                "kendall_tau": ktau_f,
                "kendall_p": float(p_kt) if math.isfinite(p_kt) else None,
                "status": st,
                "relationship_class": rel,
            })

    bh_p, by_p = _bh_by_adjust([p["spearman_p"] for p in pairs])
    for idx_p, p_row in enumerate(pairs):
        p_row["spearman_p_bh"] = bh_p[idx_p]
        p_row["spearman_p_by"] = by_p[idx_p]

    return {
        "n_agents": len(canonical_agents),
        "n_pairs_total": len(pairs),
        "n_pairs_computable": n_comp,
        "agents_iaaft_invariant_marginal": sorted(iaaft_inv_agents),
        "summary_counts": counts,
        "pairs": pairs,
        "dataframe": pd.DataFrame(pairs),
    }


def compute_inter_agent_reorganization(
    pre_inter: Dict[str, Any],
    post_inter: Dict[str, Any],
) -> Dict[str, Any]:
    """v8.11.1 Bloc D: Calcule la réorganisation inter-agents Delta_rho_ij = rho_post - rho_pre
    sur les 406 paires sans supprimer les paires non calculables."""
    pre_map = {(p["agent_a"], p["agent_b"]): p for p in pre_inter.get("pairs", [])}
    post_map = {(p["agent_a"], p["agent_b"]): p for p in post_inter.get("pairs", [])}
    all_keys = sorted(set(pre_map.keys()) | set(post_map.keys()))
    rows: List[Dict[str, Any]] = []
    n_comp = 0
    for k in all_keys:
        pr = pre_map.get(k, {})
        po = post_map.get(k, {})
        r_pre = pr.get("spearman_rho")
        r_post = po.get("spearman_rho")
        if r_pre is not None and r_post is not None and math.isfinite(r_pre) and math.isfinite(r_post):
            delta = float(r_post - r_pre)
            st = "ok"
            n_comp += 1
        else:
            delta = None
            st = "insufficient_or_constant"
        rows.append({
            "agent_a": k[0],
            "agent_b": k[1],
            "rho_pre": r_pre,
            "rho_post": r_post,
            "delta_rho_post_minus_pre": delta,
            "abs_delta_rho": abs(delta) if delta is not None else None,
            "status": st,
        })
    return {
        "n_pairs_total": len(rows),
        "n_pairs_computable": n_comp,
        "pairs": rows,
        "dataframe": pd.DataFrame(rows),
    }


def build_holographic_tensor_for_series(
    series: Sequence[float],
    *,
    control_name: str = "__index__",
    target_name: str = "target",
    series_original: Optional[Sequence[float]] = None,
    split_idx: Optional[int] = None,
    tau_strategies: Sequence[str] = ("fixed",),
    normalizations: Sequence[str] = ("raw", "zscore"),
    n_surrogates: int = 0,
    surrogate_mode: str = "iaaft",
    seed: int = 42,
    include_surrogates_in_tensor: bool = False,
    n_mc_paths: int = 0,
    sliding_windows: Optional[Sequence[int]] = None,
    include_noise_diagnostics: bool = False,
) -> Tuple[SparseHolographicTensor, Dict[str, pd.DataFrame]]:
    """v8.11.1: Alimentation intégrale du SparseHolographicTensor (cohortes, ordres, normalisations,
    retards, substituts incluant échecs, réalisations Monte-Carlo, fenêtres glissantes et 4 tests de bruit)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    x_hash = canonical_ordered_hash(x)
    tensor = SparseHolographicTensor(
        metadata={
            "control_name": control_name,
            "target_name": target_name,
            "n_points": n,
            "ordered_hash": x_hash,
            "seed": int(seed),
        }
    )

    cohorts: List[Tuple[str, np.ndarray]] = [("full", x)]
    if split_idx is not None and 20 <= int(split_idx) <= n - 20:
        si = int(split_idx)
        cohorts.append(("pre", x[:si]))
        cohorts.append(("post", x[si:]))

    o_label = "control_sorted_order" if series_original is not None else "analyzed"
    for ts in tau_strategies:
        for cname, c_arr in cohorts:
            zc = zscore_by_cohort(c_arr)["z"]
            norm_views: Dict[str, np.ndarray] = {"raw": c_arr, "zscore": zc}
            for zname in normalizations:
                if zname not in norm_views:
                    continue
                arr_v = norm_views[zname]
                n_s_eff = int(n_surrogates) if (cname == "full" and zname == "raw") else 0
                hv = orch.analyze(
                    arr_v,
                    n_surrogates=n_s_eff,
                    surrogate_mode=surrogate_mode,
                    seed=seed,
                    tau_strategy=ts,
                )
                tensor.ingest_holographic_vector(
                    hv,
                    c_cohort=cname,
                    a_control=control_name,
                    f_target=target_name,
                    r_realization="observed",
                    m_null_model=surrogate_mode if n_s_eff > 0 else "none",
                    o_order=o_label,
                    z_norm=zname,
                    w_window="full",
                    series_hash=canonical_ordered_hash(arr_v),
                    seed=seed,
                    include_surrogates=bool(include_surrogates_in_tensor and n_s_eff > 0),
                )
        if series_original is not None:
            orig_arr = np.asarray(series_original, dtype=np.float64).ravel()
            hv_o = orch.analyze(orig_arr, n_surrogates=0, tau_strategy=ts)
            tensor.ingest_holographic_vector(
                hv_o,
                c_cohort="full",
                a_control=control_name,
                f_target=target_name,
                r_realization="observed",
                m_null_model="none",
                o_order="original_order",
                z_norm="raw",
                w_window="full",
                series_hash=canonical_ordered_hash(orig_arr),
                seed=seed,
            )

    extra_tables: Dict[str, pd.DataFrame] = {}

    # Optional Monte-Carlo realizations ingested symmetrically across all tau_strategies
    if int(n_mc_paths) > 0:
        mc_rows = []
        for ts in tau_strategies:
            mc_res = monte_carlo_29_agents_integral(x, n_paths=int(n_mc_paths), seed=seed, tau_strategy=str(ts))
            if mc_res.get("status") == "ok":
                a_names = mc_res["agent_names"]
                v_mat = mc_res["values_matrix"]
                s_mat = mc_res["status_matrix"]
                for k_path, rec_k in enumerate(mc_res["records"]):
                    p_seed = rec_k["seed"]
                    p_tau = rec_k["tau_used"]
                    for j_idx, an in enumerate(a_names):
                        val_kj = v_mat[k_path][j_idx]
                        val_clean = float(val_kj) if (val_kj is not None and math.isfinite(float(val_kj))) else None
                        st_kj = s_mat[k_path][j_idx]
                        c_prov = hashlib.sha256(f"{VERSION}|{_code_sha256()}|{x_hash}|{ts}|mc_{k_path}|{p_seed}|{an}".encode("utf-8")).hexdigest()
                        tensor.set_cell(
                            HolographicCell(
                                j_agent=an,
                                tau=str(ts),
                                c_cohort="full",
                                a_control=control_name,
                                f_target=target_name,
                                r_realization=f"mc_{k_path:04d}",
                                m_null_model="monte_carlo_perturbation",
                                o_order=o_label,
                                z_norm="raw",
                                w_window="full",
                                value=val_clean,
                                status=st_kj,
                                provenance_hash=c_prov,
                                effective_params={"series_hash": x_hash, "seed": p_seed, "tau_used": p_tau, "n_points": n},
                            )
                        )
                        mc_rows.append({"tau": str(ts), "path_index": k_path, "seed": p_seed, "agent": an, "value": val_clean, "status": st_kj})
        if mc_rows:
            extra_tables["monte_carlo_paths"] = pd.DataFrame(mc_rows)

    # Optional sliding windows ingested symmetrically across all tau_strategies
    if sliding_windows:
        for ts in tau_strategies:
            for w_len in sliding_windows:
                wl = int(w_len)
                if wl < 25 or wl >= n:
                    continue
                step_w = max(1, wl // 2)
                for pos in range(0, n - wl + 1, step_w):
                    seg_w = x[pos : pos + wl]
                    hv_w = orch.analyze(seg_w, n_surrogates=0, tau_strategy=str(ts))
                    tensor.ingest_holographic_vector(
                        hv_w,
                        c_cohort="full",
                        a_control=control_name,
                        f_target=target_name,
                        r_realization="observed",
                        m_null_model="none",
                        o_order=o_label,
                        z_norm="raw",
                        w_window=f"win_{wl}_pos_{pos:04d}",
                        series_hash=canonical_ordered_hash(seg_w),
                        seed=seed,
                    )

    # Optional 4 original noise tests across all 29 estimator trajectories
    if include_noise_diagnostics:
        nt_res = apply_four_noise_tests_per_estimator(x, window=max(30, min(80, n // 3)), step=max(2, n // 30), seed=seed)
        if nt_res.get("status") == "ok":
            nd_rows = []
            for an, info in nt_res["per_estimator"].items():
                tests_d = info.get("tests") or {}
                nd_rows.append({
                    "agent": an,
                    "status": info.get("status"),
                    "n_points": info.get("diagnostics", {}).get("n_points"),
                    "n_finite": info.get("diagnostics", {}).get("n_finite"),
                    "step1_q5_p": (tests_d.get("step1_white_noise_q5") or {}).get("p_value"),
                    "step2_vol_ratio": (tests_d.get("step2_local_volatility") or {}).get("ratio"),
                    "step3_hurst": (tests_d.get("step3_hurst_drift") or {}).get("hurst_rs"),
                    "step4_fft_entropy": (tests_d.get("step4_fft_spectral") or {}).get("spectral_entropy"),
                })
            extra_tables["noise_diagnostics"] = pd.DataFrame(nd_rows)

    if include_surrogates_in_tensor and n_surrogates >= 5:
        inter = compute_agent_interaction_matrix(
            tensor,
            min_obs=5,
            row_dim="r_realization",
            filters={
                "c_cohort": "full",
                "z_norm": "raw",
                "tau": str(tau_strategies[0]),
                "o_order": o_label,
                "m_null_model": surrogate_mode,
                "w_window": "full",
            },
            exclude_observed=True,
        )
        extra_tables["agent_interactions"] = inter["dataframe"]

    return tensor, extra_tables


# ==============================================================================
# MODULE 20 (v8.11.3): 29-AGENT SENSITIVITY MAP & CALIBRATED S_REORG TEST
# ==============================================================================


def export_agent_contracts_dataframe() -> pd.DataFrame:
    """Return full contract metadata for all 29 canonical agents (P2 agent_contracts table)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    rows = []
    for nm in sorted(orch.agents.keys()):
        c = orch.agents[nm].contract
        rows.append({
            "agent": c.name,
            "tlog_class": c.tlog_class.value,
            "is_dimension": bool(c.is_dimension),
            "min_points": int(c.min_points),
            "embedding_dim": int(c.embedding_dim),
            "bound_low": float(c.bounds[0]),
            "bound_high": float(c.bounds[1]),
            "complexity_hint": c.complexity_hint,
            "iaaft_calibratable": bool(c.iaaft_calibratable),
            "iaaft_invariant_marginal": bool(c.iaaft_invariant_marginal),
            "iaaft_boundary_sensitive": bool(c.iaaft_boundary_sensitive),
            "notes": c.notes,
        })
    return pd.DataFrame(rows)


def _phase_randomize(series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """FT phase randomization preserving power spectrum while Gaussianizing marginal distribution."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    spec = np.fft.rfft(x - float(np.mean(x)))
    amp = np.abs(spec)
    phases = rng.uniform(0.0, 2.0 * math.pi, len(spec))
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    return float(np.mean(x)) + np.fft.irfft(amp * np.exp(1j * phases), n=n)


def map_29_agent_sensitivities(
    series: Sequence[float],
    *,
    seed: int = 42,
    tau_strategy: str = "fixed",
    n_reps: int = 3,
    snr_db_levels: Sequence[float] = (30.0, 20.0, 10.0),
) -> Dict[str, Any]:
    """v8.11.3 Bloc A: Cartographie empirique des 29 estimateurs face à des transformations
    contrôlées (monotone stricte sans plateau z + 0.25*z^3, multi-SNR, répétitions individuelles
    conservées et abs_rel_delta protégé près de zéro)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n = len(x)
    sd = max(float(np.std(x)), 1e-12)
    mu = float(np.mean(x))
    z_norm = (x - mu) / sd
    hv_base = orch.analyze(x, n_surrogates=0, tau_strategy=tau_strategy, seed=seed)

    reps = max(1, int(n_reps))
    transforms: Dict[str, List[Tuple[int, np.ndarray]]] = {}

    def _rep_rng(t_salt: int, r_idx: int) -> Tuple[int, np.random.Generator]:
        s = int(np.random.SeedSequence([int(seed), t_salt, r_idx]).generate_state(1)[0])
        return s, np.random.default_rng(s)

    transforms["random_permutation"] = [(s, rg.permutation(x)) for r_i in range(reps) for s, rg in [_rep_rng(1, r_i)]]
    transforms["iaaft"] = [(s, generate_surrogate(x, mode="iaaft", rng=rg)) for r_i in range(reps) for s, rg in [_rep_rng(2, r_i)]]
    transforms["phase_randomization"] = [(s, _phase_randomize(x, rg)) for r_i in range(reps) for s, rg in [_rep_rng(3, r_i)]]
    transforms["block_permutation"] = [(s, _block_permute(x, max(4, n // 15), rg)) for r_i in range(reps) for s, rg in [_rep_rng(4, r_i)]]
    transforms["affine_scale"] = [(int(seed), 3.5 * x + 10.0)]
    # Strictly monotone nonlinear transform everywhere on R (zero clip plateaus, zero ties)
    transforms["monotone_transform"] = [(int(seed), z_norm + 0.25 * (z_norm ** 3))]
    for snr_idx, snr_db in enumerate(snr_db_levels):
        sigma_n = sd * (10.0 ** (-float(snr_db) / 20.0))
        t_lbl = f"additive_noise_{int(round(snr_db))}db"
        transforms[t_lbl] = [
            (s, x + rg.normal(0.0, sigma_n, n))
            for r_i in range(reps)
            for s, rg in [_rep_rng(10 + snr_idx, r_i)]
        ]
    transforms["time_reversal"] = [(int(seed), x[::-1].copy())]

    rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    for t_name, sig_pairs in transforms.items():
        hvs = [(r_seed, orch.analyze(s, n_surrogates=0, tau_strategy=tau_strategy, seed=r_seed)) for r_seed, s in sig_pairs]
        for r_idx, (r_seed, hv_r) in enumerate(hvs):
            for nm in sorted(orch.agents.keys()):
                rr = hv_r.results[nm]
                rep_rows.append({
                    "agent": nm,
                    "transformation": t_name,
                    "rep_index": r_idx,
                    "rep_seed": r_seed,
                    "tau_used": int(hv_r.tau_used),
                    "value": float(rr.value) if math.isfinite(rr.value) else None,
                    "status": rr.status,
                })
        for nm in sorted(orch.agents.keys()):
            base_r = hv_base.results[nm]
            base_v = float(base_r.value) if math.isfinite(base_r.value) else None
            t_vals = [float(h.results[nm].value) for _, h in hvs if math.isfinite(h.results[nm].value)]
            if base_v is not None and t_vals:
                t_mean = float(np.mean(t_vals))
                t_std = float(np.std(t_vals, ddof=1)) if len(t_vals) > 1 else 0.0
                delta = t_mean - base_v
                abs_delta = abs(delta)
                rel = (abs_delta / abs(base_v)) if abs(base_v) >= 1e-3 else None
                st = "ok"
            else:
                t_mean = None
                t_std = None
                delta = None
                abs_delta = None
                rel = None
                st = "insufficient_or_nonfinite"
            rows.append({
                "agent": nm,
                "transformation": t_name,
                "baseline_value": base_v,
                "transformed_mean": t_mean,
                "transformed_std": t_std,
                "delta_mean": delta,
                "abs_delta": abs_delta,
                "abs_rel_delta": rel,
                "n_reps_valid": len(t_vals),
                "status": st,
            })

    return {
        "n_points": n,
        "tau_strategy": tau_strategy,
        "n_transformations": len(transforms),
        "n_agents": len(orch.agents),
        "rows": rows,
        "dataframe": pd.DataFrame(rows),
        "repetitions": rep_rows,
        "repetitions_df": pd.DataFrame(rep_rows),
    }


def generate_reorg_benchmark_signals(n: int = 300, seed: int = 42) -> Dict[str, Tuple[np.ndarray, int, str]]:
    """v8.11.3 Bloc C: Banc synthétique H0 (stationnaire), H1 (changement marginal), H2 (moments
    appariés), H2a (même multi-ensemble exact permuté), H2b (même marginale + spectre via IAAFT)."""
    rng = np.random.default_rng(seed)
    mid = n // 2
    tot = n + 200
    ar = np.zeros(tot, dtype=np.float64)
    for i in range(1, tot):
        ar[i] = 0.80 * ar[i - 1] + rng.normal(0.0, 0.4)
    h0 = ar[200:]
    h1 = h0.copy()
    h1[mid:] = 2.0 * h1[mid:] + 3.0

    # H2: matched mean=0 and std=1 (sine -> Gaussian white noise)
    t_pre = np.linspace(0.0, 12.0 * math.pi, mid)
    pre_s = np.sin(t_pre)
    pre_s = (pre_s - float(np.mean(pre_s))) / max(float(np.std(pre_s)), 1e-9)
    post_s = rng.normal(0.0, 1.0, n - mid)
    post_s = (post_s - float(np.mean(post_s))) / max(float(np.std(post_s)), 1e-9)
    h2 = np.concatenate([pre_s, post_s])

    # H2a: EXACT same multiset of values (structured AR(1) -> random permutation of itself)
    pre_a = h0[:mid].copy()
    post_a = rng.permutation(pre_a)
    if n - mid > mid:
        post_a = np.concatenate([post_a, pre_a[: (n - mid) - mid]])
    h2a = np.concatenate([pre_a, post_a[: n - mid]])

    # H2b: EXACT same marginal + matched spectrum via IAAFT (Lorenz63 -> IAAFT surrogate of itself)
    pre_b = _generate_benchmark_systems(mid, seed=seed + 31)["lorenz63"][0]
    post_b = generate_surrogate(pre_b, mode="iaaft", rng=rng)
    if n - mid > mid:
        post_b = np.concatenate([post_b, pre_b[: (n - mid) - mid]])
    h2b = np.concatenate([pre_b, post_b[: n - mid]])

    return {
        "H0_stationary_ar1": (h0, mid, "stationary_null"),
        "H1_marginal_shift": (h1, mid, "marginal_change_only"),
        "H2_dynamic_reorg_same_marginal": (h2, mid, "dynamic_reorganization_matched_moments"),
        "H2a_exact_same_values_permuted": (h2a, mid, "exact_identical_marginal_permuted_order"),
        "H2b_same_marginal_iaaft": (h2b, mid, "exact_identical_marginal_iaaft_phase"),
    }


def _sliding_window_agent_df(
    seg: np.ndarray,
    orch: MultiAgentOrchestrator,
    window_len: int,
    n_windows: int,
    tau_strategy: str,
) -> pd.DataFrame:
    m = len(seg)
    wl = max(30, min(int(window_len), m - 2))
    if m <= wl:
        return pd.DataFrame()
    starts = np.unique(np.linspace(0, m - wl, max(3, int(n_windows)), dtype=int))
    rows = []
    for st in starts:
        hv = orch.analyze(seg[st : st + wl], n_surrogates=0, tau_strategy=tau_strategy)
        rows.append({nm: (float(r.value) if math.isfinite(r.value) else np.nan) for nm, r in hv.results.items()})
    return pd.DataFrame(rows)


def test_collective_reorganization_s_reorg(
    series: Sequence[float],
    split_idx: int,
    *,
    n_surrogates: int = 99,
    alpha: float = 0.03,
    n_windows_per_side: int = 10,
    window_len: Optional[int] = None,
    seed: int = 42,
    tau_strategy: str = "fixed",
    surrogate_mode: str = "iaaft",
    include_noise_tests: bool = False,
) -> Dict[str, Any]:
    """v8.11.3 Bloc D: Statistique collective S_reorg avec double support (adaptatif et commun
    symétrique), statut explicite de résolution nulle, et 4 tests de bruit optionnels sur trajectoires."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    si = int(split_idx)
    if si < 50 or si > n - 50:
        return {"status": "invalid_split", "split_idx": si, "S_reorg_observed": None, "p_value": None}

    wl = int(window_len) if window_len is not None else max(35, min(80, min(si, n - si) // 2))

    def _compute_reorg_map(arr: np.ndarray) -> Tuple[Dict[Tuple[str, str], float], Dict[str, Any], pd.DataFrame, pd.DataFrame]:
        df_pre = _sliding_window_agent_df(arr[:si], orch, wl, n_windows_per_side, tau_strategy)
        df_post = _sliding_window_agent_df(arr[si:], orch, wl, n_windows_per_side, tau_strategy)
        inter_pre = compute_agent_interaction_matrix(df_pre, min_obs=5, exclude_observed=False)
        inter_post = compute_agent_interaction_matrix(df_post, min_obs=5, exclude_observed=False)
        reorg = compute_inter_agent_reorganization(inter_pre, inter_post)
        d_map: Dict[Tuple[str, str], float] = {
            (p["agent_a"], p["agent_b"]): float(p["delta_rho_post_minus_pre"])
            for p in reorg["pairs"]
            if p["status"] == "ok" and p["delta_rho_post_minus_pre"] is not None
        }
        return d_map, reorg, df_pre, df_post

    obs_map, reorg_obs, df_pre_obs, df_post_obs = _compute_reorg_map(x)
    s_obs_adapt = float(np.mean(np.square(list(obs_map.values())))) if obs_map else None

    rng = np.random.default_rng(seed)
    null_maps: List[Dict[Tuple[str, str], float]] = []
    null_s_adapt: List[float] = []
    null_n_pairs: List[int] = []
    for _ in range(int(n_surrogates)):
        surr = generate_surrogate(x, mode=surrogate_mode, rng=rng)
        sm, _, _, _ = _compute_reorg_map(surr)
        if sm:
            null_maps.append(sm)
            null_s_adapt.append(float(np.mean(np.square(list(sm.values())))))
            null_n_pairs.append(len(sm))

    # Symmetric common pair support across observation + all valid surrogates
    common_pairs: List[Tuple[str, str]] = []
    if obs_map and null_maps:
        common_set = set(obs_map.keys())
        for sm in null_maps:
            common_set &= set(sm.keys())
        common_pairs = sorted(common_set)

    s_obs_common: Optional[float] = None
    null_s_common: List[float] = []
    p_val_common: Optional[float] = None
    if common_pairs:
        s_obs_common = float(np.mean([obs_map[k] ** 2 for k in common_pairs]))
        null_s_common = [float(np.mean([sm[k] ** 2 for k in common_pairs])) for sm in null_maps]
        arr_nc = np.asarray(null_s_common, dtype=np.float64)
        p_val_common = float((1.0 + np.sum(arr_nc >= s_obs_common)) / (len(arr_nc) + 1.0))

    p_val_adapt: Optional[float] = None
    n_mu = n_sd = n_q95 = None
    if s_obs_adapt is not None and null_s_adapt:
        arr_na = np.asarray(null_s_adapt, dtype=np.float64)
        p_val_adapt = float((1.0 + np.sum(arr_na >= s_obs_adapt)) / (len(arr_na) + 1.0))
        ref_arr = np.asarray(null_s_common, dtype=np.float64) if null_s_common else arr_na
        n_mu = float(np.mean(ref_arr))
        n_sd = float(np.std(ref_arr, ddof=1)) if len(ref_arr) > 1 else float("nan")
        n_q95 = float(np.percentile(ref_arr, 95))

    p_min_eff = (1.0 / float(len(null_s_adapt) + 1)) if null_s_adapt else None
    if s_obs_adapt is None:
        status = "insufficient_pairs"
    elif not null_s_adapt:
        status = "no_valid_surrogates"
    elif p_min_eff is not None and p_min_eff > float(alpha) + 1e-12:
        status = "insufficient_null_resolution"
    else:
        status = "ok"

    noise_tests_out: Optional[Dict[str, Any]] = None
    if include_noise_tests:
        noise_tests_out = {"pre": {}, "post": {}}
        for nm in sorted(orch.agents.keys()):
            if nm in df_pre_obs.columns:
                noise_tests_out["pre"][nm] = _four_noise_tests(df_pre_obs[nm].to_numpy(dtype=float), seed=seed)
            if nm in df_post_obs.columns:
                noise_tests_out["post"][nm] = _four_noise_tests(df_post_obs[nm].to_numpy(dtype=float), seed=seed + 1)

    return {
        "status": status,
        "split_idx": si,
        "window_len": wl,
        "alpha": float(alpha),
        "surrogate_mode": surrogate_mode,
        "n_surrogates_requested": int(n_surrogates),
        "n_surrogates_valid": len(null_s_adapt),
        "p_min_effective": p_min_eff,
        "S_reorg_observed": s_obs_adapt,
        "S_reorg_adaptive_support": s_obs_adapt,
        "S_reorg_common_support": s_obs_common,
        "n_pairs_observed": len(obs_map),
        "n_pairs_common": len(common_pairs),
        "p_value": p_val_common if p_val_common is not None else p_val_adapt,
        "p_value_adaptive": p_val_adapt,
        "p_value_common": p_val_common,
        "null_mean": n_mu,
        "null_std": n_sd,
        "null_q95": n_q95,
        "null_S_reorg": null_s_adapt,
        "null_S_reorg_common": null_s_common,
        "null_n_pairs": null_n_pairs,
        "noise_tests_pre_post": noise_tests_out,
        "reorganization_pairs_df": reorg_obs["dataframe"],
    }

if __name__ == "__main__":
    main()