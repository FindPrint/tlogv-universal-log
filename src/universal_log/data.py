"""Data loading, validation, numeric guards, and synthetic demo generators."""

from __future__ import annotations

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

