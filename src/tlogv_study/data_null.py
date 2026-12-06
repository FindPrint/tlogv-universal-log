"""Negative-Control H0 Dataset: Pure i.i.d. Gaussian Fluxes along a Uniform Axis.

Used to empirically calibrate false-positive rates (FPR) of:
- UNIVERSAL_LOG Grade A/B threshold detection
- Contextual tension grammar NONLINEAR_STRUCTURE / TENSION_SPLIT calls
- Remove-One and Add-One ablation verdict churn under true H0.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import MASTER_SEED, NULL_STD, NULL_UNC


def build_null_gaussian_dataset(
    n_points: int = 80,
    seed: int = MASTER_SEED,
    seed_offset: int = 99991,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    eff_seed = int(seed) + int(seed_offset)
    rng = np.random.default_rng(eff_seed)
    data: Dict[str, np.ndarray] = {
        "std_axis_0": np.linspace(0.0, 1.0, int(n_points), dtype=np.float64),
    }
    for col in list(NULL_STD[1:]) + list(NULL_UNC):
        data[col] = rng.normal(0.0, 1.0, int(n_points)).astype(np.float64)
    df = pd.DataFrame(data)[list(NULL_STD) + list(NULL_UNC)]
    meta = {
        "source": f"Synthetic H0 negative control (1 uniform axis + 7 independent i.i.d. N(0,1) fluxes, n={n_points})",
        "n_points": int(n_points),
        "seed": eff_seed,
        "ground_truth": "H0_NULL_NO_THRESHOLD_NO_NONLINEAR_COUPLING",
    }
    return df, meta
