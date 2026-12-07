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

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

VERSION = "v8.13.0-universal-agents"
VERSION_MASTER = "v8.13.0-universal-agents-holographic-falsification"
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

