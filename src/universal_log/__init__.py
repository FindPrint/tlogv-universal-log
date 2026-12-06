"""UNIVERSAL_LOG v8.12.0 — Modular Domain-Agnostic Regime-Transition & Holographic Falsification Engine.

This package is the canonical modular source of truth for UNIVERSAL_LOG v8.12.0.
The synchronized standalone single-file monolith at the project root
(``Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py``) is deterministically
compiled from these exact modules via ``scripts/build_monolith.py``.
"""

from __future__ import annotations

from .agents import (
    AgentResult,
    EstimatorAgent,
    HolographicVector,
    MultiAgentOrchestrator,
    SharedSignalContext,
    TLogClass,
    build_29_estimator_agents,
    compute_maxT_global_pvalue,
    generate_surrogate,
)
from .benchmarks import audit_29_agents_fpr_and_power, run_ablation_benchmark
from .calibration import DeterministicAnalysisCache, validate_maxT_calibration
from .cli import describe_limits, main
from .config import MODE_PRESETS, VERSION, VERSION_MASTER, UniversalConfig
from .convergence import (
    apply_four_noise_tests_per_estimator,
    calibrate_pre_post_iaaft,
    export_results_parquet,
    monte_carlo_29_agents_integral,
    rotate_all_control_target_pairs,
    run_iaaft_convergence_matrix,
)
from .data import UniversalDataset, demo_dataset, generate_example_csv, load_universal_dataset
from .detection import (
    cascade_5_thresholds,
    detect_control_folding_risk,
    detect_multiple_thresholds,
    scan_multivariate_channels,
    scan_structural_channels,
    scan_threshold,
)
from .estimators import ESTIMATORS, apply_estimators
from .falsification import detect_multi_regime, falsification_suite, grade_evidence, walk_forward
from .holographic import SparseHolographicTensor, build_holographic_tensor_for_series
from .pipeline import DEFAULT_ROUTING_GATES, analyze
from .regression import run_regression_tests
from .roles import build_user_guidance, recommend_column_roles, scan_all_targets
from .sensitivity import (
    export_agent_contracts_dataframe,
    map_29_agent_sensitivities,
    test_collective_reorganization_s_reorg,
)
from .tension_grammar import (
    _tg_levina_bickel_dim,
    _tg_ridge_residual,
    _tg_stable_seed,
    run_contextual_tension_grammar,
)

__all__ = [
    "VERSION",
    "VERSION_MASTER",
    "MODE_PRESETS",
    "DEFAULT_ROUTING_GATES",
    "UniversalConfig",
    "UniversalDataset",
    "load_universal_dataset",
    "demo_dataset",
    "generate_example_csv",
    "TLogClass",
    "AgentResult",
    "EstimatorAgent",
    "SharedSignalContext",
    "HolographicVector",
    "MultiAgentOrchestrator",
    "build_29_estimator_agents",
    "compute_maxT_global_pvalue",
    "generate_surrogate",
    "scan_threshold",
    "scan_structural_channels",
    "scan_multivariate_channels",
    "detect_multiple_thresholds",
    "cascade_5_thresholds",
    "detect_control_folding_risk",
    "ESTIMATORS",
    "apply_estimators",
    "falsification_suite",
    "walk_forward",
    "grade_evidence",
    "detect_multi_regime",
    "analyze",
    "recommend_column_roles",
    "build_user_guidance",
    "scan_all_targets",
    "run_contextual_tension_grammar",
    "_tg_ridge_residual",
    "_tg_levina_bickel_dim",
    "_tg_stable_seed",
    "run_ablation_benchmark",
    "audit_29_agents_fpr_and_power",
    "run_iaaft_convergence_matrix",
    "apply_four_noise_tests_per_estimator",
    "monte_carlo_29_agents_integral",
    "calibrate_pre_post_iaaft",
    "rotate_all_control_target_pairs",
    "export_results_parquet",
    "DeterministicAnalysisCache",
    "validate_maxT_calibration",
    "SparseHolographicTensor",
    "build_holographic_tensor_for_series",
    "export_agent_contracts_dataframe",
    "map_29_agent_sensitivities",
    "test_collective_reorganization_s_reorg",
    "run_regression_tests",
    "describe_limits",
    "main",
]
