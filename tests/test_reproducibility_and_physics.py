"""Automated Scientific Reproducibility, Physics & Combinatorial Integrity Test Suite."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.config import (
    AUDIT_DIR,
    CANONICAL_MONOLITH,
    DATA_PROCESSED_DIR,
    ONSAGER_TC_2D_ISING,
    PFEUTY_GC_1D_TFIM,
    RESULTS_DIR,
    SYSTEM_ORDER,
    SYSTEM_SPECS,
    TABLES_DIR,
    build_ablation_subsets,
)
from tlogv_study.monolith_bridge import load_monolith, sha256_file, validate_monolith_contract
from tlogv_study.rotation_ablation import deterministic_seed, tg4_levina_bickel_kdtree


def test_upstream_monolith_present_and_loadable():
    assert CANONICAL_MONOLITH.exists()
    ulog = load_monolith()
    assert len(ulog.build_29_estimator_agents()) == 29


def test_ablation_combinatorial_schedule():
    for sid, spec in SYSTEM_SPECS.items():
        assert len(spec.standard_fluxes) == 5, sid
        assert len(spec.uncommon_fluxes) == 3, sid
        assert len(spec.all_fluxes) == 8, sid
        subsets = build_ablation_subsets(spec)
        # 1 FULL + 1 STD_BASELINE + 3 ADD_u + 8 REMOVE_f = 13 subsets
        assert len(subsets) == 13


def test_deterministic_seed_stability():
    s1 = deterministic_seed(42, "ising_classical_L64", "FULL", "temperature", "magnetization")
    s2 = deterministic_seed(42, "ising_classical_L64", "FULL", "temperature", "magnetization")
    s3 = deterministic_seed(42, "ising_classical_L64", "FULL", "magnetization", "temperature")
    assert s1 == s2
    assert s1 != s3


def test_kdtree_levina_bickel_exact_equivalence():
    ulog = load_monolith()
    rng = np.random.default_rng(123)
    for n in (30, 80, 160):
        x = rng.normal(0.0, 1.0, n)
        v_mono = float(ulog._tg_levina_bickel_dim(x, m=3, tau=1, k=2))
        v_fast = tg4_levina_bickel_kdtree(x, m=3, tau=1, k=2)
        assert abs(v_mono - v_fast) < 1e-12


def test_all_13_datasets_finite_and_exact_schema():
    manifest_path = DATA_PROCESSED_DIR / "data_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(SYSTEM_ORDER) == 13
    for sid in SYSTEM_ORDER:
        spec = SYSTEM_SPECS[sid]
        csv_path = DATA_PROCESSED_DIR / f"{sid}.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert list(df.columns) == list(spec.all_fluxes)
        assert np.all(np.isfinite(df.to_numpy(dtype=float)))
        assert sha256_file(csv_path) == manifest["systems"][sid]["csv_sha256"]


def test_ising_physics_laws():
    manifest = json.loads((DATA_PROCESSED_DIR / "data_manifest.json").read_text(encoding="utf-8"))
    # Classical 2D Ising L=64: susceptibility and Cv peaks close to Onsager Tc
    aud64 = manifest["systems"]["ising_classical_L64"]["audit"]
    assert abs(aud64["T_peak_susceptibility"] - ONSAGER_TC_2D_ISING) < 0.06
    assert abs(aud64["T_peak_heat_capacity"] - ONSAGER_TC_2D_ISING) < 0.06
    assert 0.50 <= aud64["binder_at_Tc"] <= 0.68

    # Quantum 1D TFIM N=12 & N=14: CFT central charge c=1/2 O(N^-4) internal consistency
    aud12 = manifest["systems"]["ising_quantum_N12"]["audit"]
    aud14 = manifest["systems"]["ising_quantum_N14"]["audit"]
    assert aud12["cft_abs_error"] < 1e-4
    assert aud14["cft_abs_error"] < aud12["cft_abs_error"] < 1e-4
    assert aud14["cft_abs_error"] < 1e-5
    assert aud14["hellmann_feynman_max_err"] < 1e-3
    assert abs(aud14["g_peak_fidelity_susceptibility"] - PFEUTY_GC_1D_TFIM) < 0.05


def test_packaging_and_v11_hardening_artifacts():
    for rel in ("pyproject.toml", "requirements.txt", "requirements.lock.txt", ".gitignore", ".flake8", ".github/workflows/ci.yml"):
        assert (ROOT / rel).exists(), f"Missing {rel}"
    h_path = AUDIT_DIR / "v11_hardening_summary.json"
    assert h_path.exists()
    h = json.loads(h_path.read_text(encoding="utf-8"))
    assert h["version"] == "1.1.0"
    assert len(h["pmaxt_dual_multiplicity"]["by_system"]) == len(SYSTEM_ORDER)
    assert len(h["wdbc_anti_selection_bias"]["random_draws"]) == 3
    assert h["multi_tie_consensus_B20"]["n_shuffles"] == 20


def test_zero_undeclared_dependencies_and_monolith_contract():
    ulog = load_monolith()
    validate_monolith_contract(ulog)
    allowed_third_party = {"matplotlib", "numpy", "pandas", "pytest", "scipy", "sklearn"}
    optional_guarded_engine = {"ripser", "threadpoolctl"}
    local_packages = {"tlogv_study", "universal_log", "scripts"}
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for folder in ("src", "scripts", "tests"):
        for p in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(p.read_text(encoding="utf-8"))
            file_imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        file_imports.add(a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    file_imports.add(node.module.split(".")[0])
            third_party = file_imports - stdlib - local_packages
            is_engine = "universal_log" in p.parts
            allowed = allowed_third_party | (optional_guarded_engine if is_engine else set())
            assert third_party <= allowed, f"Undeclared third-party imports in {p}: {third_party - allowed}"


def test_master_result_tables_and_audit_complete():
    df_a = pd.read_csv(TABLES_DIR / "master_layerA_rotation.csv")
    df_b = pd.read_csv(TABLES_DIR / "master_layerB_mv_ablation.csv")
    df_c = pd.read_csv(TABLES_DIR / "master_layerC_contextual_grammar.csv")
    df_rem = pd.read_csv(TABLES_DIR / "master_ablation_remove_transitions.csv")
    df_add_ctx = pd.read_csv(TABLES_DIR / "master_ablation_add_context_transitions.csv")
    df_add_unl = pd.read_csv(TABLES_DIR / "master_ablation_add_role_unlocks.csv")

    n_sys = len(SYSTEM_ORDER)
    assert len(df_a) == n_sys * 56
    assert len(df_b) == n_sys * 87
    assert len(df_c) == n_sys * 502
    assert len(df_rem) == n_sys * 336
    assert len(df_add_ctx) == n_sys * 80
    assert len(df_add_unl) == n_sys * 30

    # P3 column-rename invariance must hold at 100% across all Layer A runs
    assert bool(df_a["p3_rename_invariant"].all())

    # Audit & reproducibility manifest checks
    aud = json.loads((AUDIT_DIR / "scientific_audit_summary.json").read_text(encoding="utf-8"))
    assert aud["audit_math_and_determinism"]["kdtree_bit_equivalent_pass"] is True
    assert aud["audit_math_and_determinism"]["tg29_determinism_exact_pass"] is True
    assert (RESULTS_DIR / "reproducibility_manifest.json").exists()
