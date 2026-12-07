"""Verification suite for UNIVERSAL_LOG v8.12.0 modular package & synchronized root monolith.

Tests all 6 audit-proven upgrades, frozen v8.11.3 baseline integrity,
byte-for-byte bundler synchronization, and package-vs-monolith parity.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import universal_log

ROOT = Path(__file__).resolve().parents[1]
BUILD_MONOLITH_SCRIPT = ROOT / "scripts" / "build_monolith.py"
FROZEN_V8113 = ROOT / "Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py"
FROZEN_V8113_SHA256 = "6d1b7b6c0729aeec2e7b03f4dce81d74bbd1ba3830fae6926b921d66ca2271e6"


def _load_module_from_path(path: Path, mod_name: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_frozen_v8113_baseline_untouched() -> None:
    """Original v8.11.3 upstream monolith remains untouched for TLogV v1.1.0 audit reproducibility."""
    assert FROZEN_V8113.exists()
    sha = hashlib.sha256(FROZEN_V8113.read_bytes()).hexdigest()
    assert sha == FROZEN_V8113_SHA256


def test_root_monolith_synchronized_byte_for_byte() -> None:
    """Root v8.13.0 monolith matches deterministic compilation of src/universal_log/."""
    bm = _load_module_from_path(BUILD_MONOLITH_SCRIPT, "_build_monolith_test_mod")
    assert bm.OUTPUT_MONOLITH.exists()
    compiled_text, mod_hashes = bm.compile_monolith_text()
    assert len(mod_hashes) == 21
    existing_norm = bm.OUTPUT_MONOLITH.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert existing_norm == compiled_text


def test_package_vs_root_monolith_functional_parity(tmp_path: Path) -> None:
    """Modular universal_log package and standalone root v8.13.0 monolith give identical outputs."""
    bm = _load_module_from_path(BUILD_MONOLITH_SCRIPT, "_build_monolith_test_mod")
    mono = _load_module_from_path(bm.OUTPUT_MONOLITH, "_universal_log_v813_monolith_test")
    assert mono.VERSION == universal_log.VERSION == "v8.13.0-universal-agents"

    rng = np.random.default_rng(77)
    x = np.linspace(0.0, 10.0, 80)
    df = pd.DataFrame({
        "t": x,
        "y_step": np.where(x >= 5.0, 3.0, 0.0) + 0.25 * rng.normal(size=80),
        "y_osc": np.sin(2.5 * x) + 0.1 * rng.normal(size=80),
    })

    cfg_pkg = universal_log.UniversalConfig(mode="fast", seed=42, verbose=False)
    cfg_mono = mono.UniversalConfig(mode="fast", seed=42, verbose=False)
    r_pkg = universal_log.analyze(df, control="t", target="y_step", config=cfg_pkg, output_dir=tmp_path / "pkg")
    r_mono = mono.analyze(df, control="t", target="y_step", config=cfg_mono, output_dir=tmp_path / "mono")

    assert r_pkg["grade"]["grade"] == r_mono["grade"]["grade"]
    assert abs(r_pkg["scan"]["cohen_d"] - r_mono["scan"]["cohen_d"]) < 1e-12
    assert abs(r_pkg["scan"]["control_value"] - r_mono["scan"]["control_value"]) < 1e-12
    assert r_pkg["control_folding_diagnostic"]["risk_level"] == r_mono["control_folding_diagnostic"]["risk_level"]
    assert r_pkg["tie_order_diagnostic"]["tie_order_risk"] == r_mono["tie_order_diagnostic"]["tie_order_risk"]

    tg_pkg = universal_log.run_contextual_tension_grammar(df, control="t", seed=42, n_surrogates=33, tie_consensus_b=0)
    tg_mono = mono.run_contextual_tension_grammar(df, control="t", seed=42, n_surrogates=33, tie_consensus_b=0)
    assert len(tg_pkg["pair_rotations"]) == len(tg_mono["pair_rotations"]) == 6
    assert np.allclose(
        tg_pkg["pair_rotations"]["p_maxT_global"].to_numpy(dtype=float),
        tg_mono["pair_rotations"]["p_maxT_global"].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert np.allclose(
        tg_pkg["pair_rotations"]["q_bh_maxT"].to_numpy(dtype=float),
        tg_mono["pair_rotations"]["q_bh_maxT"].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_fix1_and_fix4_true_resorting_control_rotation_and_fdr() -> None:
    """Fix #1 & #4: True re-sorting across all K(K-1) pairs including control as target + BH-FDR."""
    rng = np.random.default_rng(101)
    t = np.linspace(0.0, 8.0, 64)
    df = pd.DataFrame({
        "ctrl": t,
        "f1": np.sin(3.0 * t) + 0.05 * rng.normal(size=64),
        "f2": rng.normal(size=64),
    })
    res = universal_log.run_contextual_tension_grammar(
        df, control="ctrl", seed=42, n_surrogates=33, tie_consensus_b=0
    )
    pr = res["pair_rotations"]
    assert len(pr) == 6
    assert "ctrl" in set(pr["target"])
    assert {"p_maxT_global", "q_bh_maxT", "confirmatory_verdict", "maxT_significant", "control_folding_risk"}.issubset(
        set(pr.columns)
    )
    # Ordering by ctrl vs ordering by random f2 must produce distinct residuals & p_maxT or ddiv for target f1
    row_ctrl = pr[(pr["control"] == "ctrl") & (pr["target"] == "f1")].iloc[0]
    row_f2 = pr[(pr["control"] == "f2") & (pr["target"] == "f1")].iloc[0]
    assert not math.isclose(float(row_ctrl["ddiv"]), float(row_f2["ddiv"]), rel_tol=1e-6, abs_tol=1e-6)


def test_fix2_deterministic_seeding_across_pythonhashseed() -> None:
    """Fix #2: _tg_stable_seed is 100% invariant to PYTHONHASHSEED."""
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "from universal_log import _tg_stable_seed; "
        "print(_tg_stable_seed(42, 'temperature', 'magnetization', 'FULL'))"
    )
    out1 = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONHASHSEED": "1"},
        text=True,
    ).strip()
    out2 = subprocess.check_output(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONHASHSEED": "99999"},
        text=True,
    ).strip()
    assert out1 == out2


def test_fix3_ckdtree_levina_bickel_matches_v8113_pdist_exact() -> None:
    """Fix #3: O(n log n) cKDTree _tg_levina_bickel_dim is bit-exact against v8.11.3 O(n^2) pdist."""
    v8113 = _load_module_from_path(FROZEN_V8113, "_universal_log_v8113_ref_test")
    rng = np.random.default_rng(2026)
    for n in (60, 250):
        x = np.sin(np.linspace(0.0, 15.0, n)) + 0.15 * rng.normal(size=n)
        d_old = v8113._tg_levina_bickel_dim(x, m=3, tau=1, k=2)
        d_new = universal_log._tg_levina_bickel_dim(x, m=3, tau=1, k=2)
        assert math.isfinite(d_old) and math.isfinite(d_new)
        assert abs(d_old - d_new) < 1e-12


def test_fix5_theorem2_branch_folding_and_L64_multivariate_recovery() -> None:
    """Fix #5: Theorem 2 folding detector + empirical-Bayes variance floor on Ising L=64."""
    ising64 = pd.read_csv(ROOT / "data" / "processed" / "ising_classical_L64.csv")
    tfim12 = pd.read_csv(ROOT / "data" / "processed" / "ising_quantum_N12.csv")

    # Monotone physical axes -> low folding risk
    f_temp = universal_log.detect_control_folding_risk(ising64["temperature"].to_numpy())
    f_g = universal_log.detect_control_folding_risk(tfim12["transverse_field"].to_numpy())
    assert f_temp["folding_risk"] is False and f_temp["risk_level"] == "low"
    assert f_g["folding_risk"] is False and f_g["risk_level"] == "low"

    # Unimodal critical peaks -> flagged as folding risk
    f_chi = universal_log.detect_control_folding_risk(ising64["susceptibility"].to_numpy())
    f_fid = universal_log.detect_control_folding_risk(tfim12["fidelity_susceptibility"].to_numpy())
    assert f_chi["folding_risk"] is True
    assert f_fid["folding_risk"] is True

    # Multivariate scan on Ising L=64 recovers T_c (~2.269) instead of collapsing to left edge 1.672
    fluxes64 = {c: ising64[c].to_numpy(dtype=float) for c in ising64.columns if c != "temperature"}
    mv64 = universal_log.scan_multivariate_channels(
        ising64["temperature"].to_numpy(dtype=float),
        fluxes64,
        window=8,
        min_group=4,
        n_perm=50,
        n_surrogates=60,
        seed=42,
    )
    assert mv64["status"] == "ok"
    assert abs(float(mv64["control_value"]) - 2.2692) < 0.10
    assert mv64["variance_floor_ratio"] == 0.10


def test_fix6_quantized_tie_consensus_and_describe_limits_29_active() -> None:
    """Fix #6: Quantized axis tie-consensus trigger + honest describe_limits() (29/29 active, 0 stubs)."""
    limits_txt = universal_log.describe_limits()
    assert "all 29 active, 0 stubs" in limits_txt
    assert "permanent NaN stub" not in limits_txt

    # Quantized axis (only 5 unique values across 80 rows -> unique_ratio = 0.0625 < 0.60)
    rng = np.random.default_rng(9)
    q_ctrl = np.repeat(np.arange(5, dtype=float), 16)
    df_q = pd.DataFrame({
        "q_ctrl": q_ctrl,
        "y1": np.sin(np.linspace(0.0, 10.0 * math.pi, 80)),  # structure purely in row order inside ties
        "y2": 0.5 * q_ctrl + rng.normal(size=80),
    })
    res_q = universal_log.run_contextual_tension_grammar(
        df_q,
        control="q_ctrl",
        seed=42,
        n_surrogates=33,
        tie_consensus_b=8,
        tie_consensus_mode="all",
    )
    pr_q = res_q["pair_rotations"]
    q_rows = pr_q[pr_q["control"] == "q_ctrl"]
    assert len(q_rows) == 2
    assert bool(q_rows["tie_order_risk"].all())
    assert (q_rows["tie_consensus_b"] == 8).all()
    assert q_rows["tie_consensus_rate_maxT"].notna().all()


def test_longitudinal_v812_datasets_and_audit_integrity() -> None:
    """Verify all 4 curated real longitudinal datasets, comparative validation, and M=199 audit artifacts."""
    import json

    man_path = ROOT / "data" / "processed" / "longitudinal_manifest.json"
    assert man_path.exists()
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert len(man["systems"]) == 4
    for sys_name, info in man["systems"].items():
        assert "\\" not in info["processed_csv"], f"Non-POSIX path in manifest: {info['processed_csv']}"
        csv_p = ROOT / info["processed_csv"].replace("\\", "/")
        assert csv_p.exists()
        assert hashlib.sha256(csv_p.read_bytes()).hexdigest() == info["processed_sha256"]
        df = pd.read_csv(csv_p)
        assert df.shape == (info["n_rows"], 8)
        assert np.all(np.isfinite(df.to_numpy(dtype=float)))

    comp_p = ROOT / "results" / "audit" / "v812_comparative_validation.json"
    long_p = ROOT / "results" / "audit" / "longitudinal_v812_summary.json"
    assert comp_p.exists() and long_p.exists()
    comp = json.loads(comp_p.read_text(encoding="utf-8"))
    assert comp["fix5a_ising_L64_multivariate"]["v8120_abs_err"] < 0.10
    assert comp["fix3_ckdtree_levina_bickel_brca_n976"]["max_abs_diff"] == 0.0
    assert comp["fix6b_active_agents_and_limits"]["describe_limits_reports_0_stubs"] is True

    long_s = json.loads(long_p.read_text(encoding="utf-8"))
    assert long_s["n_surrogates_iaaft_full"] == 199
    h0_sum = long_s["per_system_summary"]["longitudinal_null_ar1_n150"]
    assert h0_sum["layerA_grade_A"] == 0 and h0_sum["layerA_grade_B"] == 0
    assert h0_sum["layerB_mv_confirmed_count"] == 0
    assert h0_sum["layerC_bh_fdr_05_count"] == 0
    assert long_s["per_system_summary"]["longitudinal_epi_icu_usa"]["layerC_bh_fdr_05_count"] >= 1

    df_a = pd.read_csv(ROOT / "results" / "tables" / "longitudinal_v812_layerA_rotation.csv")
    df_b = pd.read_csv(ROOT / "results" / "tables" / "longitudinal_v812_layerB_multivariate_ablation.csv")
    df_c = pd.read_csv(ROOT / "results" / "tables" / "longitudinal_v812_layerC_maxT_M199.csv")
    assert len(df_a) == 224
    assert len(df_b) == 348 and int(df_b["p_surr"].notna().sum()) == 348
    assert len(df_c) == 468
    assert (ROOT / "results" / "figures" / "fig09_v812_longitudinal_benchmark.png").exists()


def test_fix7_v813_katz_autocorrelation_boundary_guard() -> None:
    """v8.13.0 (C7): auto-excludes Katz from MaxT when |Autocorr1| > 0.50 under circular IAAFT."""
    rng = np.random.default_rng(813)
    ar1 = np.zeros(160, dtype=float)
    for i in range(1, 160):
        ar1[i] = 0.85 * ar1[i - 1] + rng.normal()
    wn = rng.normal(size=160)

    orch = universal_log.MultiAgentOrchestrator(max_workers=1)
    hv_ar1 = orch.analyze(ar1, n_surrogates=33, surrogate_mode="iaaft", seed=42)
    hv_wn = orch.analyze(wn, n_surrogates=33, surrogate_mode="iaaft", seed=42)

    assert hv_ar1.lag1_autocorr is not None and abs(hv_ar1.lag1_autocorr) > 0.50
    assert "Katz" in (hv_ar1.maxT_boundary_excluded_agents or [])
    assert "Katz" not in (hv_ar1.p_maxT_by_agent or {})
    assert math.isfinite(hv_ar1.results["Katz"].value)

    assert hv_wn.lag1_autocorr is not None and abs(hv_wn.lag1_autocorr) <= 0.50
    assert (hv_wn.maxT_boundary_excluded_agents or []) == []
    assert "Katz" in (hv_wn.p_maxT_by_agent or {})

    # Explicit override exclude_boundary_sensitive=False restores v8.12.0 behavior
    hv_ar1_forced = orch.analyze(ar1, n_surrogates=33, surrogate_mode="iaaft", seed=42, exclude_boundary_sensitive=False)
    assert (hv_ar1_forced.maxT_boundary_excluded_agents or []) == []
    assert "Katz" in (hv_ar1_forced.p_maxT_by_agent or {})


def test_v813_paired_audit_and_paper_artifacts() -> None:
    """Verify v8.13.0 paired M=199 Katz audit artifacts, Figure 10, and JOSS/arXiv manuscript files."""
    import json

    aud_p = ROOT / "results" / "audit" / "v813_katz_longitudinal_audit.json"
    tbl_p = ROOT / "results" / "tables" / "longitudinal_v813_katz_paired_M199.csv"
    fig_p = ROOT / "results" / "figures" / "fig10_v813_katz_autocorr_audit.png"
    assert aud_p.exists() and tbl_p.exists() and fig_p.exists()

    aud = json.loads(aud_p.read_text(encoding="utf-8"))
    assert aud["n_surrogates_iaaft"] == 199
    ar1 = aud["by_system"]["longitudinal_null_ar1_n150"]
    epi = aud["by_system"]["longitudinal_epi_icu_usa"]
    assert ar1["v813_katz_driven_sig_pairs"] == 0
    assert ar1["v813_bh_fdr_05_count"] == 0
    assert ar1["v813_min_q_bh"] > ar1["v812_min_q_bh"]
    assert epi["v813_katz_driven_sig_pairs"] == 0
    assert epi["v813_bh_fdr_05_count"] >= 6

    df = pd.read_csv(tbl_p)
    assert len(df) == 224
    assert (ROOT / "paper" / "paper.md").exists()
    assert (ROOT / "paper" / "paper.bib").exists()
