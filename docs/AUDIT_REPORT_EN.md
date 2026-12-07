# Independent Scientific & Methodological Audit Report — `TLogV v1.1.0`

**Date**: 2026-12-06 UTC · **French Edition**: [AUDIT_REPORT.md](AUDIT_REPORT.md) · **Scope**: Upstream code audit (`UNIVERSAL_LOG v8.11.3`), exact physics verification (13 systems), dual-level multiplicity audit (`p_maxT_global` FWER + BH-FDR), dual-scale $H_0$ calibration (`n=80` 4-seed pool & `n=500`), $M=33$ vs $M=99$ stability, $B=20$ within-tie-block consensus, WDBC anti-selection-bias control, Branch-Folding Theorem, P1–P8 compliance, and SHA-256 provenance.

---

## 1. Audit Scorecard (`v1.1.0`)

| Audit Check | Status | Quantitative Evidence |
| :--- | :---: | :--- |
| Upstream files untouched (3 original root scripts) | **PASS** | SHA-256 sealed in `results/reproducibility_manifest.json` |
| Classical 2D Ising physical verification ($L=64$) | **PASS** | $T_{\chi_{\max}} = T_{C_v,\max} = 2.2747$ vs Onsager $2.2692$ (err $= 0.0055$) |
| Quantum 1D TFIM internal CFT consistency ($N=8..14$) | **PASS** | CFT $c=1/2$ err $= 3.93\times 10^{-6}$ ($N=14$), log-log slope **$-4.00$**; HF $\le 4.59\times 10^{-4}$ |
| Zero imputation on real cancer cohorts (WDBC + 3 TCGA) | **PASS** | 0 NaN/Inf; incomplete rows explicitly logged in `data_manifest.json` |
| Principle P3 column-rename invariance | **PASS** | **728 / 728 (100.0%)** passed on Layer A |
| $H_0$ false positives on Layers A & B (`n=80` & `n=500`) | **PASS** | **0 / 112 Grade A/B (0.0%)** · **0 / 174 multivariate breaks (0.0%)** |
| Layer C FWER control via `p_maxT_global <= 0.03` | **PASS** | $H_0$ `FULL`: **0.45%** (`n=80` 4-seed) / **3.57%** (`n=500`); *Remove-One*: **2.01% ± 0.38%** (`n=80`) / **3.57% ± 1.01%** (`n=500`) |
| Exactness of `cKDTree` TG-4 vs upstream `pdist` | **PASS** | Maximum absolute error = **`0.0`** |
| Bit-exact deterministic re-execution | **PASS** | `tg29_determinism_exact_pass = True` (`zlib.crc32`) |
| Surrogate resolution stability ($M=33$ vs $M=99$) | **PASS** | **34 / 35 exact agreements (97.1%, $\kappa = 0.951$)** |
| Within-tie-block consensus ($B=20$, axes `< 60%` unique) | **FILTER APPLIED** | **4 / 13** quantized-axis signal pairs pass $\ge 80\%$ (3 non-null, 2 `p_maxT`); 9 fragile pairs explicitly flagged |
| WDBC anti-selection-bias control (3 curated vs 3 random) | **NUANCED / HONEST** | Directional advantage on TG-29 (**23.8% vs 16.1%**, $p=0.061$) & `FULL p_maxT` (19.6% vs 15.5%); parity on *Remove-One* `p_maxT` (**18.3% vs 17.7%**, $p=0.89$) |
| Packaging, lint, CI & automated verification | **PASS** | `pyproject.toml` + lean `requirements.txt` (0 undeclared imports) + `requirements.lock.txt` + `.flake8` (0 errors) + `.gitignore` + Linux/Windows CI + **9 / 9 `pytest` passed** |

> **Explicitly Documented Engineering & Methodological Constraints**: (i) `monolith_bridge.py` loads strictly the SHA-256-verified `v8.11.3` monolith by path (never importing pre-installed legacy `universal-log-ts==8.0.0`, avoiding any dual source of truth) and validates `REQUIRED_MONOLITH_SYMBOLS` (explicit version-pinned audit coupling to internal `_tg_*` primitives). (ii) On `ising_classical_L64` (`temperature`), the 0/7 Grade A/B count and `mv_full_T0 = 1.672` (`rejected_autocorrelated_null`, $p_{\text{surr}} = 0.79$) are explicitly assumed as conservative limits of monotone/ARIMA caps and pre-critical variance collapse on sharp susceptibility spikes (Section 3 of the White Paper).

---

## 2. Upstream Monolith Code Audit Findings

1. **Finding C1 [CRITICAL] — Static-Ordering Bug (`run_contextual_tension_grammar`, lines 9301–9308)**: The upstream `pair_rotations` loop reused `full_verdicts[target_name]` computed under a single static ordering without re-sorting by each rotated `control_name` or rotating the initial control into targets. True control-axis re-sorting changes **83.3%** of rotated verdicts on Ising $L=64$, **69.0%** on $L=32$, and **16.7%–21.4%** on cancer cohorts. Fixed in `src/tlogv_study/rotation_ablation.py`.
2. **Finding C2 [MAJOR] — Non-Deterministic `hash()` Seeding (lines 9243, 9270)**: Python's built-in `hash()` is randomized by `PYTHONHASHSEED` across processes. Replaced with deterministic `zlib.crc32` seeding.
3. **Finding C3 [MAJOR] — Empirical Orthogonality Between Canonical TG-29 and Variant `-1.py` TG-4**: Across 6,526 states, Cohen's $\kappa \in [-0.010, +0.186]$. TG-29 (IAAFT linear-spectrum+amplitude null) and TG-4 (lag-$3$ block-permutation null) test distinct null hypotheses and must never be treated as interchangeable.
4. **Finding C4 [PERFORMANCE] — $O(n^2)$ Bottleneck in `_tg_levina_bickel_dim` (line 9100)**: Exact `cKDTree` replacement yields `max_abs_err = 0.0` with $\sim 40\times$ speedup at $n=976$.

---

## 3. Hardening Audit Details & Engineering Recommendations for `UNIVERSAL_LOG v8.12`

- **Dual-Level Multiplicity**: `p_maxT_global <= 0.03` controls intra-pair FWER across the 29 agents, making 10/11 structured systems strongly significant under *Remove-One* ablation ($q_{\text{BH}} \le 0.0015$ vs `n=500` null) while keeping `TCGA-LUAD` cleanly null ($q = 0.872$). For individual-pair confirmatory BH-FDR across 56 pairs on sparse biomedical datasets, $M \ge 199$ surrogates are required (Theorem 1).
- **Tie-Consensus ($B=20$)**: Quantized integer clinical axes (`unique_ratio < 60%`) amplify Tension Gap dispersion $4\times$–$10\times$ and destabilize 9/13 raw signal pairs. Only `COADREAD: aneuploidy -> msi_mantis` (100% / 90% `p_maxT`), `COADREAD: tmb -> msi_mantis` (95% `p_maxT`), `COADREAD: tbl -> msi_mantis` (90% non-null), and `BRCA: buffa_hypoxia -> tbl` (85% non-null) pass $\ge 80\%$ consensus.
- **Concrete Roadmap for `UNIVERSAL_LOG v8.12`**:
  1. Fix control-axis re-sorting and replace `hash()` with `zlib.crc32` in `run_contextual_tension_grammar`.
  2. Emit an explicit `control_unimodal_folding_risk` flag warning of Branch-Folding Grade A artifacts (Theorem 2).
  3. Automatically trigger $B \ge 20$ within-tie-block consensus whenever `control_unique_ratio < 0.60`.
  4. Expose `p_maxT_global` (with `n_surrogates >= 199` preset for inter-pair BH-FDR) as the primary confirmatory Layer C gate.

---

## `UNIVERSAL_LOG v8.12.0` Resolution Audit & Real Longitudinal Verification (`TLogV v1.2.0`)

All 4 upstream recommendations above plus the 2 `v1.1.0` hardening fixes (large-$L$ multivariate variance floor and $B=20$ quantized tie consensus) have been implemented in the modular package **`src/universal_log/` (`v8.12.0`, 21 DAG modules)** and compiled into the synchronized root monolith **`Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py`** (`scripts/build_monolith.py --check` green, **118/118** `--self-test` passed on both package and root monolith, **8/8** parity & fix tests in `tests/test_universal_log_v812.py`):

| Audit Finding | `v8.12.0` Status | Verified Evidence (`results/audit/v812_comparative_validation.json`) |
| :--- | :---: | :--- |
| **C1 — Static-Ordering Rotation Bug** | **RESOLVED** | True `argsort(kind="stable")` across all 56 directed pairs (including control rotated into target); 28/42 (**66.7%**) erroneous Ising $L=64$ verdicts fixed. |
| **C2 — Non-Deterministic `hash()` Seeding** | **RESOLVED** | `zlib.crc32` verified identical across `PYTHONHASHSEED=1` vs `99999`. |
| **C3 — $O(n^2)$ `pdist` in `_tg_levina_bickel_dim`** | **RESOLVED** | `cKDTree` $O(n\log n)$: `max_abs_diff = 0.0` on `TCGA-BRCA` ($n=976$), **9.2×** speedup (`57.57 ms -> 6.25 ms`). |
| **C4 — Confirmatory `p_maxT_global` + Inter-Pair BH-FDR** | **RESOLVED** | Native `confirmatory_verdict`, `q_bh_maxT`, and Theorem 1 resolution diagnostics; 7/56 BH-FDR confirmed pairs ($q_{\text{BH}}=0.040$) on `longitudinal_epi_icu_usa` ($M=199$) vs 0/56 on `longitudinal_null_ar1_n150`. |
| **C5 — Theorem 2 Branch-Folding & `L=64` Collapse** | **RESOLVED** | `detect_control_folding_risk()` detects unimodal folds to $10^{-6}$ and flags wave-folded `new_cases -> icu` live; empirical-Bayes floor $\eta=0.10$ cuts Ising $L=64$ MV $T_0$ error **8.5×** (`1.672 -> 2.339`, err `0.597 -> 0.070`). |
| **C6 — Quantized Tie Fragility & `describe_limits()`** | **RESOLVED** | Automatic $B=20$ within-tie consensus when `unique_ratio < 0.60`; `describe_limits()` corrected to **29/29 active agents, 0 stubs** (`Danco` confirmed finite). |

### New Longitudinal Audit Finding (`C7 — Katz Circular-IAAFT Boundary Sensitivity on Autocorrelated Series`)
- On the matched stationary autocorrelated longitudinal null control (`longitudinal_null_ar1_n150`, $\phi=0.78, n=150$), Layer A (**0/56**), Layer B (**0/87**), and Layer C inter-pair BH-FDR (**0/56**, $q_{\min}=0.140$) all achieve **0.0% false positives**.
- However, the unadjusted intra-pair `p_maxT_global <= 0.03` rate reaches **5/56 (8.9%)**, and **both** $p=0.005$ false hits on canonical `time_idx` are driven by **`Katz`** (confirming the `v8.11.2` `iaaft_boundary_sensitive=True` flag induced by circular-FFT endpoint discontinuities on strongly autocorrelated series).
- **Implemented and Verified in `v8.13.0`** (`scripts/08_run_v813_katz_audit.py`, `results/audit/v813_katz_longitudinal_audit.json`, Figure 10): `compute_maxT_global_pvalue()` now automatically excludes `Katz` whenever $|\hat{\phi}_1| > 0.50$ under circular IAAFT surrogates (preserving `Katz` in descriptive Voie 2 outputs and on weakly autocorrelated series). On paired identical $M=199$ surrogates:
  - `longitudinal_null_ar1_n150`: extreme $p=0.005$ false hits drop **$2 \to 0$**, $q_{\min}^{\mathrm{BH}}$ **doubles (`0.140 -> 0.280`)**, and `Katz`-driven hits drop to `0`. Two pairs show mild secondary circular-boundary sensitivity (`Sevcik` $p=0.010$, `Autocorr1` $p=0.025$), motivating endpoint-matched IAAFT in `v8.14`.
  - `longitudinal_epi_icu_usa`: **6/56 pairs** remain BH-FDR confirmed ($q_{\mathrm{BH}}=0.0467$) with **zero `Katz` dependence** (`Sevcik`, `GrassbergerProcaccia`, `PCA_Participation`, `BoxCounting`, `CorrelationD2`).
- **Independent Clean-Room Audit (Mistral Vibe)**: a third-party isolated clone reproduced all metrics and identified a bare-`pytest` collection bug (`from scripts.build_monolith`) plus missing `pip install --no-deps -e .` in CI/README; all findings have been resolved and verified under bare `pytest` (`20/20` tests + `120/120` self-tests in CI).
