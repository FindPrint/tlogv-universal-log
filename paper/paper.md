---
title: 'UNIVERSAL_LOG & TLogV: A Falsification-First Python Framework and Multi-Domain Audit Suite for Regime-Transition Detection under Exhaustive Covariate Rotation and Flux Ablation'
tags:
  - Python
  - regime-transition detection
  - change-point analysis
  - surrogate testing
  - falsification-first statistics
  - statistical physics
  - reproducible research
authors:
  - name: Zackary Drasse-Ménard
    affiliation: 1
affiliations:
  - name: FindPrint Independent Research
    index: 1
date: 07 December 2026
bibliography: paper.bib
---

# Summary

`UNIVERSAL_LOG` (`v8.13.0`) is a domain-agnostic Python framework for detecting and falsifying regime transitions and conditional nonlinear structure in ordered multivariate data, accompanied by the reproducible multi-domain benchmark and audit package `TLogV` (`v1.3.0`). Rather than relying on domain-specific features, hand-tuned composite weights, or uncalibrated change-point scores, `UNIVERSAL_LOG` enforces a **falsification-first** architecture: every candidate threshold or multivariate anomaly must survive matched autocorrelated nulls (Marriott–Pope bias-corrected $\mathrm{AR}(1)$ / $\mathrm{ARIMA}(1,1,0)$ and Cholesky-coupled multivariate surrogates), strictly causal walk-forward validation, and adaptive Iterative Amplitude-Adjusted Fourier Transform (IAAFT) surrogate tests.

The engine is distributed as a strictly acyclic 21-module Python package (`src/universal_log/`) paired with a deterministically compiled standalone single-file monolith at the repository root (`Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py`), whose byte-for-byte synchronization is verified automatically in continuous integration (`scripts/build_monolith.py --check`). Across 17 curated systems spanning exact statistical physics, real cross-sectional oncology cohorts, real longitudinal geophysical/physiological/epidemiological observatories, and autocorrelation-matched $H_0$ negative controls, `TLogV` evaluates exhaustive **Control × Target covariate rotation** and **bidirectional flux ablation** (Leave-One-Out and Add-One-In).

# Statement of Need

Offline change-point detection libraries such as `ruptures` [@Truong2020] provide efficient segmentation algorithms under parametric or piecewise-stationary cost models, but empirical scientific datasets routinely violate those assumptions in three ways that cause silent false positives:

1. **Autocorrelation inflation**: Smooth autocorrelated processes ($\mathrm{AR}(1)$ or integrated random walks) systematically trigger large sliding-window test statistics under naive i.i.d. permutation nulls, requiring bias-corrected parametric surrogates [@MarriottPope1954] and spectrum-preserving nonlinear surrogates [@SchreiberSchmitz2000].
2. **Covariate-rotation branch folding (Methodological Proposition 2)**: When exploratory multivariate analysis rotates an arbitrary observable $f(x)$ onto the ordering (control) axis, sorting observations by a smooth *unimodal* response curve (such as magnetic susceptibility $\chi(T)$ or quantum fidelity susceptibility $\chi_F(g)$) interleaves two physically distinct branches below the window endpoint $c^* = \max(f(x_{\min}), f(x_{\max}))$ while leaving a single branch above $c^*$. Monotone covariates then exhibit a sharp artificial discontinuity right at $c^*$—easily mistaken for a physical threshold without an explicit folding diagnostic.
3. **Multiplicity and tie-order leakage**: Rotating all $K(K-1)$ directed `(control, target)` pairs across $M$ surrogates imposes an algebraic resolution floor on Benjamini–Hochberg False Discovery Rate control [@BenjaminiHochberg1995] (**Methodological Proposition 1**: $q_{\min}^{\mathrm{BH}} = K(K-1)/[k(M+1)]$ for $k$ discoveries at $p_{\min} = 1/(M+1)$), while quantized clinical axes with heavy ties leak arbitrary input row order into sequential complexity estimators.

The original contribution of `UNIVERSAL_LOG` and `TLogV` does **not** lie in claiming novel individual complexity estimators—its 29 estimator modules wrap well-established fractal, entropy, spectral, and intrinsic-dimension statistics [@Katz1988; @LevinaBickel2004]—but in their **falsification-first orchestration**: exhaustive Control × Target rotation, bidirectional contextual flux ablation, explicit branch-folding and tie-block consensus diagnostics, empirical-Bayes variance stabilization, and autocorrelation-guarded FWER/BH-FDR surrogate calibration.

# Software Architecture and Statistical Safeguards (`v8.13.0`)

`src/universal_log/` is organized into 21 DAG-ordered modules exposing three orthogonal analytical layers:

- **Layer A — Univariate Multi-Channel Detection & Falsification (`detection.py`, `falsification.py`, `pipeline.py`)**: Evaluates level shifts, detrended jumps, physical-axis OLS slope breaks (with smooth quadratic curvature null $H_{0,\text{quad}}$), volatility shifts, and multi-regime binary segmentation, coupled to Marriott–Pope $\mathrm{AR}(1)$ / $\mathrm{ARIMA}(1,1,0)$ surrogates, strictly causal walk-forward splits, and conservative A/B/C/D grading. In `v8.12.0+`, `detect_control_folding_risk()` flags non-monotonic unimodal control axes (Proposition 2) and `tie_order_diagnostic` flags quantized axes (`unique_ratio < 0.60`).
- **Layer B — Multivariate Break Scan (`scan_multivariate_channels`)**: Computes stability-weighted composite sliding Cohen's $d$ falsified against Cholesky-coupled $\mathrm{AR}(1)$ / $\mathrm{ARIMA}(1,1,0)$ surrogates preserving instantaneous $K \times K$ innovation covariance. To prevent flat low-variance plateaus from collapsing the argmax onto window edges on sharp phase transitions, `v8.12.0+` applies a scale-invariant empirical-Bayes/SAM variance floor $\eta = 0.10$ [@Tusher2001] identically to observed and surrogate matrices.
- **Layer C — Contextual Tension Grammar (`tension_grammar.py`, `agents.py`)**: Computes Ridge linear-projection residuals of each target given context fluxes after **true re-sorting** (`argsort(kind="stable")`) along every rotated `(control, target)` pair (using deterministic `zlib.crc32` seeds and $O(n \log n)$ `cKDTree` nearest-neighbor queries). Residuals are audited across 29 estimators via symmetric intra-pair `p_maxT_global` FWER (native threshold $\alpha = 0.03$, calibrated to admit the minimal fast surrogate budget $M = 33$ via $(M+1)\alpha = 1.02 \ge 1$ and held constant across $M = 99, 199$ for cross-version comparability) paired with inter-pair BH-FDR (`q_bh_maxT`) and automatic $B = 20$ within-tie-block consensus on quantized axes. In **`v8.13.0`** (Resolving Audit Finding C7), `compute_maxT_global_pvalue()` automatically excludes circular-IAAFT boundary-sensitive agents (`Katz`) whenever observed lag-1 autocorrelation satisfies $|\hat{\phi}_1| > 0.50$, while preserving `Katz` in descriptive outputs and on weakly autocorrelated series.

# Multi-Domain Calibration and Empirical Benchmarks

All benchmark raw snapshots, curated tables, audit JSONs, and SHA-256 manifests are archived in the repository for 100% offline reproduction (`pytest -v tests/`: 20/20 passed under bare `pytest`; `--self-test`: 120/120 passed on both the modular package and the synchronized root monolith).

![Comparative v8.12.0 upgrade audit and real longitudinal benchmark ($M=199$ IAAFT).](../results/figures/fig09_v812_longitudinal_benchmark.png)

1. **Exact Statistical Physics Calibration (Confirmatory)**: On classical 2D Ising lattices ($L \in \{16, 32, 64\}$, Swendsen–Wang Monte Carlo [@Onsager1944; @SwendsenWang1987]), `TLogV` recovers $T_c^{\text{Onsager}} = 2.2692$ within $0.0055$ on `energy` and reduces `ising_classical_L64` multivariate $T_0$ error **$8.5\times$** in `v8.12.0+` ($1.672 \to 2.339$, error $0.597 \to 0.070$). On 1D transverse-field Ising chains ($N \in \{8, 10, 12, 14\}$, Lanczos exact diagonalization [@Pfeuty1970; @CalabreseCardy2004; @ZanardiPaunkovic2006; @Wootters1998]), conformal central charge $c = 1/2$ matches to $7.28 \times 10^{-6}$ ($N=12$) and $O(N^{-4})$ scaling to $N=14$, while `detect_control_folding_risk()` predicts unimodal fold boundaries $c^*$ to $10^{-6}$ (`fidelity_susceptibility`: $0.063131$; `concurrence_nn`: $0.174638$).
2. **Negative Controls ($H_0$) and Autocorrelation Audit (`v8.13.0`)**: On i.i.d. Gaussian controls (`n=80` 4-seed pool and `n=500`), Layer A and Layer B yield $0\%$ false positives and Layer C `p_maxT_global` yields $0.45\%$ (`n=80`) and $3.57\%$ (`n=500`). On the autocorrelation-matched longitudinal null (`longitudinal_null_ar1_n150`, Cholesky-coupled stationary $\mathrm{AR}(1)$, $\phi = 0.78, \rho = 0.45, n = 150$, $M = 199$ IAAFT), Layer A ($0/56$), Layer B ($0/87$), and Layer C inter-pair BH-FDR ($0/56$) all achieve **$0.0\%$ false positives**. Under paired `v8.12.0` vs `v8.13.0` evaluation on identical $M = 199$ surrogates (Figure 2), auto-excluding `Katz` when $|\hat{\phi}_1| > 0.50$ eliminates $100\%$ of extreme $p_{\min} = 0.005$ null hits ($2 \to 0$) and doubles the null BH-FDR safety margin ($q_{\min}: 0.140 \to 0.280$), while transparently revealing mild residual circular-FFT boundary sensitivity in `Sevcik` and non-circular `Autocorr1` ($p = 0.010, 0.025$) that motivates endpoint-matched IAAFT in future work.

![Paired v8.12.0 vs v8.13.0 ($M=199$ IAAFT) audit of automatic Katz exclusion when $|\hat{\phi}_1| > 0.50$.](../results/figures/fig10_v813_katz_autocorr_audit.png)

3. **Real Observational Cross-Sectional and Longitudinal Benchmarks (Post-Hoc Associative)**: Across 4 cross-sectional oncology cohorts [@Street1993; @Hoadley2018; @Kautto2017; @Buffa2010] with strictly withheld clinical labels, blind thresholds associate strongly with held-out phenotypes (`TCGA-COADREAD` `msi_mantis_score` $T_0 = 0.4396$, OR $= 7{,}008$, $p = 4.72 \times 10^{-55}$; `UCI WDBC` $85.3\%$ balanced accuracy; `TCGA-BRCA` `tmb -> buffa_hypoxia` $T_0 = 0.867$, OR $= 20.8$ for `BRCA_Basal`), while `TCGA-LUAD` shows clean null specificity ($q = 0.872$) and $B = 20$ tie-consensus filters 9/13 quantized-axis pairs as tie-order sensitive. Across 3 real longitudinal observatories (`M = 199` IAAFT), USA weekly clinical surveillance [@Mathieu2020] (`n = 143`) yields **6/56** BH-FDR-confirmed pairs in `v8.13.0` ($q_{\mathrm{BH}} = 0.0467$, zero `Katz` dependence) and a blind non-folded Grade A shift on the uncommon ratio `icu_to_hosp_severity_ratio` ($T_0 = 0.171, d = +2.81$) aligning post-hoc with the January 2022 Omicron acuity shift; quarterly Earth-system observations [@NOAAGML2026; @Lenssen2019] (`n = 168`, 1984–2026) show blind multi-regime breaks at 2015 Q1 and a non-folded Grade B `CH4 -> CO2` slope break at $1763.14\text{ ppb}$ (1998 Q2) with 0/56 Layer C BH-FDR rejections (residuals consistent with linear Gaussian autocorrelation); and 14-channel EEG [@Roesler2013] (`n = 180`, 20 rapid eye switches) yields 0% false single-step breaks and 0/56 Layer C BH-FDR rejections ($q_{\min} = 0.070$).

# Epistemological Scope and Non-Claims

In strict compliance with Principle P8, `UNIVERSAL_LOG` performs statistical regime detection and falsification only. Cross-sectional oncology findings and post-hoc longitudinal calendar correspondences represent observational statistical associations and hypothesis generation—never causal proof, mechanistic validation, or clinical diagnostic tools.

# References
