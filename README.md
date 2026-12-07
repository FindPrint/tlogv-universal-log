# TLogV (`v1.3.0`) & UNIVERSAL_LOG (`v8.13.0`)

**A Falsification-First Python Engine (Modular DAG + Synchronized Standalone Monolith) and Reproducible Multi-Domain Audit Suite for Regime-Transition Detection under Exhaustive Covariate Rotation and Bidirectional Flux Ablation.**

[![CI](https://img.shields.io/badge/CI-Ubuntu%20%26%20Windows-2ea44f)](#reproducibility-linux--macos--windows)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#reproducibility-linux--macos--windows)
[![Tests](https://img.shields.io/badge/pytest-20%2F20%20passed-brightgreen)](#reproducibility-linux--macos--windows)
[![Self-Tests](https://img.shields.io/badge/self--test-120%2F120%20x2-brightgreen)](#reproducibility-linux--macos--windows)

> **Epistemological Scope & Non-Claims (Principle P8 — Read First)**
> `UNIVERSAL_LOG` performs **statistical regime-transition detection and falsification only**.
> - **Confirmatory benchmarks**: Exact statistical physics (2D Ising, 1D TFIM), matched $H_0$ negative controls (Gaussian i.i.d. and stationary Cholesky-coupled $\mathrm{AR}(1)$), Methodological Propositions 1–2 (BH-FDR surrogate resolution floor & covariate branch-folding), and engine upgrade audits (`v8.11.3 → v8.12.0 → v8.13.0`).
> - **Exploratory & post-hoc associative benchmarks**: Cross-sectional oncology cohorts (UCI WDBC, TCGA-COADREAD/BRCA/LUAD) and historical calendar alignments on real longitudinal observatories (NOAA/NASA/SILSO, UCI EEG, OWID/CDC). **No output—even Grade A or BH-FDR $q \le 0.05$—constitutes causal proof, biological mechanism validation, or a clinical diagnostic tool.**
> - **Originality statement**: The 29 estimator modules wrap well-established fractal, entropy, spectral, and intrinsic-dimension statistics. The contribution lies in their **falsification-first orchestration**: exhaustive Control × Target rotation, bidirectional contextual ablation, branch-folding and tie-block consensus diagnostics, empirical-Bayes multivariate stabilization, and autocorrelation-guarded FWER/BH-FDR surrogate calibration.

---

## 1. Why This Repository Exists

Standard change-point detectors frequently fail silently on real empirical data for three distinct mathematical reasons:

1. **Autocorrelation false positives**: Smooth $\mathrm{AR}(1)$ or random-walk trajectories trigger large sliding-window statistics against i.i.d. permutations. `UNIVERSAL_LOG` falsifies every univariate and multivariate candidate against Marriott–Pope bias-corrected $\mathrm{AR}(1)$ / $\mathrm{ARIMA}(1,1,0)$, Cholesky-coupled multivariate surrogates, and adaptive IAAFT surrogates.
2. **Covariate-rotation branch folding (Methodological Proposition 2)**: Sorting a multivariate dataset by a smooth *unimodal* response observable $f(x)$ (e.g., magnetic susceptibility $\chi(T)$ or quantum fidelity susceptibility $\chi_F(g)$) folds two physically distinct regimes together below the window endpoint $c^* = \max(f(x_{\min}), f(x_{\max}))$, manufacturing an artificial discontinuity right at $c^*$. `v8.12.0+` ships `detect_control_folding_risk()` to flag this automatically.
3. **Multiplicity, tie-order leakage, and circular-FFT boundary bias**: Rotating all $K(K-1)$ directed `(control, target)` pairs imposes a strict Benjamini–Hochberg resolution bound (**Methodological Proposition 1**: $q_{\min}^{\mathrm{BH}} = K(K-1)/[k(M+1)]$); quantized clinical covariates leak arbitrary row order into sequential estimators (mitigated via automatic $B=20$ within-tie-block consensus when `unique_ratio < 0.60`); and circular-FFT IAAFT surrogates introduce boundary jumps on strongly autocorrelated series (mitigated in **`v8.13.0`** by auto-excluding `Katz` from `compute_maxT_global_pvalue()` whenever $|\hat{\phi}_1| > 0.50$).

---

## 2. Dual Modular / Monolith Architecture

To make the engine both **maintainable for contributors** and **auditable/portable as a single file**, `UNIVERSAL_LOG v8.13.0` maintains two strictly synchronized representations:

- **Canonical modular source ([`src/universal_log/`](src/universal_log/))**: 21 strictly acyclic DAG modules (`config`, `data`, `stats`, `agents`, `detection`, `estimators`, `diagnostics`, `falsification`, `levels`, `report_html`, `prediction`, `tension_grammar`, `benchmarks`, `pipeline`, `roles`, `convergence`, `calibration`, `holographic`, `sensitivity`, `regression`, `cli`, plus `__init__.py` and `__main__.py`).
- **Synchronized standalone root monolith ([`Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py`](Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py))**: Deterministically compiled from `src/universal_log/` by [`scripts/build_monolith.py`](scripts/build_monolith.py) (15,370 total / 14,112 non-empty lines, per-module SHA-256 provenance headers). Byte-for-byte parity (`python scripts/build_monolith.py --check`) is enforced in CI and pytest.
- **Frozen historical baseline ([`Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py`](Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py))**: Kept completely untouched (SHA-256 `6d1b7b6c...`) so the original `TLogV v1.1.0` physics & oncology audit tables remain 100% cryptographically reproducible.

---

## 3. Summary of Verified Results (17 Systems)

### A. Engine Upgrade Verification (`v8.11.3 → v8.12.0 → v8.13.0`)

| Finding / Upgrade | Frozen `v8.11.3` | Current `v8.13.0` | Verified Evidence |
| :--- | :--- | :--- | :--- |
| **C1. Control × Target re-sorting** | Static verdict copy; primary control excluded from targets (`42` pairs) | True `argsort(kind="stable")` over all $K(K-1)=56$ directed pairs | **28/42 (66.7%)** erroneous Ising $L=64$ verdicts resolved |
| **C2. Deterministic seeding** | `hash()` sensitive to `PYTHONHASHSEED` | `zlib.crc32` (`_tg_stable_seed`) | Bit-identical across `PYTHONHASHSEED=1` vs `99999` |
| **C3. Levina–Bickel scaling** | $O(n^2)$ `squareform(pdist)` (`57.57 ms` at $n=976$) | $O(n\log n)$ `scipy.spatial.cKDTree` (`6.25 ms`) | **`max_abs_diff = 0.0`**, **9.2×** speedup on `TCGA-BRCA` |
| **C4. Confirmatory FWER + BH-FDR** | Marginal PermEn/Levina verdict only | `p_maxT_global` ($\alpha=0.03$) + inter-pair `q_bh_maxT` | Native Proposition 1 resolution diagnostics |
| **C5. Ising $L=64$ collapse & folding** | MV $T_0=1.672$ (err `0.597`); no folding alert | Empirical-Bayes floor $\eta=0.10$: **$T_0=2.339$ (err `0.070`)** + `detect_control_folding_risk()` | **8.5× error reduction** vs Onsager $T_c=2.2692$; fold boundary $c^*$ accurate to $10^{-6}$ |
| **C6. Quantized ties & limits** | No tie audit; stale `Danco` stub notice | Auto $B=20$ tie consensus (`unique < 0.60`); **29/29 active agents, 0 stubs** | Verified in `describe_limits()` and pytest |
| **C7. Circular-IAAFT `Katz` guard (`v8.13.0`)** | `Katz` caused 2 extreme $p=0.005$ AR(1) null hits (`q_min=0.140`) | Auto-excludes `Katz` from MaxT when $\|\hat{\phi}_1\| > 0.50$ | **0/56** $p=0.005$ null hits; **$q_{\min}$ doubled (`0.140 → 0.280`)**; **6/56** USA Epi BH-FDR pairs preserved with 0 `Katz` dependence |

> *Note on $\alpha = 0.03$*: The intra-pair FWER threshold $\alpha = 0.03$ is `UNIVERSAL_LOG`'s historical native setting (`v8.9.5+`), calibrated so the minimal fast surrogate budget $M = 33$ satisfies $(M+1)\alpha = 34 \times 0.03 = 1.02 \ge 1$ ($p_{\min} = 1/34 \le 0.03$), and held fixed across $M = 99$ and $M = 199$ for strict cross-version comparability.

### B. Benchmark Coverage Across Four Domains

| Domain | Systems ($n$, 8 fluxes = 5 std + 3 uncommon) | Key Verified Findings (Honest Reporting of Positives & Nulls) |
| :--- | :--- | :--- |
| **Confirmatory Physics** (`v1.1.0` + `v8.12.0`) | 2D Classical Ising ($L=16,32,64$; Swendsen–Wang); 1D Quantum TFIM ($N=8,10,12,14$; Lanczos ED) | $T_c^{\text{Onsager}}$ recovered within $0.0055$ (`energy`), CFT $c=1/2$ error $7.28\times 10^{-6}$ ($N=12$), Hellmann–Feynman $\le 3.98\times 10^{-4}$; `L=64` MV error cut $8.5\times$ in `v8.12.0+`. |
| **Negative Controls ($H_0$)** | `null_gaussian_n80` (4-seed pool), `null_gaussian_n500`, `longitudinal_null_ar1_n150` ($\phi=0.78, \rho=0.45$) | **0.0%** Layer A Grade A/B and Layer B MV breaks on all nulls; **0.0%** Layer C inter-pair BH-FDR ($q_{\min}=0.280$ on AR(1) in `v8.13.0`); mild secondary `Sevcik`/`Autocorr1` circular-boundary sensitivity ($p=0.010, 0.025$) transparently documented for future `v8.14` endpoint-matched IAAFT. |
| **Exploratory Cross-Sectional Oncology** *(observational)* | UCI WDBC ($n=569$), TCGA-COADREAD ($n=343$), TCGA-BRCA ($n=976$), TCGA-LUAD ($n=467$) | Blind thresholds associate strongly with held-out labels (`COADREAD` `msi_mantis_score` $T_0=0.4396$, OR=7,008; `WDBC` 85.3% balanced acc.; `BRCA` `tmb -> buffa_hypoxia` OR=20.8 on Basal); clean null specificity on `TCGA-LUAD` ($q=0.872$); $B=20$ tie consensus explicitly marks 9/13 quantized-axis pairs as tie-order sensitive. |
| **Real Longitudinal Observatories** (`M=199` IAAFT, *post-hoc associative*) | USA Clinical Surveillance OWID/CDC ($n=143$), Earth System NOAA/NASA/SILSO 1984–2026 ($n=168$), UCI #264 14-ch EEG ($n=180$) | **USA Epi**: **6/56** BH-FDR pairs ($q=0.0467$, 0 `Katz` dependence in `v8.13.0`) + blind non-folded Grade A on `icu_to_hosp_severity_ratio` ($T_0=0.171, d=+2.81$) separating Pre-Omicron vs Omicron eras. **Earth System**: blind 2015 Q1 multi-regime break + non-folded Grade B `CH4 -> CO2` slope break at $1763.14\text{ ppb}$ (1998 Q2); 0/56 Layer C BH-FDR ($q_{\min}=0.560$, linear Gaussian residuals). **EEG**: 0% false single-step breaks across 20 rapid eye switches, 0/56 Layer C BH-FDR ($q_{\min}=0.070$). |

![Comparative v8.12.0 Upgrade Audit and Real Longitudinal Benchmark](results/figures/fig09_v812_longitudinal_benchmark.png)

![Paired v8.12.0 vs v8.13.0 Katz Boundary Guard Audit](results/figures/fig10_v813_katz_autocorr_audit.png)

---

## 4. Documentation, Manuscript & Audit Reports

| Resource | Language | Description |
| :--- | :---: | :--- |
| [`paper/paper.md`](paper/paper.md) · [`paper/paper.bib`](paper/paper.bib) | EN | Submission-ready JOSS / arXiv manuscript with 21 BibTeX references |
| [`docs/WHITE_PAPER_TLOGV_EN.md`](docs/WHITE_PAPER_TLOGV_EN.md) | EN | Comprehensive English Scientific White Paper (`v1.1.0 → v1.3.0`) |
| [`docs/AUDIT_REPORT_EN.md`](docs/AUDIT_REPORT_EN.md) | EN | Independent Technical Audit Report (`C1–C7`, resolution proofs, clean-room audit) |
| [`docs/LIVRE_BLANC_TLOGV.md`](docs/LIVRE_BLANC_TLOGV.md) | FR | Livre Blanc Scientifique complet en français |
| [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) | FR | Rapport d'Audit Indépendant en français |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CHANGELOG.md`](CHANGELOG.md) | EN | Contributor/extension workflow and versioned release history |
| [`results/reproducibility_manifest.json`](results/reproducibility_manifest.json) | JSON | Cryptographic SHA-256 inventory of code, datasets, tables, audits, figures, and paper |
| [`CITATION.cff`](CITATION.cff) · [`LICENSE`](LICENSE) | Meta | Citation metadata (CFF 1.2.0) and MIT License |

---

## 5. Repository Layout

```text
.
├── Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py   # Synchronized root monolith (compiled from src/universal_log/)
├── Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py   # Frozen historical baseline v8.11.3 (untouched for v1.1.0 audit)
├── Universal-Log-V8-11-3-Agents-Monolith-tension-grammar-1.py # Frozen historical TG-4 block-permutation variant
├── contextual_tension_grammar.py                              # Frozen historical standalone TG-4 script
├── TLog.txt                                                   # Original 4-class conceptual taxonomy notes
├── paper/                                                     # Submission-ready JOSS / arXiv manuscript + BibTeX
├── src/
│   ├── universal_log/          # Canonical v8.13.0 engine (21 strict-DAG modules + __init__.py + __main__.py)
│   └── tlogv_study/            # Multi-domain benchmark curators, rotation/ablation engine, audits & figures
├── scripts/
│   ├── build_monolith.py       # Deterministic DAG bundler src/universal_log/ -> root v8.13.0 monolith (--check CI gate)
│   ├── 01_build_datasets.py .. 05_run_v11_hardening.py        # Full v1.1.0 offline reproduction
│   ├── 06_run_longitudinal_v812.py, 07_generate_longitudinal_figure.py
│   ├── 08_run_v813_katz_audit.py, 09_generate_v813_figure.py  # Paired M=199 Katz guard audit & Figure 10
│   └── run_all.py              # End-to-end orchestration
├── data/
│   ├── raw/                    # Offline snapshots (TCGA JSON, WDBC, NOAA, NASA, SILSO, UCI EEG, OWID USA)
│   └── processed/              # 17 curated complete-case systems + SHA-256 manifests
├── results/
│   ├── tables/                 # Master CSV/Parquet tables (Layers A/B/C, bidirectional ablations, longitudinal M=199)
│   ├── audit/                  # Machine-readable JSON audit summaries
│   └── figures/                # 10 publication figures at 300 DPI (fig01 .. fig10)
├── docs/                       # Bilingual White Papers & Audit Reports (EN & FR)
└── tests/                      # 20 automated pytest checks (physics, combinatorics, SHA-256, v8.13.0 parity)
```

---

## 6. Reproducibility (Linux / macOS / Windows)

All raw data snapshots are archived in `data/raw/` (total repo size ~58 MB; largest file 8.15 MB, no Git LFS required) so verification runs **100% offline**:

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt flake8
pip install --no-deps -e .                        # Installs universal_log and tlogv_study in editable mode

# Fast verification gates (~1 min)
python scripts/build_monolith.py --check          # Byte-for-byte sync between src/universal_log/ and root monolith
flake8 src/ scripts/ tests/                       # 0 lint errors
pytest -v tests/                                  # 20/20 tests (physics, SHA-256, contracts, v8.13.0 parity)

# Full 120-check engine regression suites (~2.5 min each)
python -m universal_log --self-test
python Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py --self-test
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt flake8
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe scripts\build_monolith.py --check
.\.venv\Scripts\flake8.exe src/ scripts/ tests/
.\.venv\Scripts\pytest.exe -v tests/
.\.venv\Scripts\python.exe -m universal_log --self-test
.\.venv\Scripts\python.exe Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py --self-test
```

### Quick Python API Example (`universal_log v8.13.0`)

```python
import pandas as pd
import universal_log

df = pd.read_csv("data/processed/longitudinal_epi_icu_usa.csv")

# 1. Single rotated pair with automatic folding & tie-order diagnostics
res = universal_log.analyze(
    df,
    control="icu_to_hosp_severity_ratio",
    target="new_deaths_per_million",
    config=universal_log.UniversalConfig(mode="fast", seed=42, verbose=False),
)
print("Grade:", res["grade"]["grade"], "T0:", res["scan"]["control_value"])
print("Folding risk:", res["control_folding_diagnostic"]["risk_level"])

# 2. Contextual Tension Grammar across all K(K-1) pairs with FWER + inter-pair BH-FDR
tg = universal_log.run_contextual_tension_grammar(
    df, control="week_index", seed=42, n_surrogates=199
)
print(tg["pair_rotations"][["control", "target", "p_maxT_global", "q_bh_maxT", "maxT_driver_agent"]].head())
```

---

## 7. How to Continue & Open Research Directions

External researchers and contributors are warmly invited to audit, challenge, or extend this work (see [`CONTRIBUTING.md`](CONTRIBUTING.md) for the exact workflow):

1. **Endpoint-matched / mirrored IAAFT (`v8.14` candidate)**: Our paired `v8.13.0` audit showed that auto-excluding `Katz` eliminates 100% of $p=0.005$ hits on $\mathrm{AR}(1)$ ($\phi=0.78$) and doubles $q_{\min}^{\mathrm{BH}}$, while leaving mild circular-FFT boundary sensitivity on `Sevcik` ($p=0.010$) and non-circular `Autocorr1` ($p=0.025$). Implementing endpoint-matched segment selection (Schreiber & Schmitz, 2000) directly inside `agents.py` is the cleanest next theoretical step.
2. **Real longitudinal oncology trajectories**: Adding open serial tumor-volume or circulating-biomarker trajectories (e.g., longitudinal MRI/PSA/ctDNA) would bridge our cross-sectional oncology cohorts and our longitudinal geophysical/physiological/epidemiological benchmarks.
3. **Additional physics universality classes**: Extending the exact benchmark to 3D Ising, XY Kosterlitz–Thouless, or 2D Potts first-order transitions tests how the three orthogonal layers separate continuous vs discontinuous phase transitions.
