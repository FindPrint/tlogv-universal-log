# Changelog

All notable releases of **TLogV** (benchmark & audit study) and **UNIVERSAL_LOG** (core engine) are documented below.

---

## `[v1.3.0]` / `UNIVERSAL_LOG v8.13.0` — 2026-12-07

### Added
- **Autocorrelated Circular-IAAFT Boundary Guard (`C7`)** in `src/universal_log/agents.py`: `compute_maxT_global_pvalue()` and `MultiAgentOrchestrator.analyze()` automatically exclude `iaaft_boundary_sensitive` estimators (`Katz`) from MaxT inference when observed $|\hat{\phi}_1| > 0.50$ under circular IAAFT surrogates (preserving `Katz` in descriptive Voie 2 outputs and on weakly autocorrelated series, with explicit override `exclude_boundary_sensitive=False|True`).
- **Paired $M=199$ IAAFT Longitudinal Audit** (`scripts/08_run_v813_katz_audit.py`, `results/tables/longitudinal_v813_katz_paired_M199.csv`, `results/audit/v813_katz_longitudinal_audit.json`, `results/figures/fig10_v813_katz_autocorr_audit.png`): eliminates 100% of extreme $p_{\min}=0.005$ null hits on `longitudinal_null_ar1_n150` ($2 \to 0$) and doubles the BH-FDR safety margin ($q_{\min}: 0.140 \to 0.280$), while preserving 6/56 BH-FDR confirmed pairs ($q=0.0467$, zero `Katz` dependence) on `longitudinal_epi_icu_usa`.
- **Submission-ready JOSS / arXiv manuscript** (`paper/paper.md` + `paper/paper.bib`, 21 BibTeX entries).
- **International English repository documentation** (`README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`), refining Methodological Propositions 1–2 and clarifying originality in the falsification-first orchestration.
- **2 new `--self-test` checks (`120/120` total)** and **2 new pytest tests (`20/20` total)**.

### Changed
- Synchronized root monolith bumped from `Universal-Log-V8-12-0-Agents-Monolith-tension-grammar.py` to `Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py` (15,370 total / 14,112 non-empty lines). The superseded intermediate `v8.12.0` root monolith was replaced so the root retains only the untouched frozen `v8.11.3` baseline and one always-up-to-date compiled monolith (the `v8.12.0` artifact remains preserved in Git history at commit `3c0150d`).
- Fixed bare-`pytest` CI collection bug discovered during independent clean-room audit (removed `from scripts.build_monolith` import in `tests/test_universal_log_v812.py`; added `pip install --no-deps -e .` and both 120-check `--self-test` gates to `.github/workflows/ci.yml`).
- Renamed `test_root_v8120_monolith_synchronized_byte_for_byte` to `test_root_monolith_synchronized_byte_for_byte`.

---

## `[v1.2.0]` / `UNIVERSAL_LOG v8.12.0` — 2026-12-06

### Added
- **21-module strict-DAG refactor** (`src/universal_log/`) + **deterministic monolith bundler** (`scripts/build_monolith.py` with `--check` CI sync gate).
- **All 6 audit-proven engine upgrades**:
  1. True control-axis re-sorting (`argsort(kind="stable")`) over all $K(K-1)$ Control × Target rotations (including rotating the primary control into target), resolving 28/42 (66.7%) stale Ising $L=64$ verdicts.
  2. Deterministic `zlib.crc32` seeding invariant to `PYTHONHASHSEED`.
  3. Bit-exact $O(n \log n)$ `scipy.spatial.cKDTree` in `_tg_levina_bickel_dim` (`max_abs_diff = 0.0`, 9.2× speedup on `TCGA-BRCA`).
  4. Native confirmatory `p_maxT_global` FWER + inter-pair Benjamini–Hochberg FDR (`q_bh_maxT`) + Proposition 1 surrogate resolution diagnostics.
  5. Empirical-Bayes / SAM variance floor ($\eta=0.10$) in `scan_multivariate_channels()` (reducing Ising $L=64$ multivariate $T_0$ error 8.5× from `0.597` to `0.070`) + `detect_control_folding_risk()` (Proposition 2 branch-folding detector).
  6. Automatic $B=20$ within-tie-block consensus on quantized axes (`unique_ratio < 0.60`), corrected `describe_limits()` (29/29 active agents, 0 stubs), and fixed `--profile-agents --input` CLI bug.
- **Real Longitudinal Multivariate Benchmark ($M=199$ IAAFT)** across 3 real observatories (NOAA/NASA/SILSO Earth System, UCI #264 14-ch EEG, OWID/CDC USA Clinical Surveillance) + matched stationary $\mathrm{AR}(1)$ ($\phi=0.78$) null control + `fig09_v812_longitudinal_benchmark.png`.
- `LICENSE` (MIT), `CITATION.cff`, and SHA-256-safe `.gitattributes`.

---

## `[v1.1.0]` / Frozen `UNIVERSAL_LOG v8.11.3` Audit — 2026-12-06

### Added
- Complete multi-domain audit across 13 systems: 2D Classical Ising ($L=16,32,64$), 1D Quantum TFIM ($N=8,10,12,14$), 4 cross-sectional real oncology cohorts (UCI WDBC, TCGA-COADREAD, TCGA-BRCA, TCGA-LUAD), and 2 Gaussian $H_0$ controls (`n=80` 4-seed pool and `n=500`).
- Exhaustive Control × Target rotation + 13 bidirectional ablation subsets (Leave-One-Out & Add-One-In), within-tie-block consensus ($B=20$), WDBC anti-selection-bias random-flux control, 8 figures (`fig01`–`fig08`), bilingual White Papers & Audit Reports (FR & EN), and full SHA-256 manifest.
