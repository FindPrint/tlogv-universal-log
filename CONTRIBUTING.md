# Contributing & Extending TLogV / UNIVERSAL_LOG

Thank you for your interest in auditing, reproducing, or extending **TLogV** and **UNIVERSAL_LOG**. Because this repository serves simultaneously as a scientific software package and a cryptographically auditable benchmark, all contributions must uphold both software hygiene and strict epistemological discipline.

---

## 1. Architecture Rules (Modular Package + Synchronized Root Monolith)

1. **Never edit the compiled root monolith directly.**
   Edit the corresponding module under `src/universal_log/` (strict topological DAG — no top-level circular imports).
2. **Always recompile and verify byte-for-byte sync:**
   ```bash
   python scripts/build_monolith.py
   python scripts/build_monolith.py --check
   ```
   This deterministically regenerates `Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py` with LF line endings and per-module SHA-256 provenance headers.
3. **Never modify frozen historical provenance files:**
   - `Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py`
   - `Universal-Log-V8-11-3-Agents-Monolith-tension-grammar-1.py`
   - `contextual_tension_grammar.py`
   These are pinned by SHA-256 to guarantee exact reproducibility of the `TLogV v1.1.0` audit.

---

## 2. Mandatory Local Verification Before Opening a Pull Request

Run the exact same 5 gates executed by `.github/workflows/ci.yml`:

```bash
pip install -r requirements.txt flake8
pip install --no-deps -e .
python scripts/build_monolith.py --check
flake8 src/ scripts/ tests/
pytest -v tests/
python -m universal_log --self-test
python Universal-Log-V8-13-0-Agents-Monolith-tension-grammar.py --self-test
```

Notes:
- Keep direct dependencies lean in `requirements.txt` and `pyproject.toml`. `test_zero_undeclared_dependencies_and_monolith_contract` enforces that no undeclared third-party package is imported anywhere under `src/`, `scripts/`, or `tests/`.
- Use deterministic seeding (`zlib.crc32` or explicit `np.random.SeedSequence`), never Python's built-in `hash()`.

---

## 3. Adding a New Benchmark Dataset or Estimator

### Adding a New Dataset
1. Archive the exact raw snapshot under `data/raw/` (or document primary institutional URL + SHA-256 if > 20 MB).
2. Enforce **zero silent imputation** (strict complete-case alignment only) and **strict zero-leakage separation**: external ground-truth labels, clinical subtypes, or calendar dates must live in a companion `*_diagnostics.csv` file and must never be passed to `UNIVERSAL_LOG`.
3. Follow the transparent **5 standard + 3 uncommon fluxes** partition (with explicit pre-registered selection criteria, e.g., non-collinearity $|\rho| < 0.75$ and physical/clinical domain interpretability).
4. Always pair new empirical domains with an **autocorrelation-matched $H_0$ negative control** of comparable sample size $n$ and lag-1 autocorrelation $\hat{\phi}_1$.

### Scientific & Anti-Bias Standards (Principle P8)
- **No causal over-interpretation**: Observational cross-sectional findings and post-hoc historical alignments must be framed strictly as statistical associations and hypothesis-generating evidence.
- **Full negative-result reporting**: Report null systems, failed consensus checks, edge collapses, and boundary sensitivities alongside positive findings.
- **Avoid claiming novelty for classical primitives**: Credit existing statistical/fractal estimators accurately; evaluate methodological gains through paired ablation against matched controls.
