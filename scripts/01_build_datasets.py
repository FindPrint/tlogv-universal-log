"""Step 1 Script: Build, validate, and hash all 11 scientific datasets.

Outputs:
- data/processed/<system_id>.csv (canonical 8-flux tables)
- data/processed/<system_id>_diagnostics.csv (extended physics or post-hoc clinical audit tables)
- data/processed/data_manifest.json (complete SHA-256 hashes + physics & cohort audits)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.config import (
    DATA_PROCESSED_DIR,
    MASTER_SEED,
    SYSTEM_SPECS,
    ensure_directories,
)
from tlogv_study.data_cancers import build_tcga_dataset, build_wdbc_dataset
from tlogv_study.data_ising_classical import simulate_classical_ising_2d
from tlogv_study.data_ising_quantum import simulate_quantum_tfim_1d
from tlogv_study.data_null import build_null_gaussian_dataset
from tlogv_study.monolith_bridge import limit_blas_threads, sha256_file, upstream_provenance


def _run_classical_worker(item):
    limit_blas_threads()
    sid, params = item
    ts = time.time()
    flux_df, diag_df, audit = simulate_classical_ising_2d(seed=MASTER_SEED, **params)
    return sid, flux_df, diag_df, audit, round(time.time() - ts, 2)


def main() -> None:
    t0 = time.time()
    ensure_directories()
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "master_seed": MASTER_SEED,
        "upstream_files": upstream_provenance(),
        "systems": {},
    }

    # 1. Classical 2D Ising (L=16, 32, 64) in parallel (Swendsen-Wang tau_int ~ 2..5 sweeps at Tc)
    classical_params = [
        ("ising_classical_L16", dict(L=16, n_therm=200, n_meas=700, cluster_stride=5)),
        ("ising_classical_L32", dict(L=32, n_therm=220, n_meas=650, cluster_stride=5)),
        ("ising_classical_L64", dict(L=64, n_therm=250, n_meas=550, cluster_stride=5)),
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for sid, flux_df, diag_df, audit, dt in pool.map(_run_classical_worker, classical_params):
            csv_path = DATA_PROCESSED_DIR / f"{sid}.csv"
            diag_path = DATA_PROCESSED_DIR / f"{sid}_diagnostics.csv"
            flux_df.to_csv(csv_path, index=False)
            diag_df.to_csv(diag_path, index=False)
            manifest["systems"][sid] = {
                "domain": SYSTEM_SPECS[sid].domain,
                "n_rows": int(len(flux_df)),
                "columns": list(flux_df.columns),
                "csv_file": csv_path.name,
                "csv_sha256": sha256_file(csv_path),
                "diag_file": diag_path.name,
                "diag_sha256": sha256_file(diag_path),
                "runtime_s": dt,
                "audit": audit,
            }
            print(
                f"[DATA] {sid:24s} | n={len(flux_df):4d} | "
                f"T_chi={audit['T_peak_susceptibility']:.4f} T_cv={audit['T_peak_heat_capacity']:.4f} "
                f"(Tc={audit['onsager_Tc']:.4f}) | U4(Tc)={audit['binder_at_Tc']:.4f} | {dt:.2f}s",
                flush=True,
            )

    # 2. Quantum 1D TFIM (N=8, 10, 12, 14)
    for N in (8, 10, 12, 14):
        sid = f"ising_quantum_N{N}"
        ts = time.time()
        flux_df, diag_df, audit = simulate_quantum_tfim_1d(N=N)
        csv_path = DATA_PROCESSED_DIR / f"{sid}.csv"
        diag_path = DATA_PROCESSED_DIR / f"{sid}_diagnostics.csv"
        flux_df.to_csv(csv_path, index=False)
        diag_df.to_csv(diag_path, index=False)
        manifest["systems"][sid] = {
            "domain": SYSTEM_SPECS[sid].domain,
            "n_rows": int(len(flux_df)),
            "columns": list(flux_df.columns),
            "csv_file": csv_path.name,
            "csv_sha256": sha256_file(csv_path),
            "diag_file": diag_path.name,
            "diag_sha256": sha256_file(diag_path),
            "runtime_s": round(time.time() - ts, 2),
            "audit": audit,
        }
        print(
            f"[DATA] {sid:24s} | n={len(flux_df):4d} | "
            f"g_chiF={audit['g_peak_fidelity_susceptibility']:.4f} (gc=1.0000) | "
            f"CFT err={audit['cft_abs_error']:.2e} | HF err={audit['hellmann_feynman_max_err']:.2e} | {time.time()-ts:.2f}s",
            flush=True,
        )

    # 3. Real Multi-Scale Cancers (WDBC + TCGA COADREAD, LUAD, BRCA)
    ts = time.time()
    wdbc_df, wdbc_audit_df, wdbc_meta = build_wdbc_dataset()
    sid = "cancer_wdbc_morphometry"
    csv_path = DATA_PROCESSED_DIR / f"{sid}.csv"
    diag_path = DATA_PROCESSED_DIR / f"{sid}_diagnostics.csv"
    wdbc_df.to_csv(csv_path, index=False)
    wdbc_audit_df.to_csv(diag_path, index=False)
    manifest["systems"][sid] = {
        "domain": SYSTEM_SPECS[sid].domain,
        "n_rows": int(len(wdbc_df)),
        "columns": list(wdbc_df.columns),
        "csv_file": csv_path.name,
        "csv_sha256": sha256_file(csv_path),
        "diag_file": diag_path.name,
        "diag_sha256": sha256_file(diag_path),
        "runtime_s": round(time.time() - ts, 2),
        "audit": wdbc_meta,
    }
    print(
        f"[DATA] {sid:24s} | n={len(wdbc_df):4d} | malignant={wdbc_meta['n_malignant']} benign={wdbc_meta['n_benign']} | {time.time()-ts:.2f}s",
        flush=True,
    )

    for sid in ("cancer_tcga_coadread", "cancer_tcga_luad", "cancer_tcga_brca"):
        ts = time.time()
        tcga_df, tcga_audit_df, tcga_meta = build_tcga_dataset(sid)
        csv_path = DATA_PROCESSED_DIR / f"{sid}.csv"
        diag_path = DATA_PROCESSED_DIR / f"{sid}_diagnostics.csv"
        tcga_df.to_csv(csv_path, index=False)
        tcga_audit_df.to_csv(diag_path, index=False)
        manifest["systems"][sid] = {
            "domain": SYSTEM_SPECS[sid].domain,
            "n_rows": int(len(tcga_df)),
            "columns": list(tcga_df.columns),
            "csv_file": csv_path.name,
            "csv_sha256": sha256_file(csv_path),
            "diag_file": diag_path.name,
            "diag_sha256": sha256_file(diag_path),
            "runtime_s": round(time.time() - ts, 2),
            "audit": tcga_meta,
        }
        print(
            f"[DATA] {sid:24s} | n={len(tcga_df):4d} (dropped {tcga_meta['n_dropped_incomplete']}) | {time.time()-ts:.2f}s",
            flush=True,
        )

    # 4. Negative Controls H0 (n=80 physics-matched and n=500 cancer-matched)
    for sid, n_pts, offset in (
        ("null_gaussian_n80", 80, 99991),
        ("null_gaussian_n500", 500, 199999),
    ):
        ts = time.time()
        null_df, null_meta = build_null_gaussian_dataset(n_points=n_pts, seed=MASTER_SEED, seed_offset=offset)
        csv_path = DATA_PROCESSED_DIR / f"{sid}.csv"
        null_df.to_csv(csv_path, index=False)
        manifest["systems"][sid] = {
            "domain": SYSTEM_SPECS[sid].domain,
            "n_rows": int(len(null_df)),
            "columns": list(null_df.columns),
            "csv_file": csv_path.name,
            "csv_sha256": sha256_file(csv_path),
            "runtime_s": round(time.time() - ts, 2),
            "audit": null_meta,
        }
        print(f"[DATA] {sid:24s} | n={len(null_df):4d} | H0 negative control | {time.time()-ts:.2f}s", flush=True)

    manifest["total_runtime_s"] = round(time.time() - t0, 2)
    manifest_path = DATA_PROCESSED_DIR / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Built all {len(manifest['systems'])} datasets in {manifest['total_runtime_s']}s -> {manifest_path}")


if __name__ == "__main__":
    main()
