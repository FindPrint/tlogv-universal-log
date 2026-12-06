"""Real Multi-Scale Oncology Datasets: UCI WDBC + TCGA PanCancer Atlas (2018).

1. UCI Wisconsin Diagnostic Breast Cancer (WDBC, Street et al. 1993, n=569):
   Cellular-nucleus biophysical morphometry (5 standard + 3 uncommon fluxes).
   Diagnosis label (benign/malignant) is strictly excluded from fluxes and stored
   separately for post-hoc external clinical validation.

2. TCGA PanCancer Atlas 2018 (Cell 2018, via cBioPortal public REST API):
   - TCGA-COADREAD (Colorectal Adenocarcinoma)
   - TCGA-LUAD (Lung Adenocarcinoma)
   - TCGA-BRCA (Breast Invasive Carcinoma)
   Raw JSON snapshots are cached in data/raw/ with SHA-256 checksums for 100%
   offline reproducibility. Strict complete-case filtering (zero imputation).
"""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from .config import DATA_RAW_DIR, TCGA_STD, TCGA_UNC, WDBC_STD, WDBC_UNC
from .monolith_bridge import sha256_file

TCGA_API_TO_COL: Dict[str, str] = {
    "AGE": "age_at_diagnosis",
    "OS_MONTHS": "os_months",
    "FRACTION_GENOME_ALTERED": "fraction_genome_altered",
    "TMB_NONSYNONYMOUS": "tmb_nonsynonymous",
    "ANEUPLOIDY_SCORE": "aneuploidy_score",
    "BUFFA_HYPOXIA_SCORE": "buffa_hypoxia_score",
    "MSI_SCORE_MANTIS": "msi_mantis_score",
    "TBL_SCORE": "tbl_score",
}

TCGA_AUDIT_ATTRS = ("OS_STATUS", "SUBTYPE", "CANCER_TYPE_DETAILED", "SEX")

TCGA_STUDY_MAP: Dict[str, str] = {
    "cancer_tcga_coadread": "coadread_tcga_pan_can_atlas_2018",
    "cancer_tcga_luad": "luad_tcga_pan_can_atlas_2018",
    "cancer_tcga_brca": "brca_tcga_pan_can_atlas_2018",
}


def build_wdbc_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Build the UCI WDBC cellular morphometry dataset (5 standard + 3 uncommon fluxes)."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    bunch = load_breast_cancer(as_frame=True)
    raw = bunch.frame.copy()
    raw_csv = DATA_RAW_DIR / "wdbc_sklearn_raw.csv"
    raw.to_csv(raw_csv, index=False)

    # Derived dimensionless biophysical invariants (strictly computed from measured area/perimeter)
    area = raw["mean area"].to_numpy(dtype=np.float64)
    perim = raw["mean perimeter"].to_numpy(dtype=np.float64)
    worst_area = raw["worst area"].to_numpy(dtype=np.float64)
    isoperimetric = (4.0 * math.pi * area) / (perim ** 2)
    pleomorphism = worst_area / area

    flux_df = pd.DataFrame({
        "mean_radius": raw["mean radius"].to_numpy(dtype=np.float64),
        "mean_texture": raw["mean texture"].to_numpy(dtype=np.float64),
        "mean_compactness": raw["mean compactness"].to_numpy(dtype=np.float64),
        "mean_concavity": raw["mean concavity"].to_numpy(dtype=np.float64),
        "mean_smoothness": raw["mean smoothness"].to_numpy(dtype=np.float64),
        "mean_fractal_dimension": raw["mean fractal dimension"].to_numpy(dtype=np.float64),
        "isoperimetric_quotient": isoperimetric,
        "pleomorphism_area_ratio": pleomorphism,
    })[list(WDBC_STD) + list(WDBC_UNC)]

    # In sklearn WDBC, target=0 is malignant, target=1 is benign.
    audit_df = pd.DataFrame({
        "sample_index": np.arange(len(raw), dtype=np.int64),
        "diagnosis_malignant": (raw["target"].to_numpy(dtype=np.int64) == 0).astype(np.int64),
        "mean_radius": flux_df["mean_radius"],
    })

    meta = {
        "source": "UCI Wisconsin Diagnostic Breast Cancer (Street, Wolberg & Mangasarian 1993) via scikit-learn",
        "raw_snapshot": str(raw_csv.name),
        "raw_sha256": sha256_file(raw_csv),
        "n_total": int(len(raw)),
        "n_complete": int(len(flux_df)),
        "n_dropped_incomplete": 0,
        "n_malignant": int(audit_df["diagnosis_malignant"].sum()),
        "n_benign": int((audit_df["diagnosis_malignant"] == 0).sum()),
        "unique_ratios": {
            c: round(float(flux_df[c].nunique()) / float(len(flux_df)), 4)
            for c in flux_df.columns
        },
    }
    return flux_df, audit_df, meta


def _fetch_or_load_cbioportal_json(study_id: str, entity_type: str) -> Tuple[list, Path]:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_RAW_DIR / f"tcga_{study_id}_{entity_type.lower()}.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as fh:
            return json.load(fh), cache_path
    url = (
        f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data"
        f"?clinicalDataType={entity_type}&projection=SUMMARY"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "TLogV-Scientific-Study/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw_bytes = resp.read()
    cache_path.write_bytes(raw_bytes)
    return json.loads(raw_bytes.decode("utf-8")), cache_path


def build_tcga_dataset(system_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Build a complete-case TCGA PanCancer Atlas 2018 cohort dataset (zero imputation)."""
    study_id = TCGA_STUDY_MAP[system_id]
    pat_rows, pat_path = _fetch_or_load_cbioportal_json(study_id, "PATIENT")
    smp_rows, smp_path = _fetch_or_load_cbioportal_json(study_id, "SAMPLE")

    wanted_num = set(TCGA_API_TO_COL.keys())
    wanted_audit = set(TCGA_AUDIT_ATTRS)

    records: Dict[str, Dict[str, object]] = {}
    for row in pat_rows:
        aid = row["clinicalAttributeId"]
        if aid in wanted_num or aid in wanted_audit:
            records.setdefault(row["patientId"], {})[aid] = row["value"]

    # Deterministic primary sample selection per patient (sorted sampleId ascending -> "-01" primary tumor first)
    smp_by_pat: Dict[str, list] = {}
    for row in smp_rows:
        aid = row["clinicalAttributeId"]
        if aid in wanted_num or aid in wanted_audit:
            smp_by_pat.setdefault(row["patientId"], []).append(row)

    for pid, rows_p in smp_by_pat.items():
        first_sid = sorted({r["sampleId"] for r in rows_p})[0]
        rec = records.setdefault(pid, {})
        rec["SAMPLE_ID"] = first_sid
        for r in rows_p:
            if r["sampleId"] == first_sid:
                rec[r["clinicalAttributeId"]] = r["value"]

    # Deterministic row ordering by patientId
    sorted_pids = sorted(records.keys())
    full_df = pd.DataFrame([{"PATIENT_ID": pid, **records[pid]} for pid in sorted_pids])

    for api_col, clean_col in TCGA_API_TO_COL.items():
        full_df[clean_col] = pd.to_numeric(full_df.get(api_col), errors="coerce")

    flux_cols = list(TCGA_STD) + list(TCGA_UNC)
    finite_mask = np.ones(len(full_df), dtype=bool)
    for c in flux_cols:
        arr = full_df[c].to_numpy(dtype=np.float64)
        finite_mask &= np.isfinite(arr)

    complete = full_df.loc[finite_mask].reset_index(drop=True)
    flux_df = complete[flux_cols].astype(np.float64).copy()

    audit_cols = ["PATIENT_ID"] + [c for c in ("SAMPLE_ID", *TCGA_AUDIT_ATTRS) if c in complete.columns]
    audit_df = complete[audit_cols].copy()

    meta = {
        "source": f"TCGA PanCancer Atlas 2018 (Cell 2018) via cBioPortal API: {study_id}",
        "study_id": study_id,
        "raw_patient_file": pat_path.name,
        "raw_patient_sha256": sha256_file(pat_path),
        "raw_sample_file": smp_path.name,
        "raw_sample_sha256": sha256_file(smp_path),
        "n_total_patients": int(len(full_df)),
        "n_complete": int(len(flux_df)),
        "n_dropped_incomplete": int(len(full_df) - len(flux_df)),
        "imputation_policy": "NONE (strict complete-case filtering, UNIVERSAL_LOG compliant)",
        "unique_ratios": {
            c: round(float(flux_df[c].nunique()) / float(len(flux_df)), 4)
            for c in flux_cols
        },
        "subtype_counts": (
            audit_df["SUBTYPE"].value_counts(dropna=False).to_dict()
            if "SUBTYPE" in audit_df.columns
            else {}
        ),
    }
    return flux_df, audit_df, meta
