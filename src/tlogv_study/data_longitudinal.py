"""Real Longitudinal Multivariate Time-Series Dataset Curators for TLogV v1.2.0 / UNIVERSAL_LOG v8.12.0.

Downloads and curates 3 real open-science longitudinal multivariate time series
from primary institutional servers (saving offline snapshots under
``data/raw/longitudinal/`` with SHA-256 provenance) plus 1 matched-autocorrelation
multivariate AR(1) longitudinal H0 negative control:

1. ``longitudinal_climate_earth_system`` (NOAA GML CO2 & CH4 + NASA GISTEMP GLB/NH/SH
   + SILSO Sunspots + NOAA PSL ONI, quarterly complete-case 1984-2024).
2. ``longitudinal_eeg_neurophysiology`` (UCI ML Repository #264 EEG Eye State,
   14-channel 128 Hz Emotiv continuous recording aggregated into uniform non-overlapping
   0.65 s chronological windows; ground-truth eye_state strictly withheld).
3. ``longitudinal_epi_icu_usa`` (Our World in Data / CDC / HHS weekly USA clinical
   surveillance trajectory: cases, hospitalizations, ICU, deaths + 3 uncommon acuity/
   velocity ratios; calendar dates stored in diagnostics file only).
4. ``longitudinal_null_ar1_n150`` (Stationary Cholesky-coupled AR(1) phi=0.78, rho=0.45,
   n=150 longitudinal H0 negative control).

Zero silent imputation: strict complete-case alignment only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED_DIR, DATA_RAW_DIR

RAW_LONG_DIR = DATA_RAW_DIR / "longitudinal"
USER_AGENT = "TLogV-Scientific-Audit/1.2 (reproducible-research)"

LONGITUDINAL_SPECS: Dict[str, Dict[str, Any]] = {
    "longitudinal_climate_earth_system": {
        "domain": "longitudinal_geophysics",
        "control": "year_decimal",
        "standard": [
            "year_decimal",
            "co2_mlo_ppm",
            "ch4_global_ppb",
            "temp_anomaly_global_c",
            "sunspot_number_silso",
        ],
        "uncommon": [
            "enso_oni_anomaly_c",
            "nh_sh_arctic_amplification_c",
            "co2_yoy_growth_ppm",
        ],
    },
    "longitudinal_eeg_neurophysiology": {
        "domain": "longitudinal_neurophysiology",
        "control": "time_sec",
        "standard": [
            "time_sec",
            "eeg_O1_occipital",
            "eeg_O2_occipital",
            "eeg_F3_frontal",
            "eeg_F4_frontal",
        ],
        "uncommon": [
            "occipital_frontal_gradient",
            "interhemispheric_asym_O1_O2",
            "spatial_dispersion_14ch",
        ],
    },
    "longitudinal_epi_icu_usa": {
        "domain": "longitudinal_epidemiology",
        "control": "week_index",
        "standard": [
            "week_index",
            "new_cases_per_million",
            "hosp_patients_per_million",
            "icu_patients_per_million",
            "new_deaths_per_million",
        ],
        "uncommon": [
            "icu_to_hosp_severity_ratio",
            "case_fatality_ratio_proxy",
            "log_growth_velocity",
        ],
    },
    "longitudinal_null_ar1_n150": {
        "domain": "longitudinal_null_h0",
        "control": "time_idx",
        "standard": [
            "time_idx",
            "ar1_std_1",
            "ar1_std_2",
            "ar1_std_3",
            "ar1_std_4",
        ],
        "uncommon": [
            "ar1_unc_1",
            "ar1_unc_2",
            "ar1_unc_3",
        ],
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_cached(url: str, dest: Path, force: bool = False) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or force:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        dest.write_bytes(data)
    return {
        "file": dest.relative_to(DATA_RAW_DIR.parent).as_posix(),
        "url": url,
        "bytes": int(dest.stat().st_size),
        "sha256": _sha256_file(dest),
    }


def _parse_noaa_co2(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#")
    df = df[["year", "month", "average"]].copy()
    df["average"] = pd.to_numeric(df["average"], errors="coerce")
    df.loc[df["average"] <= 0.0, "average"] = np.nan
    return df.rename(columns={"average": "co2_mlo_ppm"})


def _parse_noaa_ch4(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#")
    df = df[["year", "month", "average"]].copy()
    df["average"] = pd.to_numeric(df["average"], errors="coerce")
    df.loc[df["average"] <= 0.0, "average"] = np.nan
    return df.rename(columns={"average": "ch4_global_ppb"})


def _parse_nasa_gistemp(path: Path, col_name: str) -> pd.DataFrame:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df = pd.read_csv(path, skiprows=1)
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        yr = pd.to_numeric(r.get("Year"), errors="coerce")
        if not np.isfinite(yr):
            continue
        for m_idx, m_name in enumerate(months, start=1):
            val = pd.to_numeric(r.get(m_name), errors="coerce")
            rows.append({"year": int(yr), "month": m_idx, col_name: float(val) if np.isfinite(val) else np.nan})
    return pd.DataFrame(rows)


def _parse_silso_sunspots(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", header=None)
    out = pd.DataFrame({
        "year": pd.to_numeric(df[0], errors="coerce").astype("Int64"),
        "month": pd.to_numeric(df[1], errors="coerce").astype("Int64"),
        "sunspot_number_silso": pd.to_numeric(df[3], errors="coerce"),
    })
    out.loc[out["sunspot_number_silso"] < 0.0, "sunspot_number_silso"] = np.nan
    return out.dropna(subset=["year", "month"]).assign(
        year=lambda d: d["year"].astype(int),
        month=lambda d: d["month"].astype(int),
    )


def _parse_noaa_oni(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows: List[Dict[str, Any]] = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 13:
            continue
        try:
            yr = int(parts[0])
        except ValueError:
            continue
        if yr < 1900 or yr > 2100:
            continue
        for m_idx in range(1, 13):
            v = float(parts[m_idx])
            rows.append({
                "year": yr,
                "month": m_idx,
                "enso_oni_anomaly_c": np.nan if v <= -90.0 else v,
            })
    return pd.DataFrame(rows)


def build_climate_earth_system(force_download: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Curate real quarterly Earth-system longitudinal time series (NOAA + NASA + SILSO)."""
    sources = [
        _download_cached("https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv", RAW_LONG_DIR / "noaa_co2_mm_mlo.csv", force_download),
        _download_cached("https://gml.noaa.gov/webdata/ccgg/trends/ch4/ch4_mm_gl.csv", RAW_LONG_DIR / "noaa_ch4_mm_gl.csv", force_download),
        _download_cached("https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv", RAW_LONG_DIR / "nasa_gistemp_GLB.csv", force_download),
        _download_cached("https://data.giss.nasa.gov/gistemp/tabledata_v4/NH.Ts+dSST.csv", RAW_LONG_DIR / "nasa_gistemp_NH.csv", force_download),
        _download_cached("https://data.giss.nasa.gov/gistemp/tabledata_v4/SH.Ts+dSST.csv", RAW_LONG_DIR / "nasa_gistemp_SH.csv", force_download),
        _download_cached("https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.csv", RAW_LONG_DIR / "silso_sunspot_monthly.csv", force_download),
        _download_cached("https://psl.noaa.gov/data/correlation/oni.data", RAW_LONG_DIR / "noaa_oni.data", force_download),
    ]
    co2 = _parse_noaa_co2(RAW_LONG_DIR / "noaa_co2_mm_mlo.csv")
    ch4 = _parse_noaa_ch4(RAW_LONG_DIR / "noaa_ch4_mm_gl.csv")
    glb = _parse_nasa_gistemp(RAW_LONG_DIR / "nasa_gistemp_GLB.csv", "temp_anomaly_global_c")
    nh = _parse_nasa_gistemp(RAW_LONG_DIR / "nasa_gistemp_NH.csv", "temp_nh_c")
    sh = _parse_nasa_gistemp(RAW_LONG_DIR / "nasa_gistemp_SH.csv", "temp_sh_c")
    sn = _parse_silso_sunspots(RAW_LONG_DIR / "silso_sunspot_monthly.csv")
    oni = _parse_noaa_oni(RAW_LONG_DIR / "noaa_oni.data")

    m = co2.merge(ch4, on=["year", "month"], how="inner")
    for other in (glb, nh, sh, sn, oni):
        m = m.merge(other, on=["year", "month"], how="inner")
    m = m.dropna().sort_values(["year", "month"]).reset_index(drop=True)
    m["quarter"] = ((m["month"] - 1) // 3) + 1

    # Aggregate strictly complete 3-month quarters (no partial quarters)
    q_counts = m.groupby(["year", "quarter"]).size().reset_index(name="n_months")
    complete_q = q_counts[q_counts["n_months"] == 3][["year", "quarter"]]
    q = (
        m.merge(complete_q, on=["year", "quarter"], how="inner")
        .groupby(["year", "quarter"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["year", "quarter"])
        .reset_index(drop=True)
    )
    q["year_decimal"] = q["year"] + (q["quarter"] - 0.5) / 4.0
    q["nh_sh_arctic_amplification_c"] = q["temp_nh_c"] - q["temp_sh_c"]
    q["co2_yoy_growth_ppm"] = q["co2_mlo_ppm"] - q["co2_mlo_ppm"].shift(4)
    q = q.dropna().reset_index(drop=True)

    spec = LONGITUDINAL_SPECS["longitudinal_climate_earth_system"]
    cols = spec["standard"] + spec["uncommon"]
    df_main = q[cols].copy()
    df_diag = q[["year", "quarter", "year_decimal", "temp_nh_c", "temp_sh_c"]].copy()
    return df_main, df_diag, sources


def build_eeg_neurophysiology(force_download: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Curate real 14-channel longitudinal EEG recording (UCI ML #264, Roesler & Suendermann 2013)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00264/EEG%20Eye%20State.arff"
    dest = RAW_LONG_DIR / "uci_eeg_eye_state.arff"
    src_info = _download_cached(url, dest, force_download)

    attr_names: List[str] = []
    data_lines: List[str] = []
    in_data = False
    for raw_line in dest.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if low.startswith("@attribute"):
            parts = line.split()
            attr_names.append(parts[1].strip("'\""))
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            data_lines.append(line)

    raw_df = pd.read_csv(io.StringIO("\n".join(data_lines)), header=None, names=attr_names)
    for c in attr_names:
        raw_df[c] = pd.to_numeric(raw_df[c], errors="coerce")
    raw_df = raw_df.dropna().reset_index(drop=True)

    ch_cols = [c for c in attr_names if c != "eyeDetection"]
    fs_hz = 128.0
    n_bins = 180
    bin_size = len(raw_df) // n_bins
    trimmed = raw_df.iloc[: n_bins * bin_size].copy()
    trimmed["bin_id"] = np.repeat(np.arange(n_bins), bin_size)

    # Robust non-overlapping chronological window median (eliminates single-sample ADC spikes cleanly)
    agg_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    for bid, grp in trimmed.groupby("bin_id", sort=True):
        med = grp[ch_cols].median()
        o1 = float(med["O1"])
        o2 = float(med["O2"])
        f3 = float(med["F3"])
        f4 = float(med["F4"])
        ch_vals = med.to_numpy(dtype=float)
        # Robust spatial dispersion across all 14 electrodes (IQR / 1.349)
        q75, q25 = np.percentile(ch_vals, [75, 25])
        spatial_disp = float((q75 - q25) / 1.349)
        t_sec = float((int(bid) + 0.5) * bin_size / fs_hz)
        agg_rows.append({
            "time_sec": t_sec,
            "eeg_O1_occipital": o1,
            "eeg_O2_occipital": o2,
            "eeg_F3_frontal": f3,
            "eeg_F4_frontal": f4,
            "occipital_frontal_gradient": 0.5 * (o1 + o2) - 0.5 * (f3 + f4),
            "interhemispheric_asym_O1_O2": o1 - o2,
            "spatial_dispersion_14ch": spatial_disp,
        })
        eye_frac = float(grp["eyeDetection"].mean())
        diag_rows.append({
            "bin_id": int(bid),
            "time_sec": t_sec,
            "eye_closed_fraction": eye_frac,
            "eye_closed_majority": int(eye_frac >= 0.5),
            "n_samples_in_bin": int(len(grp)),
        })

    spec = LONGITUDINAL_SPECS["longitudinal_eeg_neurophysiology"]
    df_main = pd.DataFrame(agg_rows)[spec["standard"] + spec["uncommon"]]
    df_diag = pd.DataFrame(diag_rows)
    return df_main, df_diag, [src_info]


def build_epi_icu_usa(force_download: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Curate real weekly USA clinical-epidemiological surveillance (OWID / CDC / HHS)."""
    url = "https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv"
    dest = RAW_LONG_DIR / "owid_covid_usa_raw.csv"
    RAW_LONG_DIR.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        "country",
        "date",
        "new_cases_per_million",
        "hosp_patients_per_million",
        "icu_patients_per_million",
        "new_deaths_per_million",
    ]
    if not dest.exists() or force_download:
        # Stream OWID compact CSV and extract only United States rows cleanly (low RAM!)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp:
            text_stream = io.TextIOWrapper(resp, encoding="utf-8", errors="replace", newline="")
            reader = csv.DictReader(text_stream)
            with dest.open("w", encoding="utf-8", newline="") as out_f:
                writer = csv.DictWriter(out_f, fieldnames=keep_cols)
                writer.writeheader()
                for row in reader:
                    if row.get("country") == "United States":
                        writer.writerow({k: row.get(k, "") for k in keep_cols})

    src_info = {
        "file": dest.relative_to(DATA_RAW_DIR.parent).as_posix(),
        "url": url,
        "filter": "country == 'United States'",
        "bytes": int(dest.stat().st_size),
        "sha256": _sha256_file(dest),
    }

    raw = pd.read_csv(dest)
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    num_cols = [
        "new_cases_per_million",
        "hosp_patients_per_million",
        "icu_patients_per_million",
        "new_deaths_per_million",
    ]
    for c in num_cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    # Complete-case window where hospital & ICU surveillance is active (2020-07-15 to 2023-05-01)
    sub = raw.dropna(subset=["date"] + num_cols).sort_values("date").reset_index(drop=True)
    sub = sub[(sub["date"] >= "2020-07-19") & (sub["date"] <= "2023-04-30")].copy()
    sub["week_start"] = sub["date"].dt.to_period("W-SUN").apply(lambda p: p.start_time)

    # Aggregate complete 7-day weeks only
    wk_counts = sub.groupby("week_start").size().reset_index(name="n_days")
    full_wks = wk_counts[wk_counts["n_days"] == 7][["week_start"]]
    wk = (
        sub.merge(full_wks, on="week_start", how="inner")
        .groupby("week_start", as_index=False)
        .agg({
            "new_cases_per_million": "sum",
            "hosp_patients_per_million": "mean",
            "icu_patients_per_million": "mean",
            "new_deaths_per_million": "sum",
        })
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    # Keep positive cases/hosp weeks for strictly well-defined ratios
    wk = wk[(wk["hosp_patients_per_million"] > 1.0) & (wk["new_cases_per_million"] > 1.0)].reset_index(drop=True)
    wk["icu_to_hosp_severity_ratio"] = wk["icu_patients_per_million"] / wk["hosp_patients_per_million"]
    wk["case_fatality_ratio_proxy"] = wk["new_deaths_per_million"] / (wk["new_cases_per_million"] + 1.0)
    wk["log_growth_velocity"] = np.log((wk["new_cases_per_million"] + 1.0) / (wk["new_cases_per_million"].shift(1) + 1.0))
    wk = wk.dropna().reset_index(drop=True)
    wk["week_index"] = np.arange(len(wk), dtype=float)

    spec = LONGITUDINAL_SPECS["longitudinal_epi_icu_usa"]
    df_main = wk[spec["standard"] + spec["uncommon"]].copy()
    df_diag = wk[["week_index", "week_start"]].copy()
    df_diag["week_start"] = df_diag["week_start"].dt.strftime("%Y-%m-%d")
    return df_main, df_diag, [src_info]


def build_null_ar1_longitudinal(n: int = 150, phi: float = 0.78, rho: float = 0.45, seed: int = 4200) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Build stationary Cholesky-coupled multivariate AR(1) longitudinal H0 control."""
    rng = np.random.default_rng(int(seed))
    k = 7
    burn = 200
    cov = np.full((k, k), float(rho), dtype=float)
    np.fill_diagonal(cov, 1.0)
    chol = np.linalg.cholesky(cov)
    z = rng.normal(0.0, 1.0, size=(n + burn, k)) @ chol.T
    x = np.zeros_like(z)
    scale = float(np.sqrt(1.0 - phi * phi))
    x[0] = z[0]
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + scale * z[t]
    obs = x[burn:]

    spec = LONGITUDINAL_SPECS["longitudinal_null_ar1_n150"]
    flux_cols = spec["standard"][1:] + spec["uncommon"]
    data: Dict[str, Any] = {"time_idx": np.arange(n, dtype=float)}
    for j, col in enumerate(flux_cols):
        data[col] = obs[:, j]
    df_main = pd.DataFrame(data)[spec["standard"] + spec["uncommon"]]
    df_diag = pd.DataFrame({"time_idx": np.arange(n, dtype=float), "true_phi": phi, "true_rho": rho, "seed": seed})
    src_info = [{
        "file": "synthetic_stationary_ar1_control",
        "generator": f"Cholesky multivariate AR(1), phi={phi}, rho={rho}, n={n}, seed={seed}",
        "bytes": 0,
        "sha256": "synthetic",
    }]
    return df_main, df_diag, src_info


def build_all_longitudinal_datasets(force_download: bool = False) -> Dict[str, Any]:
    """Download, curate, and save all 4 longitudinal datasets + provenance manifest."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RAW_LONG_DIR.mkdir(parents=True, exist_ok=True)

    builders = {
        "longitudinal_climate_earth_system": lambda: build_climate_earth_system(force_download=force_download),
        "longitudinal_eeg_neurophysiology": lambda: build_eeg_neurophysiology(force_download=force_download),
        "longitudinal_epi_icu_usa": lambda: build_epi_icu_usa(force_download=force_download),
        "longitudinal_null_ar1_n150": lambda: build_null_ar1_longitudinal(),
    }

    manifest: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "version": "1.2.0-longitudinal",
        "systems": {},
    }
    for name, fn in builders.items():
        df_main, df_diag, sources = fn()
        p_main = DATA_PROCESSED_DIR / f"{name}.csv"
        p_diag = DATA_PROCESSED_DIR / f"{name}_diagnostics.csv"
        df_main.to_csv(p_main, index=False)
        df_diag.to_csv(p_diag, index=False)
        spec = LONGITUDINAL_SPECS[name]
        manifest["systems"][name] = {
            "domain": spec["domain"],
            "control": spec["control"],
            "standard_fluxes": spec["standard"],
            "uncommon_fluxes": spec["uncommon"],
            "n_rows": int(len(df_main)),
            "n_cols": int(df_main.shape[1]),
            "processed_csv": p_main.relative_to(DATA_PROCESSED_DIR.parent.parent).as_posix(),
            "processed_sha256": _sha256_file(p_main),
            "diagnostics_csv": p_diag.relative_to(DATA_PROCESSED_DIR.parent.parent).as_posix(),
            "raw_sources": sources,
        }
        print(
            f"[LONGITUDINAL] {name:34s} | n={len(df_main):4d} | cols={df_main.shape[1]} | "
            f"sha256={manifest['systems'][name]['processed_sha256'][:12]}...",
            flush=True,
        )

    man_path = DATA_PROCESSED_DIR / "longitudinal_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
