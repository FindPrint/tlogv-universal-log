"""Generate Publication Figure 9 (300 DPI): UNIVERSAL_LOG v8.12.0 Comparative Fixes & Real Longitudinal Benchmark.

Panels:
  A. v8.11.3 -> v8.12.0 quantitative improvements (Ising L=64 MV T0 recovery, cKDTree speedup,
     static-bug elimination, Theorem 2 boundary exactness).
  B. Real Longitudinal 3-layer detection & H0 AR(1) specificity profile (M=199 IAAFT + BH-FDR).
  C. Blind alignment on USA Epi/ICU surveillance (uncommon flux icu_to_hosp_severity_ratio T0=0.171,
     non-folded Grade A separating Pre-Omicron vs Omicron eras).
  D. Blind alignment on Earth-System Climate Observatory (NOAA/NASA/SILSO 1984-2026:
     multi-regime break at 2015 Q1 & non-folded Grade B CH4->CO2 slope break at 1763 ppb / 1998 Q2).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
AUDIT = ROOT / "results" / "audit"
FIGURES = ROOT / "results" / "figures"


def generate_fig09() -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    comp = json.loads((AUDIT / "v812_comparative_validation.json").read_text(encoding="utf-8"))
    summary = json.loads((AUDIT / "longitudinal_v812_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.26, top=0.91, bottom=0.07, left=0.07, right=0.97)
    fig.suptitle(
        "UNIVERSAL_LOG v8.12.0 — Comparative Upgrade Audit & Real Longitudinal Multivariate Benchmark (M=199 IAAFT)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )

    # --- Panel A: Ising L=64 Multivariate T0 Recovery (v8.11.3 vs v8.12.0) ---
    ax = axes[0, 0]
    df64 = pd.read_csv(DATA_PROC / "ising_classical_L64.csv")
    t64 = df64["temperature"].to_numpy()
    m64 = df64["magnetization"].to_numpy()
    chi64 = df64["susceptibility"].to_numpy()
    chi_norm = chi64 / np.max(chi64)

    ax.plot(t64, m64, color="#1f4e79", lw=2.0, label="Magnetization |m| (L=64)")
    ax.plot(t64, chi_norm, color="#d95f02", lw=1.6, ls="--", alpha=0.85, label="Susceptibility chi / max(chi)")

    mv_info = comp["fix5a_ising_L64_multivariate"]
    tc = mv_info["onsager_Tc"]
    t_old = mv_info["v8113_T0"]
    t_new = mv_info["v8120_T0"]
    ax.axvline(tc, color="#2ca02c", lw=2.0, ls="-", label=f"Onsager exact Tc = {tc:.3f}")
    ax.axvline(t_old, color="#d62728", lw=1.8, ls=":", label=f"v8.11.3 MV T0 = {t_old:.3f} (err {mv_info['v8113_abs_err']:.3f})")
    ax.axvline(t_new, color="#6a3d9a", lw=2.0, ls="-.", label=f"v8.12.0 MV T0 = {t_new:.3f} (err {mv_info['v8120_abs_err']:.3f})")
    ax.annotate(
        "8.5x error reduction\n(eta=0.10 variance floor)",
        xy=(t_new, 0.60),
        xytext=(2.50, 0.62),
        fontsize=8.2,
        fontweight="bold",
        color="#4b2670",
        arrowprops={"arrowstyle": "->", "color": "#6a3d9a", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f4eefc", "ec": "#6a3d9a", "lw": 0.9},
    )
    ax.annotate(
        "Plateau variance\ncollapse (idx=8)",
        xy=(t_old, 0.25),
        xytext=(1.76, 0.14),
        fontsize=8.0,
        color="#9c1a1a",
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fdecec", "ec": "#d62728", "lw": 0.8},
    )
    ax.set_title("A. v8.12.0 Fix Verification: Ising 2D L=64 Multivariate Recovery")
    ax.set_xlabel("Temperature T (J / kB)")
    ax.set_ylabel("Normalized Observable")
    ax.set_ylim(-0.05, 1.18)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # --- Panel B: 3-Layer Longitudinal Detection & H0 AR(1) Specificity Profile ---
    ax = axes[0, 1]
    sys_order = [
        ("longitudinal_epi_icu_usa", "USA Epi / ICU\n(OWID/CDC, n=143)"),
        ("longitudinal_climate_earth_system", "Earth System\n(NOAA/NASA, n=168)"),
        ("longitudinal_eeg_neurophysiology", "EEG 14-ch\n(UCI #264, n=180)"),
        ("longitudinal_null_ar1_n150", "H0 AR(1) Null\n(phi=0.78, n=150)"),
    ]
    ps = summary["per_system_summary"]
    labels = [lbl for _, lbl in sys_order]
    la_rates = [100.0 * ps[k]["layerA_grade_AB_rate"] for k, _ in sys_order]
    lb_rates = [100.0 * ps[k]["layerB_mv_confirmed_rate"] for k, _ in sys_order]
    lc_mt = [100.0 * ps[k]["layerC_maxT_sig_rate"] for k, _ in sys_order]
    lc_bh = [100.0 * ps[k]["layerC_bh_fdr_05_rate"] for k, _ in sys_order]

    x_pos = np.arange(len(sys_order))
    w = 0.19
    b1 = ax.bar(x_pos - 1.5 * w, la_rates, width=w, color="#2b83ba", label="Layer A: Grade A/B (%)")
    b2 = ax.bar(x_pos - 0.5 * w, lb_rates, width=w, color="#abdda4", edgecolor="#2d6a30", lw=0.7, label="Layer B: MV Confirmed (%)")
    b3 = ax.bar(x_pos + 0.5 * w, lc_mt, width=w, color="#fdae61", edgecolor="#9c5600", lw=0.7, label="Layer C: p_maxT <= 0.03 (%)")
    b4 = ax.bar(x_pos + 1.5 * w, lc_bh, width=w, color="#d7191c", label="Layer C: BH-FDR q <= 0.05 (%)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.5:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.2,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )

    ax.axhline(3.0, color="#666666", ls=":", lw=1.0, label="Nominal alpha = 3%")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Significant / Confirmed Rate (%)")
    ax.set_ylim(0, 82)
    ax.set_title("B. Real Longitudinal Benchmark (M=199 IAAFT) & AR(1) H0 Specificity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92, ncol=1)

    # --- Panel C: Blind Alignment on USA Epi / ICU Surveillance ---
    ax = axes[1, 0]
    df_epi = pd.read_csv(DATA_PROC / "longitudinal_epi_icu_usa.csv")
    df_epi_d = pd.read_csv(DATA_PROC / "longitudinal_epi_icu_usa_diagnostics.csv")
    ratio = df_epi["icu_to_hosp_severity_ratio"].to_numpy()
    deaths = df_epi["new_deaths_per_million"].to_numpy()
    wk_dates = pd.to_datetime(df_epi_d["week_start"])
    pre_om = wk_dates < pd.Timestamp("2022-01-10")

    ax.scatter(ratio[pre_om], deaths[pre_om], c="#1f78b4", s=26, alpha=0.82, label="Pre-Omicron era (Jul 2020 - Jan 2022)")
    ax.scatter(ratio[~pre_om], deaths[~pre_om], c="#e31a1c", s=26, alpha=0.82, marker="^", label="Omicron era (Jan 2022 - Apr 2023)")
    ax.axvline(0.171, color="#111111", lw=2.0, ls="--", label="Blind Grade A T0 = 0.171 (d = +2.81, fold=False)")

    ax.annotate(
        "Uncommon flux rotated as control:\nseparates clinical acuity eras\nblind (zero date labels)",
        xy=(0.171, 30),
        xytext=(0.103, 35),
        fontsize=7.9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff9e6", "ec": "#b58900", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 1.2},
    )
    ax.set_title("C. Real Clinical Surveillance (OWID/CDC USA): Blind Acuity Separation")
    ax.set_xlabel("Uncommon Flux: ICU / Hospitalized Ratio (icu_to_hosp_severity_ratio)")
    ax.set_ylabel("Weekly Deaths per Million (new_deaths_per_million)")
    ax.set_ylim(-3, 88)
    ax.set_xlim(0.098, 0.325)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92)

    # --- Panel D: Blind Alignment on Earth-System Climate Observatory ---
    ax = axes[1, 1]
    df_cl = pd.read_csv(DATA_PROC / "longitudinal_climate_earth_system.csv")
    yr = df_cl["year_decimal"].to_numpy()
    t_glb = df_cl["temp_anomaly_global_c"].to_numpy()
    nh_sh = df_cl["nh_sh_arctic_amplification_c"].to_numpy()
    ch4 = df_cl["ch4_global_ppb"].to_numpy()
    co2 = df_cl["co2_mlo_ppm"].to_numpy()

    ax.plot(yr, t_glb, color="#d95f02", lw=1.9, label="Global Temp Anomaly (NASA GISTEMP, C)")
    ax.plot(yr, nh_sh, color="#1b9e77", lw=1.6, alpha=0.85, label="Uncommon Flux: NH - SH Arctic Amp. (C)")
    ax.axvline(2015.125, color="#111111", lw=2.0, ls="--", label="Blind Multi-Regime Break: 2015 Q1")
    ax.axvspan(1998.2, 2006.8, color="#8da0cb", alpha=0.18, label="1998-2006 CH4 plateau (Grade B T0 = 1763 ppb)")
    ax.set_title("D. Real Earth-System Observatory (NOAA/NASA/SILSO, 1984-2026)")
    ax.set_xlabel("Year (Quarterly Complete-Case Alignment, n=168)")
    ax.set_ylabel("Temperature Anomaly / Gradient (deg C)")
    ax.set_ylim(-1.05, 1.85)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.94)

    # Clean inset in open lower-right whitespace showing CH4 -> CO2 Grade B slope_break at 1763.14 ppb (1998 Q2)
    inset = ax.inset_axes([0.56, 0.12, 0.41, 0.30])
    inset.set_facecolor("white")
    inset.plot(ch4, co2, color="#4e3d8c", lw=1.6)
    inset.axvline(1763.143, color="#d62728", lw=1.4, ls="--")
    inset.set_title(
        "Rotated CH4 -> CO2 (Grade B, fold=False)",
        fontsize=7.4,
        pad=3,
        fontweight="bold",
        bbox={"fc": "white", "ec": "none", "pad": 1.0},
    )
    inset.set_xlabel("CH4 (ppb)", fontsize=7.2, labelpad=1)
    inset.set_ylabel("CO2 (ppm)", fontsize=7.2, labelpad=1)
    inset.tick_params(labelsize=6.8)
    inset.grid(alpha=0.25)
    inset.text(1774, 348, "T0=1763\n(1998 Q2)", fontsize=6.9, color="#a50f15", fontweight="bold")

    out_path = FIGURES / "fig09_v812_longitudinal_benchmark.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG09] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    generate_fig09()
