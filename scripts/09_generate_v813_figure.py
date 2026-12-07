"""Generate Publication Figure 10 (300 DPI): UNIVERSAL_LOG v8.12.0 vs v8.13.0 Paired Katz Boundary Guard Audit.

Panels:
  A. Paired M=199 IAAFT shift on canonical chronological residuals of longitudinal_null_ar1_n150 (phi=0.78):
     eliminates 100% of extreme p_min=0.005 false hits and doubles minimum BH-FDR q_min (0.140 -> 0.280).
  B. Paired M=199 IAAFT audit on longitudinal_epi_icu_usa: 6/56 pairs remain BH-FDR confirmed (q=0.0467)
     with zero Katz dependence while the Katz-only hit is honestly demoted (p=0.005 -> 0.040).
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
TABLES = ROOT / "results" / "tables"
AUDIT = ROOT / "results" / "audit"
FIGURES = ROOT / "results" / "figures"


def generate_fig10() -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TABLES / "longitudinal_v813_katz_paired_M199.csv")
    aud = json.loads((AUDIT / "v813_katz_longitudinal_audit.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.3,
    })

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.8), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14, left=0.09, right=0.97)
    fig.suptitle(
        "UNIVERSAL_LOG v8.13.0 (C7 Guard): Paired M=199 IAAFT Audit of Auto-Excluding Katz when |Autocorr1| > 0.50",
        fontsize=12.0,
        fontweight="bold",
        y=0.95,
    )

    # --- Panel A: Canonical time_idx on longitudinal_null_ar1_n150 (phi=0.78) ---
    ax = axes[0]
    ar1_canon = df[(df["system"] == "longitudinal_null_ar1_n150") & (df["is_canonical_control"])].copy()
    ar1_canon = ar1_canon.sort_values("p_maxT_v812").reset_index(drop=True)
    y_pos = np.arange(len(ar1_canon))
    h = 0.34

    ax.barh(y_pos - h / 2, ar1_canon["p_maxT_v812"], height=h, color="#d73027", alpha=0.85, label="v8.12.0 (Katz included)")
    ax.barh(y_pos + h / 2, ar1_canon["p_maxT_v813"], height=h, color="#4575b4", alpha=0.90, label="v8.13.0 (Katz auto-excluded, |r1|>0.50)")
    ax.axvline(0.03, color="#222222", ls="--", lw=1.3, label="Intra-pair alpha = 0.03")
    ax.axvline(0.005, color="#99000d", ls=":", lw=1.1, label="p_min floor = 0.005 (M=199)")

    for i, r in ar1_canon.iterrows():
        p12, p13 = float(r["p_maxT_v812"]), float(r["p_maxT_v813"])
        d12, d13 = str(r["driver_v812"]), str(r["driver_v813"])
        if d12 == "Katz":
            ax.text(
                max(p12, p13, 0.035) + 0.012,
                i,
                f"{p12:.3f} (Katz) -> {p13:.3f} ({d13})",
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color="#1a3a5c",
            )
        else:
            ax.text(
                max(p12, p13, 0.035) + 0.012,
                i,
                f"{p13:.3f} ({d13}, unchanged)",
                va="center",
                ha="left",
                fontsize=7.4,
                color="#555555",
            )

    ar1_meta = aud["by_system"]["longitudinal_null_ar1_n150"]
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"time -> {t}\n(r1={r1:.2f})" for t, r1 in zip(ar1_canon["target"], ar1_canon["residual_lag1_autocorr"])])
    ax.set_xlim(0.0, 0.92)
    ax.set_xlabel("Paired Intra-Pair p_maxT_global (M=199 identical IAAFT surrogates)")
    ax.set_title(
        f"A. H0 AR(1) Null (phi=0.78): 0/56 p=0.005 Hits & q_min {ar1_meta['v812_min_q_bh']:.2f} -> {ar1_meta['v813_min_q_bh']:.2f}"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", framealpha=0.94)

    # --- Panel B: Cross-System Paired Comparison (v8.12.0 vs v8.13.0) ---
    ax = axes[1]
    sys_items = [
        ("longitudinal_epi_icu_usa", "USA Epi/ICU\n(n=143)"),
        ("longitudinal_climate_earth_system", "Earth System\n(n=168)"),
        ("longitudinal_eeg_neurophysiology", "EEG 14-ch\n(n=180)"),
        ("longitudinal_null_ar1_n150", "H0 AR(1) Null\n(phi=0.78, n=150)"),
    ]
    x = np.arange(len(sys_items))
    w = 0.20

    v12_katz = [aud["by_system"][k]["v812_katz_driven_sig_pairs"] for k, _ in sys_items]
    v13_katz = [aud["by_system"][k]["v813_katz_driven_sig_pairs"] for k, _ in sys_items]
    v12_bh = [aud["by_system"][k]["v812_bh_fdr_05_count"] for k, _ in sys_items]
    v13_bh = [aud["by_system"][k]["v813_bh_fdr_05_count"] for k, _ in sys_items]

    b1 = ax.bar(x - 1.5 * w, v12_katz, width=w, color="#fdae61", edgecolor="#9c5600", lw=0.7, label="v8.12.0 Katz-driven sig. pairs")
    b2 = ax.bar(x - 0.5 * w, v13_katz, width=w, color="#fee090", edgecolor="#9c5600", lw=0.7, hatch="//", label="v8.13.0 Katz-driven sig. pairs")
    b3 = ax.bar(x + 0.5 * w, v12_bh, width=w, color="#d73027", label="v8.12.0 BH-FDR q <= 0.05 pairs")
    b4 = ax.bar(x + 1.5 * w, v13_bh, width=w, color="#1a9850", label="v8.13.0 BH-FDR q <= 0.05 pairs")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            if hv > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    hv + 0.16,
                    f"{int(hv)}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )

    ax.annotate(
        "6/56 BH-FDR confirmed\nwith 0 Katz dependence\n(Sevcik, GrassbergerProcaccia,\nPCA, BoxCounting, CorrD2)",
        xy=(0.30, 6.05),
        xytext=(0.52, 7.15),
        fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.30", "fc": "#eefaf1", "ec": "#1a9850", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#1a9850", "lw": 1.2},
    )
    ax.annotate(
        "EEG rotated pairs:\n|r1| <= 0.50, 0 BH-FDR",
        xy=(1.90, 5.05),
        xytext=(2.18, 5.65),
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fff8e7", "ec": "#b58900", "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": "#9c5600", "lw": 1.1},
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sys_items])
    ax.set_ylim(0, 9.8)
    ax.set_ylabel("Number of Directed Pairs (out of 56)")
    ax.set_title("B. Cross-System Impact: Zero Katz Dependence on Autocorrelated BH-FDR")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.8)

    out_path = FIGURES / "fig10_v813_katz_autocorr_audit.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[FIG10] Saved {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    generate_fig10()
