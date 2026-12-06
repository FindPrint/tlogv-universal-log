"""Publication-Grade (300 DPI) Figure Generator for the TLogV White Paper."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from .config import (
    AUDIT_DIR,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    ONSAGER_TC_2D_ISING,
    PFEUTY_GC_1D_TFIM,
    SYSTEM_SPECS,
    TABLES_DIR,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfbfd",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

SHORT_FLUX: Dict[str, str] = {
    "temperature": "T",
    "magnetization": "|M|",
    "energy": "E",
    "susceptibility": "chi",
    "heat_capacity": "Cv",
    "binder_cumulant": "U4*",
    "cluster_shannon_entropy": "H_cl*",
    "cross_susceptibility": "chi_EM*",
    "transverse_field": "g",
    "ground_energy_density": "e0",
    "energy_gap_parity": "Gap1",
    "transverse_mag": "mx",
    "zz_rms_order": "mz_rms",
    "entanglement_entropy": "S_vN*",
    "fidelity_susceptibility": "chi_F*",
    "concurrence_nn": "Conc*",
    "mean_radius": "Rad",
    "mean_texture": "Tex",
    "mean_compactness": "Comp",
    "mean_concavity": "Concav",
    "mean_smoothness": "Smooth",
    "mean_fractal_dimension": "FD*",
    "isoperimetric_quotient": "IsoQ*",
    "pleomorphism_area_ratio": "Pleo*",
    "age_at_diagnosis": "Age",
    "os_months": "OS",
    "fraction_genome_altered": "FGA",
    "tmb_nonsynonymous": "TMB",
    "aneuploidy_score": "Aneu",
    "buffa_hypoxia_score": "Hypox*",
    "msi_mantis_score": "MSI*",
    "tbl_score": "TBL*",
    "std_axis_0": "Axis0",
    "std_flux_1": "Std1",
    "std_flux_2": "Std2",
    "std_flux_3": "Std3",
    "std_flux_4": "Std4",
    "unc_flux_1": "Unc1*",
    "unc_flux_2": "Unc2*",
    "unc_flux_3": "Unc3*",
}


def _short(name: str) -> str:
    return SHORT_FLUX.get(name, name[:8])


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fig01_physics_validation() -> Path:
    """Fig 1: Exact physics validation for Classical 2D Ising (L=16,32,64) & Quantum 1D TFIM (N=8,10,12)."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    colors_c = ["#4c72b0", "#dd8452", "#c44e52"]
    colors_q = ["#55a868", "#8172b3", "#2b5c8f"]

    # Row 1: Classical 2D Ising
    for idx, L in enumerate((16, 32, 64)):
        df = pd.read_csv(DATA_PROCESSED_DIR / f"ising_classical_L{L}.csv")
        T = df["temperature"]
        axes[0, 0].plot(T, df["magnetization"], label=f"L={L}", color=colors_c[idx], lw=1.8)
        axes[0, 1].plot(T, df["binder_cumulant"], label=f"L={L} (U4*)", color=colors_c[idx], lw=1.8)
        axes[0, 2].plot(T, df["cluster_shannon_entropy"], label=f"H_clust* L={L}", color=colors_c[idx], lw=1.8)
        if idx == 2:
            axes[0, 2].plot(T, df["cross_susceptibility"] / df["cross_susceptibility"].max() * df["cluster_shannon_entropy"].max(),
                            ls="--", color="#111111", lw=1.2, alpha=0.75, label="chi_EM* (norm., L=64)")

    for j, (title, ylab) in enumerate([
        ("Ising 2D Classique : Parametre d'ordre <|M|>", "<|M|>"),
        ("Flux peu commun : Cumulant de Binder U4*", "U4 = 1 - <M4>/(3<M2>^2)"),
        ("Flux peu communs : Entropie clusters H_cl* & chi_EM*", "H_clust (nats)"),
    ]):
        axes[0, j].axvline(ONSAGER_TC_2D_ISING, color="black", ls=":", lw=1.4, label=f"Tc Onsager={ONSAGER_TC_2D_ISING:.3f}")
        axes[0, j].set_title(title)
        axes[0, j].set_xlabel("Temperature T")
        axes[0, j].set_ylabel(ylab)
        axes[0, j].legend(frameon=True, fontsize=7.5)

    # Row 2: Quantum 1D TFIM (N=8, 10, 12, 14)
    colors_q = ["#55a868", "#8172b3", "#2b5c8f", "#1b365d"]
    for idx, N in enumerate((8, 10, 12, 14)):
        df = pd.read_csv(DATA_PROCESSED_DIR / f"ising_quantum_N{N}.csv")
        g = df["transverse_field"]
        axes[1, 0].plot(g, df["zz_rms_order"], label=f"N={N} (mz_rms)", color=colors_q[idx], lw=1.7)
        axes[1, 0].plot(g, df["energy_gap_parity"] / 3.0, ls="--", color=colors_q[idx], lw=1.0, alpha=0.65)
        axes[1, 1].plot(g, df["entanglement_entropy"], label=f"S_vN* N={N}", color=colors_q[idx], lw=1.7)
        axes[1, 2].plot(g, df["fidelity_susceptibility"], label=f"chi_F* N={N}", color=colors_q[idx], lw=1.7)

    # Add concurrence curve on secondary axis of panel (1,1) for N=14
    df14 = pd.read_csv(DATA_PROCESSED_DIR / "ising_quantum_N14.csv")
    ax_conc = axes[1, 1].twinx()
    ax_conc.plot(df14["transverse_field"], df14["concurrence_nn"], color="#c44e52", ls="-.", lw=1.5, label="Concurrence* (N=14)")
    ax_conc.set_ylabel("Concurrence C(rho_01)", color="#c44e52")
    ax_conc.tick_params(axis="y", labelcolor="#c44e52")
    ax_conc.grid(False)

    for j, (title, ylab) in enumerate([
        ("Ising 1D Quantique TFIM : Ordre mz_rms & Gap/3", "mz_rms (plein) / Gap1/3 (tiret)"),
        ("Flux peu communs : Intrication S_vN* & Concurrence*", "S_vN(N/2) (nats)"),
        ("Flux peu commun : Susceptibilite de fidelite chi_F*", "chi_F(g)"),
    ]):
        axes[1, j].axvline(PFEUTY_GC_1D_TFIM, color="black", ls=":", lw=1.4, label="gc Pfeuty=1.000")
        axes[1, j].set_title(title)
        axes[1, j].set_xlabel("Champ transverse g / J")
        axes[1, j].set_ylabel(ylab)
        axes[1, j].legend(loc="upper right", frameon=True, fontsize=7.5)

    fig.suptitle("Validation Physique Exacte : Ising 2D Classique (Swendsen-Wang) & Ising 1D Quantique TFIM (ED)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "fig01_physics_validation_ising.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig02_rotation_grade_heatmaps(df_a: pd.DataFrame) -> Path:
    """Fig 2: 8x8 Exhaustive Control x Target Grade & |Cohen's d| Rotation Heatmaps."""
    showcase = [
        ("ising_classical_L64", "Ising 2D Classique (L=64)"),
        ("ising_quantum_N12", "Ising 1D Quantique TFIM (N=12)"),
        ("cancer_wdbc_morphometry", "Cancer Sein WDBC (n=569)"),
        ("cancer_tcga_coadread", "Cancer Colorectal TCGA-COADREAD (n=343)"),
        ("cancer_tcga_brca", "Cancer Sein TCGA-BRCA (n=976)"),
        ("null_gaussian_n80", "Controle Negatif H0 (n=80)"),
    ]
    grade_to_num = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.0}
    cmap = matplotlib.colors.ListedColormap(["#e8ecef", "#f7dc6f", "#5dade2", "#1e8449"])
    cmap.set_bad("#cfd8dc")

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.2))
    for ax, (sid, title) in zip(axes.ravel(), showcase):
        spec = SYSTEM_SPECS[sid]
        fluxes = list(spec.all_fluxes)
        sub = df_a[df_a["system_id"] == sid].set_index(["control", "target"])
        mat = np.full((8, 8), np.nan)
        txt = [["" for _ in range(8)] for _ in range(8)]
        for i, c in enumerate(fluxes):
            for j, y in enumerate(fluxes):
                if i == j:
                    txt[i][j] = "—"
                    continue
                row = sub.loc[(c, y)]
                g = str(row["grade"])
                mat[i, j] = grade_to_num.get(g, 0.0)
                dval = row["cohen_d"]
                dstr = f"{abs(dval):.1f}" if pd.notna(dval) and math.isfinite(dval) else ""
                txt[i][j] = f"{g}\n{dstr}"

        ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="equal")
        labels = [_short(f) for f in fluxes]
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(labels, rotation=40, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Cible (Target) [* = flux peu commun]")
        ax.set_ylabel("Axe de Controle (Control)")
        ax.set_title(title)
        ax.grid(False)
        # Boundary separating 5 standard fluxes from 3 uncommon fluxes
        ax.axhline(4.5, color="#111111", lw=2.0, ls="--")
        ax.axvline(4.5, color="#111111", lw=2.0, ls="--")
        for i in range(8):
            for j in range(8):
                val = mat[i, j]
                col_txt = "white" if (not np.isnan(val) and val >= 2.5) else "#111111"
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.8, color=col_txt, fontweight="bold" if val == 3.0 else "normal")

    patches = [
        mpatches.Patch(color="#1e8449", label="Grade A (Seuil confirme robuste)"),
        mpatches.Patch(color="#5dade2", label="Grade B (Seuil confirme)"),
        mpatches.Patch(color="#f7dc6f", label="Grade C (Candidat / plafonne)"),
        mpatches.Patch(color="#e8ecef", label="Grade D (Falsifie / nul)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=True)
    fig.suptitle("Rotation Exhaustive Controle x Cible (56 couples/systeme) : Grades UNIVERSAL_LOG & |d de Cohen|", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "fig02_rotation_grade_heatmaps.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig03_contextual_grammar_heatmaps(df_c: pd.DataFrame) -> Path:
    """Fig 3: 8x8 Control x Target Contextual Tension Grammar (TG-29 FULL) Verdict Heatmaps."""
    showcase = [
        ("ising_classical_L64", "Ising 2D Classique (L=64)"),
        ("ising_quantum_N12", "Ising 1D Quantique TFIM (N=12)"),
        ("cancer_wdbc_morphometry", "Cancer Sein WDBC (n=569)"),
        ("cancer_tcga_coadread", "Cancer Colorectal TCGA-COADREAD"),
        ("cancer_tcga_luad", "Cancer Poumon TCGA-LUAD"),
        ("null_gaussian_n80", "Controle Negatif H0 (n=80)"),
    ]
    v_map = {
        "LINEAR_OR_STOCHASTIC_NULL": 0.0,
        "INSUFFICIENT_VALID_SURROGATES": 1.0,
        "DIM_ANOMALY_VS_SURROGATE": 2.0,
        "NONLINEAR_STRUCTURE": 3.0,
    }
    v_short = {
        "LINEAR_OR_STOCHASTIC_NULL": "NULL",
        "INSUFFICIENT_VALID_SURROGATES": "INSUF",
        "DIM_ANOMALY_VS_SURROGATE": "DIM",
        "NONLINEAR_STRUCTURE": "NL",
    }
    cmap = matplotlib.colors.ListedColormap(["#edf2f7", "#cbd5e0", "#f6ad55", "#9b2c2c"])
    cmap.set_bad("#d6dce5")

    full_c = df_c[df_c["subset_id"] == "FULL"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.2))
    for ax, (sid, title) in zip(axes.ravel(), showcase):
        spec = SYSTEM_SPECS[sid]
        fluxes = list(spec.all_fluxes)
        sub = full_c[full_c["system_id"] == sid].set_index(["control", "target"])
        mat = np.full((8, 8), np.nan)
        txt = [["" for _ in range(8)] for _ in range(8)]
        for i, c in enumerate(fluxes):
            for j, y in enumerate(fluxes):
                if i == j:
                    txt[i][j] = "—"
                    continue
                row = sub.loc[(c, y)]
                v = str(row["verdict_tg29"])
                mat[i, j] = v_map.get(v, 0.0)
                gap = row["tg29_tension_gap"]
                gstr = f"{gap:+.1f}" if pd.notna(gap) and math.isfinite(gap) else ""
                txt[i][j] = f"{v_short.get(v, '?')}\n{gstr}"

        ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="equal")
        labels = [_short(f) for f in fluxes]
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(labels, rotation=40, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("Cible (Target) [* = flux peu commun]")
        ax.set_ylabel("Axe de Controle (Tri Reel)")
        ax.set_title(title)
        ax.grid(False)
        ax.axhline(4.5, color="#111111", lw=2.0, ls="--")
        ax.axvline(4.5, color="#111111", lw=2.0, ls="--")
        for i in range(8):
            for j in range(8):
                val = mat[i, j]
                col_txt = "white" if (not np.isnan(val) and val >= 2.5) else "#111111"
                ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.6, color=col_txt, fontweight="bold" if val == 3.0 else "normal")

    patches = [
        mpatches.Patch(color="#9b2c2c", label="NL = NONLINEAR_STRUCTURE (p_PermEn <= 0.03)"),
        mpatches.Patch(color="#f6ad55", label="DIM = DIM_ANOMALY_VS_SURROGATE (p_Levina <= 0.03)"),
        mpatches.Patch(color="#cbd5e0", label="INSUF = INSUFFICIENT_VALID_SURROGATES"),
        mpatches.Patch(color="#edf2f7", label="NULL = LINEAR_OR_STOCHASTIC_NULL"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), frameon=True)
    fig.suptitle("Grammaire de Tension Contextuelle TG-29 (IAAFT M=33, Ensemble FULL) : Verdicts & Tension Gap sous Rotation Reelle", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "fig03_contextual_grammar_heatmaps.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig04_remove_ablation(df_rem: pd.DataFrame, audit: Dict) -> Path:
    """Fig 4: Leave-One-Out ('Enlever') Ablation Verdict Transformation Landscape."""
    fig = plt.figure(figsize=(15.0, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.38, wspace=0.25)

    # Panel A: System-level Remove-One change rate (TG-29 & TG-4) vs H0 Null
    ax_a = fig.add_subplot(gs[0, :])
    sys_rows = audit["H3_remove_ablation"]["by_system"]
    sids = [r["system_id"] for r in sys_rows]
    x = np.arange(len(sids))
    r29 = [r["tg29_change_rate"] * 100.0 for r in sys_rows]
    r4 = [r["tg4_change_rate"] * 100.0 for r in sys_rows]
    null_29 = audit["H3_remove_ablation"]["null_baseline"]["tg29_change_rate"] * 100.0
    null_4 = audit["H3_remove_ablation"]["null_baseline"]["tg4_change_rate"] * 100.0

    # Wilson 95% error bars for TG-29
    ci29_lo, ci29_hi = [], []
    for r in sys_rows:
        lo, hi = _wilson_ci(r["tg29_changed_count"], r["n_transitions"])
        ci29_lo.append(max(0.0, r["tg29_change_rate"] * 100.0 - lo * 100.0))
        ci29_hi.append(max(0.0, hi * 100.0 - r["tg29_change_rate"] * 100.0))

    w = 0.36
    ax_a.bar(x - w / 2, r29, w, yerr=[ci29_lo, ci29_hi], capsize=3, color="#2b5c8f", label="TG-29 (29 agents IAAFT, IC95% Wilson)")
    ax_a.bar(x + w / 2, r4, w, color="#dd8452", alpha=0.88, label="TG-4 (4 ancres perm. blocs)")
    ax_a.axhline(null_29, color="#2b5c8f", ls="--", lw=1.3, label=f"Ligne H0 Null TG-29 ({null_29:.1f}%)")
    ax_a.axhline(null_4, color="#dd8452", ls=":", lw=1.3, label=f"Ligne H0 Null TG-4 ({null_4:.1f}%)")

    for i, r in enumerate(sys_rows):
        q = r.get("tg29_q_bh_vs_null", float("nan"))
        if pd.notna(q) and q < 0.001:
            star = "***"
        elif pd.notna(q) and q < 0.01:
            star = "**"
        elif pd.notna(q) and q < 0.05:
            star = "*"
        else:
            star = ""
        if star:
            ax_a.text(x[i] - w / 2, r29[i] + ci29_hi[i] + 1.0, star, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#9b2c2c")

    ax_a.set_ylim(0, 56)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([s.replace("ising_", "").replace("cancer_", "") for s in sids], rotation=22, ha="right")
    ax_a.set_ylabel("Taux de transformation de verdict (%)")
    ax_a.set_title("A. Ablation Leave-One-Out (336 rotations Controle x Cible / systeme) : Taux de Basculement de Verdict vs H0 Null (* q_BH<0.05, ** <0.01, *** <0.001)")
    ax_a.legend(ncol=2, frameon=True)

    # Panel B & C: Per-flux ablation importance in Ising (L64 & N12) and Cancers (WDBC & COADREAD)
    for ax_p, pair_sids, panel_title in [
        (fig.add_subplot(gs[1, 0]), ["ising_classical_L64", "ising_quantum_N12"], "B. Importance par Flux Retire : Ising Classique (L=64) & Quantique (N=12)"),
        (fig.add_subplot(gs[1, 1]), ["cancer_wdbc_morphometry", "cancer_tcga_coadread"], "C. Importance par Flux Retire : Cancers WDBC & TCGA-COADREAD"),
    ]:
        sub = df_rem[df_rem["system_id"].isin(pair_sids)]
        grp = (
            sub.groupby(["system_id", "removed_flux", "removed_flux_type"], as_index=False)["tg29_changed"]
            .mean()
            .sort_values(["system_id", "tg29_changed"], ascending=[True, True])
        )
        labels_p = [f"{r.system_id.split('_')[-1]}: {_short(r.removed_flux)}" for r in grp.itertuples()]
        vals_p = grp["tg29_changed"].to_numpy() * 100.0
        cols_p = ["#9b2c2c" if t == "uncommon" else "#4c72b0" for t in grp["removed_flux_type"]]
        y_pos = np.arange(len(labels_p))
        ax_p.barh(y_pos, vals_p, color=cols_p, alpha=0.9)
        ax_p.set_yticks(y_pos)
        ax_p.set_yticklabels(labels_p, fontsize=7.8)
        ax_p.set_xlabel("Taux de changement de verdict TG-29 (%)")
        ax_p.set_title(panel_title)
        ax_p.legend(
            handles=[
                mpatches.Patch(color="#4c72b0", label="Flux Standard"),
                mpatches.Patch(color="#9b2c2c", label="Flux Peu Commun (*)"),
            ],
            loc="lower right",
            fontsize=7.8,
        )

    fig.suptitle("Ablation Exhaustive 'Enlever' (FULL -> REMOVE_f) sur Chaque Flux et Toutes les Rotations", fontsize=12.5, fontweight="bold", y=1.01)
    out = FIGURES_DIR / "fig04_remove_one_ablation_landscape.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig05_add_uncommon_impact(df_add_ctx: pd.DataFrame, df_add_unl: pd.DataFrame, audit: Dict) -> Path:
    """Fig 5: Forward Augmentation ('Ajouter') Impact of Uncommon Fluxes onto Standard Baseline."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    # Panel A: Context transformation rate STD_BASELINE -> ADD_1 vs STD_BASELINE -> FULL
    sys_rows = audit["H4_add_uncommon"]["by_system"]
    sids = [r["system_id"] for r in sys_rows]
    x = np.arange(len(sids))
    r_add1 = [r["add1_tg29_change_rate"] * 100.0 for r in sys_rows]
    r_all3 = [r["add_all3_tg29_change_rate"] * 100.0 for r in sys_rows]
    w = 0.38
    axes[0].bar(x - w / 2, r_add1, w, color="#2e86ab", label="Ajout 1 flux peu commun (ADD_u)")
    axes[0].bar(x + w / 2, r_all3, w, color="#a23b72", label="Ajout cumule 3 flux peu communs (FULL)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace("ising_", "").replace("cancer_", "") for s in sids], rotation=38, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Verdicts modifies sur couples standards (%)")
    axes[0].set_title("A. Reconfiguration des Couples Standards\napres Ajout de Flux Peu Communs")
    axes[0].legend(fontsize=7.5)

    # Panel B: Median Delta R^2_context gained by adding all 3 uncommon fluxes
    dr2 = [r["add_all3_median_delta_r2"] for r in sys_rows]
    bar_cols = ["#c44e52" if SYSTEM_SPECS[s].domain == "cancer" else ("#55a868" if SYSTEM_SPECS[s].domain == "ising_quantum" else ("#4c72b0" if SYSTEM_SPECS[s].domain == "ising_classical" else "#888888")) for s in sids]
    axes[1].bar(x, dr2, color=bar_cols, alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace("ising_", "").replace("cancer_", "") for s in sids], rotation=38, ha="right", fontsize=7.5)
    axes[1].set_ylabel("Mediane Delta R2_contexte (FULL - STD)")
    axes[1].set_title("B. Gain de Variance Lineaire Expliquee\npar les 3 Flux Peu Communs")

    # Panel C: Grade A/B rate on standard-only pairs vs pairs involving uncommon fluxes (Control or Target)
    g_std = [r["grade_AB_rate_std_only_pairs"] * 100.0 for r in sys_rows]
    g_unc = [r["grade_AB_rate_involving_uncommon"] * 100.0 for r in sys_rows]
    axes[2].bar(x - w / 2, g_std, w, color="#4c72b0", label="Couples std -> std")
    axes[2].bar(x + w / 2, g_unc, w, color="#e67e22", label="Couples impliquant >=1 flux peu commun")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([s.replace("ising_", "").replace("cancer_", "") for s in sids], rotation=38, ha="right", fontsize=7.5)
    axes[2].set_ylim(0, 37)
    axes[2].set_ylabel("Taux de seuils confirmes Grade A/B (%)")
    axes[2].set_title("C. Degagement de Regimes Grade A/B\npar les Flux Peu Communs")
    axes[2].legend(fontsize=7.5)

    fig.suptitle("Ablation Forward 'Ajouter' (STD_BASELINE -> ADD_u -> FULL) : Apport Scientifique des Flux Peu Communs", fontsize=12.2, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = FIGURES_DIR / "fig05_add_one_uncommon_impact.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig06_cancer_and_audit(audit: Dict) -> Path:
    """Fig 6: External Oncology Ground-Truth Validation + Surrogate & Tie Audits."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

    # Panel A: WDBC blind T0 vs benign/malignant
    wdbc_rows = audit["H6_clinical_ground_truth"]["wdbc_malignancy_validation"]
    ctrls_w = [_short(r["control"]) for r in wdbc_rows]
    lo_w = [r["malignancy_rate_below_T0"] * 100.0 for r in wdbc_rows]
    hi_w = [r["malignancy_rate_above_T0"] * 100.0 for r in wdbc_rows]
    xw = np.arange(len(ctrls_w))
    axes[0, 0].bar(xw - 0.18, lo_w, 0.35, color="#5dade2", label="Sous T0 aveugle")
    axes[0, 0].bar(xw + 0.18, hi_w, 0.35, color="#c0392b", label="Au-dessus T0 aveugle")
    for i, r in enumerate(wdbc_rows):
        axes[0, 0].text(xw[i], max(lo_w[i], hi_w[i]) + 2.5, f"BalAcc={r['balanced_accuracy']*100:.1f}%\np={r['fisher_p']:.1e}", ha="center", fontsize=7.5)
    axes[0, 0].set_ylim(0, 118)
    axes[0, 0].set_xticks(xw)
    axes[0, 0].set_xticklabels(ctrls_w)
    axes[0, 0].set_ylabel("Taux de malignite clinique reel (%)")
    axes[0, 0].set_title("A. Validation Externe Zero-Fuite WDBC (n=569)\nSeparation Benin/Malin par Seuil Aveugle T0")
    axes[0, 0].legend(fontsize=8)

    # Panel B: TCGA-COADREAD blind T0 vs MSI-H subtype
    coad_rows = audit["H6_clinical_ground_truth"]["tcga_coadread_msi_vs_cin_validation"]
    ctrls_c = [_short(r["control"]) for r in coad_rows]
    lo_c = [r["msi_hm_rate_below_T0"] * 100.0 for r in coad_rows]
    hi_c = [r["msi_hm_rate_above_T0"] * 100.0 for r in coad_rows]
    xc = np.arange(len(ctrls_c))
    axes[0, 1].bar(xc - 0.18, lo_c, 0.35, color="#5dade2", label="Sous T0 aveugle")
    axes[0, 1].bar(xc + 0.18, hi_c, 0.35, color="#8e44ad", label="Au-dessus T0 aveugle")
    for i, r in enumerate(coad_rows):
        axes[0, 1].text(xc[i], max(lo_c[i], hi_c[i]) + 2.5, f"p={r['fisher_p']:.1e}", ha="center", fontsize=7.2)
    axes[0, 1].set_ylim(0, max(max(lo_c + hi_c) + 18, 45))
    axes[0, 1].set_xticks(xc)
    axes[0, 1].set_xticklabels(ctrls_c)
    axes[0, 1].set_ylabel("Proportion sous-type MSI-H / HM-indel (%)")
    axes[0, 1].set_title("B. Validation Externe Zero-Fuite TCGA-COADREAD (n=343)\nDetection de la Dichotomie MSI-H vs CIN")
    axes[0, 1].legend(fontsize=8)

    # Panel C: Tie-block permutation dispersion (std of tension gap) vs unique-value ratio
    tie_rows = audit["audit_tie_permutation"]["cases"]
    ux = [r["control_unique_ratio"] * 100.0 for r in tie_rows]
    gy = [r["gap_std_across_tie_shuffles"] for r in tie_rows]
    stab = [r["tie_shuffle_verdict_stability"] * 100.0 for r in tie_rows]
    cols_tie = ["#1e8449" if s >= 99.0 else ("#f39c12" if s >= 90.0 else "#c0392b") for s in stab]
    axes[1, 0].scatter(ux, gy, s=95, c=cols_tie, edgecolor="black", zorder=5)
    offsets = [(6, -12), (6, 4), (6, 4), (-118, -4), (-115, 4), (-118, 8), (-128, 8)]
    for idx_t, (r, xv, yv, st) in enumerate(zip(tie_rows, ux, gy, stab)):
        lbl = f"{r['system_id'].split('_')[-1]}:{_short(r['control'])}->{_short(r['target'])} ({st:.0f}%)"
        ox, oy = offsets[idx_t % len(offsets)]
        axes[1, 0].annotate(lbl, (xv, yv), xytext=(ox, oy), textcoords="offset points", fontsize=7.2)
    axes[1, 0].set_xlim(-2, 102)
    axes[1, 0].set_ylim(0.0, 0.30)
    axes[1, 0].set_xlabel("Taux de valeurs uniques sur l'axe de controle (%)")
    axes[1, 0].set_ylabel("Ecart-type du Tension Gap sous permutation ex-aequo")
    axes[1, 0].set_title("C. Audit Ex-Aequo : Dispersion du Tension Gap & Stabilite Verdict (%)")
    axes[1, 0].legend(
        handles=[
            mpatches.Patch(color="#1e8449", label="Stabilite = 100%"),
            mpatches.Patch(color="#f39c12", label="Stabilite ~ 91%"),
            mpatches.Patch(color="#c0392b", label="Stabilite ~ 82%"),
        ],
        loc="upper right",
        fontsize=7.3,
    )

    # Panel D: Cross-domain synthesis + Monolith static-order bug impact
    bug_rows = audit["H2_directional_asymmetry"]["monolith_static_order_bug_impact"]
    sb_ids = [r["system_id"].replace("ising_", "").replace("cancer_", "") for r in bug_rows]
    bug_rates = [r["rate_changed_by_true_control_resort"] * 100.0 for r in bug_rows]
    xb = np.arange(len(sb_ids))
    axes[1, 1].bar(xb, bug_rates, color="#c0392b", alpha=0.88)
    axes[1, 1].set_xticks(xb)
    axes[1, 1].set_xticklabels(sb_ids, rotation=38, ha="right", fontsize=7.5)
    axes[1, 1].set_ylabel("Verdicts modifies par le vrai re-tri controle (%)")
    m_agr = audit["audit_surrogate_M33_vs_M99"]["exact_agreement_rate"] * 100.0
    m_kap = audit["audit_surrogate_M33_vs_M99"]["cohens_kappa"]
    axes[1, 1].set_title(f"D. Impact du Bug d'Ordre Statique du Monolithe\n(Audit M=33 vs M=99 : accord={m_agr:.1f}%, kappa={m_kap:.2f})")

    fig.suptitle("Validation Clinique Externe (Zero-Fuite) & Audit Methodologique Independant", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "fig06_cancer_clinical_and_audit.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig07_multivariate_ablation_drift(df_b: pd.DataFrame) -> Path:
    """Fig 7: Multivariate Threshold T0_mv across all 12 Ablation Subsets on Canonical Control Axes."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    for ax, prefix, ctrl_name, theo, theo_lbl, title in [
        (axes[0], "ising_classical_", "temperature", ONSAGER_TC_2D_ISING, f"Tc Onsager = {ONSAGER_TC_2D_ISING:.4f}", "Ising 2D Classique : Derive de T0 Multivarie selon l'Ablation"),
        (axes[1], "ising_quantum_", "transverse_field", PFEUTY_GC_1D_TFIM, f"gc Pfeuty = {PFEUTY_GC_1D_TFIM:.4f}", "Ising 1D Quantique TFIM : Derive de g0 Multivarie selon l'Ablation"),
    ]:
        sub = df_b[(df_b["system_id"].str.startswith(prefix)) & (df_b["control"] == ctrl_name)]
        sids = sorted(sub["system_id"].unique(), key=lambda s: int(s.split("_")[-1][1:]))
        # Order subsets cleanly: FULL, STD_BASELINE, ADD_*, REMOVE_* (excluding REMOVE_<canonical_control>)
        subset_order = [
            s for s in sub["subset_id"].unique()
            if s != f"REMOVE_{ctrl_name}"
        ]
        subset_order = sorted(
            subset_order,
            key=lambda s: (0 if s == "FULL" else (1 if s == "STD_BASELINE" else (2 if s.startswith("ADD_") else 3)), s),
        )
        x = np.arange(len(subset_order))
        colors = ["#4c72b0", "#dd8452", "#1e8449", "#8e44ad"]
        for idx, sid in enumerate(sids):
            ss = sub[sub["system_id"] == sid].set_index("subset_id")
            ys = [float(ss.loc[k, "mv_T0"]) if k in ss.index else np.nan for k in subset_order]
            ax.plot(x, ys, marker="o", lw=1.7, ms=5.5, color=colors[idx], label=sid.replace("ising_", ""))
        ax.axhline(theo, color="black", ls="--", lw=1.6, label=theo_lbl)
        short_subs = [
            s.replace("STD_BASELINE", "STD").replace("ADD_", "+").replace("REMOVE_", "-")
            for s in subset_order
        ]
        # Shorten flux names inside labels (longest keys first to avoid substring collisions)
        for k_full, k_sh in sorted(SHORT_FLUX.items(), key=lambda kv: len(kv[0]), reverse=True):
            short_subs = [lbl.replace(k_full, k_sh) for lbl in short_subs]
        ax.set_xticks(x)
        ax.set_xticklabels(short_subs, rotation=38, ha="right", fontsize=8.0)
        ax.set_ylabel("Seuil Multivarie Detecte (T0_mv)")
        ax.set_title(title)
        ax.legend(frameon=True, fontsize=8.0)

    fig.suptitle("Robustesse & Sensibilite du Seuil Multivarie (Scan Cholesky) sous Ablation Enlever / Ajouter", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIGURES_DIR / "fig07_multivariate_ablation_drift.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig08_v11_hardening_audit() -> Path:
    """Fig 8 (v1.1.0): FWER p_maxT_global, WDBC Anti-Selection Control, Tie Consensus B=20, TFIM CFT N=8..14."""
    h_path = AUDIT_DIR / "v11_hardening_summary.json"
    hard = json.loads(h_path.read_text(encoding="utf-8"))
    manifest = json.loads((DATA_PROCESSED_DIR / "data_manifest.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.8))

    # Panel A: FWER-controlled p_maxT_global <= 0.03 (FULL detection + Remove-One churn across all 13 systems)
    p_rows = hard["pmaxt_dual_multiplicity"]["by_system"]
    sids = [r["system_id"] for r in p_rows]
    x = np.arange(len(sids))
    r_full = [r["full_maxt_sig_rate"] * 100.0 for r in p_rows]
    r_rem = [r["remove_maxt_change_rate"] * 100.0 for r in p_rows]
    w = 0.38
    axes[0, 0].bar(x - w / 2, r_full, w, color="#1b4f72", label="Detection FULL p_maxT <= 0.03 (%)")
    axes[0, 0].bar(x + w / 2, r_rem, w, color="#c0392b", alpha=0.88, label="Basculement Enlever p_maxT (%)")
    n80_rem = hard["pmaxt_dual_multiplicity"]["null_n80_remove_maxt_rate"] * 100.0
    n500_rem = hard["pmaxt_dual_multiplicity"]["null_n500_remove_maxt_rate"] * 100.0
    axes[0, 0].axhline(n80_rem, color="#555555", ls="--", lw=1.2, label=f"H0 n=80 Enlever ({n80_rem:.1f}%)")
    axes[0, 0].axhline(n500_rem, color="#111111", ls=":", lw=1.3, label=f"H0 n=500 Enlever ({n500_rem:.1f}%)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([s.replace("ising_", "").replace("cancer_", "") for s in sids], rotation=38, ha="right", fontsize=7.4)
    axes[0, 0].set_ylabel("Pourcentage (%)")
    axes[0, 0].set_title("A. Controle FWER Intra-Couple (p_maxT_global <= 0.03)\nsur les 13 Systemes (FULL & Ablation Enlever)")
    axes[0, 0].legend(fontsize=7.3, loc="upper right")

    # Panel B: WDBC Anti-Selection-Bias (Curated 3 vs 3 Independent Random 3-flux Draws)
    wb = hard["wdbc_anti_selection_bias"]
    entries = [wb["curated"]] + wb["random_draws"]
    labels_b = ["3 Flux Peu\nCommuns Choisis", "Tirage Aleatoire 1\n(WDBC)", "Tirage Aleatoire 2\n(WDBC)", "Tirage Aleatoire 3\n(WDBC)"]
    xb = np.arange(len(entries))
    v_rem29 = [e["remove_added3_tg29_change_rate"] * 100.0 for e in entries]
    v_remmt = [e["remove_added3_maxt_change_rate"] * 100.0 for e in entries]
    v_dr2 = [e["std_to_full_median_delta_r2"] * 100.0 for e in entries]
    axes[0, 1].bar(xb - 0.25, v_rem29, 0.24, color="#9b2c2c", label="Enlever TG-29 (%)")
    axes[0, 1].bar(xb, v_remmt, 0.24, color="#2b5c8f", label="Enlever p_maxT (%)")
    axes[0, 1].bar(xb + 0.25, v_dr2, 0.24, color="#2e8b57", label="Mediane Delta R2 (x100)")
    axes[0, 1].set_xticks(xb)
    axes[0, 1].set_xticklabels(labels_b, fontsize=7.8)
    axes[0, 1].set_ylabel("Pourcentage / Points R2 (%)")
    axes[0, 1].set_title(
        f"B. Controle Anti-Biais de Selection WDBC\n(p_Fisher Choisi vs Aleatoire : TG29={wb['fisher_p_curated_vs_random_remove_tg29']:.3f}, maxT={wb['fisher_p_curated_vs_random_remove_maxt']:.3f})"
    )
    axes[0, 1].legend(fontsize=7.5)

    # Panel C: Multi-Tie-Consensus B=20 across all quantized-axis cancer signal pairs
    tie_p = hard["multi_tie_consensus_B20"]["pairs"]
    if tie_p:
        lbls_c = [f"{r['system_id'].split('_')[-1]}: {_short(r['control'])}->{_short(r['target'])}" for r in tie_p]
        nn_r = [r["non_null_consensus_rate"] * 100.0 for r in tie_p]
        mt_r = [r["maxt_sig_consensus_rate"] * 100.0 for r in tie_p]
        yc = np.arange(len(tie_p))
        cols_c = ["#1e8449" if v >= 80.0 else "#c0392b" for v in nn_r]
        axes[1, 0].barh(yc + 0.16, nn_r, 0.32, color=cols_c, alpha=0.9, label="Consensus Non-Nul TG-29 (%)")
        axes[1, 0].barh(yc - 0.16, mt_r, 0.32, color="#2b5c8f", alpha=0.85, label="Consensus p_maxT <= 0.03 (%)")
        axes[1, 0].axvline(80.0, color="black", ls="--", lw=1.4, label="Seuil robustesse 80%")
        axes[1, 0].set_yticks(yc)
        axes[1, 0].set_yticklabels(lbls_c, fontsize=7.4)
        axes[1, 0].set_xlim(0, 108)
        axes[1, 0].set_xlabel("Taux de consensus sur B=20 permutations ex-aequo (%)")
    axes[1, 0].set_title("C. Consensus Intra-Ex-Aequo (B=20) sur Couples Cancereux\na Axe Quantifie (unique < 60%)")
    axes[1, 0].legend(fontsize=7.3, loc="lower right")

    # Panel D: TFIM N=8,10,12,14 CFT c=1/2 O(N^-4) numerical consistency log-log plot
    Ns = np.array([8, 10, 12, 14], dtype=float)
    errs = np.array([manifest["systems"][f"ising_quantum_N{int(n)}"]["audit"]["cft_abs_error"] for n in Ns])
    slope, intercept = np.polyfit(np.log10(Ns), np.log10(errs), 1)
    n_line = np.linspace(7.5, 14.8, 50)
    axes[1, 1].loglog(Ns, errs, "o-", color="#1b4f72", lw=2.0, ms=8, label="Erreur ED vs CFT c=1/2 (-4/pi - pi/6N^2)")
    axes[1, 1].loglog(n_line, 10 ** (intercept + slope * np.log10(n_line)), "--", color="#c0392b", lw=1.5,
                      label=f"Ajustement log-log : pente = {slope:.2f} (theorie -4.00)")
    for n_v, e_v in zip(Ns, errs):
        axes[1, 1].annotate(f"N={int(n_v)}\n{e_v:.2e}", (n_v, e_v), xytext=(6, 6), textcoords="offset points", fontsize=7.8)
    axes[1, 1].set_xlabel("Taille de chaine quantique N (echelle log)")
    axes[1, 1].set_ylabel("|e0_ED(g=1) - e0_CFT(N)| (echelle log)")
    axes[1, 1].set_title("D. Verification de Coherence Interne TFIM (N=8..14)\nScaling CFT c=1/2 en O(N^-4)")
    axes[1, 1].legend(fontsize=7.6)

    fig.suptitle("Durcissement Scientifique TLogV v1.1.0 : FWER p_maxT, Anti-Biais WDBC, Consensus Ex-Aequo & TFIM N=14", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "fig08_v11_hardening_audit.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_figures() -> List[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_a = pd.read_csv(TABLES_DIR / "master_layerA_rotation.csv")
    df_b = pd.read_csv(TABLES_DIR / "master_layerB_mv_ablation.csv")
    df_c = pd.read_csv(TABLES_DIR / "master_layerC_contextual_grammar.csv")
    df_rem = pd.read_csv(TABLES_DIR / "master_ablation_remove_transitions.csv")
    df_add_ctx = pd.read_csv(TABLES_DIR / "master_ablation_add_context_transitions.csv")
    df_add_unl = pd.read_csv(TABLES_DIR / "master_ablation_add_role_unlocks.csv")
    audit = json.loads((AUDIT_DIR / "scientific_audit_summary.json").read_text(encoding="utf-8"))

    paths = [
        fig01_physics_validation(),
        fig02_rotation_grade_heatmaps(df_a),
        fig03_contextual_grammar_heatmaps(df_c),
        fig04_remove_ablation(df_rem, audit),
        fig05_add_uncommon_impact(df_add_ctx, df_add_unl, audit),
        fig06_cancer_and_audit(audit),
        fig07_multivariate_ablation_drift(df_b),
    ]
    if (AUDIT_DIR / "v11_hardening_summary.json").exists():
        paths.append(fig08_v11_hardening_audit())
    return paths
