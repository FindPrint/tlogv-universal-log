"""Centralized scientific configuration, constants, seeds, and flux catalogs.

Strictly adheres to UNIVERSAL_LOG Principles P1-P8:
- Flux partition (standard vs uncommon) is experimental metadata for ablation design,
  never injected as domain heuristics or weights into UNIVERSAL_LOG analysis calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
AUDIT_DIR = RESULTS_DIR / "audit"
FIGURES_DIR = RESULTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

CANONICAL_MONOLITH = PROJECT_ROOT / "Universal-Log-V8-11-3-Agents-Monolith-tension-grammar.py"
VARIANT_MONOLITH = PROJECT_ROOT / "Universal-Log-V8-11-3-Agents-Monolith-tension-grammar-1.py"
STANDALONE_TG_SCRIPT = PROJECT_ROOT / "contextual_tension_grammar.py"

MASTER_SEED = 42
N_SURROGATES_TG29 = 33      # Minimum mathematically valid M for alpha=0.03: (33+1)*0.03 = 1.02 >= 1
N_SURROGATES_AUDIT = 99     # High-resolution confirmation audit (floor 0.01)
N_PERMUTATIONS_TG4 = 100    # Block-permutation count for TG-4 cross-audit
TG4_BLOCK_SIZE = 3
ALPHA_SURROGATE = 0.03

# Exact theoretical critical points
ONSAGER_TC_2D_ISING = 2.0 / math.log(1.0 + math.sqrt(2.0))  # 2.269185314213022
PFEUTY_GC_1D_TFIM = 1.0                                      # Exact QCP at g/J = 1.0
ISING_1D_TFIM_E0_INF = -4.0 / math.pi                        # -1.2732395447351628 at g = 1


@dataclass(frozen=True)
class SystemSpec:
    system_id: str
    domain: str               # "ising_classical" | "ising_quantum" | "cancer" | "null_control"
    label_fr: str
    canonical_control: str
    standard_fluxes: Tuple[str, ...]
    uncommon_fluxes: Tuple[str, ...]
    theoretical_critical: float | None
    critical_label: str
    notes: str

    @property
    def all_fluxes(self) -> Tuple[str, ...]:
        return self.standard_fluxes + self.uncommon_fluxes


CLASSICAL_STD = (
    "temperature",
    "magnetization",
    "energy",
    "susceptibility",
    "heat_capacity",
)
CLASSICAL_UNC = (
    "binder_cumulant",
    "cluster_shannon_entropy",
    "cross_susceptibility",
)

QUANTUM_STD = (
    "transverse_field",
    "ground_energy_density",
    "energy_gap_parity",
    "transverse_mag",
    "zz_rms_order",
)
QUANTUM_UNC = (
    "entanglement_entropy",
    "fidelity_susceptibility",
    "concurrence_nn",
)

WDBC_STD = (
    "mean_radius",
    "mean_texture",
    "mean_compactness",
    "mean_concavity",
    "mean_smoothness",
)
WDBC_UNC = (
    "mean_fractal_dimension",
    "isoperimetric_quotient",
    "pleomorphism_area_ratio",
)

TCGA_STD = (
    "age_at_diagnosis",
    "os_months",
    "fraction_genome_altered",
    "tmb_nonsynonymous",
    "aneuploidy_score",
)
TCGA_UNC = (
    "buffa_hypoxia_score",
    "msi_mantis_score",
    "tbl_score",
)

NULL_STD = (
    "std_axis_0",
    "std_flux_1",
    "std_flux_2",
    "std_flux_3",
    "std_flux_4",
)
NULL_UNC = (
    "unc_flux_1",
    "unc_flux_2",
    "unc_flux_3",
)

SYSTEM_SPECS: Dict[str, SystemSpec] = {
    # Domain 1: Classical 2D Ising (Swendsen-Wang exact cluster MC)
    "ising_classical_L16": SystemSpec(
        system_id="ising_classical_L16",
        domain="ising_classical",
        label_fr="Ising 2D Classique (L=16, 256 spins)",
        canonical_control="temperature",
        standard_fluxes=CLASSICAL_STD,
        uncommon_fluxes=CLASSICAL_UNC,
        theoretical_critical=ONSAGER_TC_2D_ISING,
        critical_label="T_c Onsager = 2.2692",
        notes="Reseau carre 2D PBC, algorithme de clusters Swendsen-Wang, 80 temperatures uniformes [1.50, 3.20].",
    ),
    "ising_classical_L32": SystemSpec(
        system_id="ising_classical_L32",
        domain="ising_classical",
        label_fr="Ising 2D Classique (L=32, 1024 spins)",
        canonical_control="temperature",
        standard_fluxes=CLASSICAL_STD,
        uncommon_fluxes=CLASSICAL_UNC,
        theoretical_critical=ONSAGER_TC_2D_ISING,
        critical_label="T_c Onsager = 2.2692",
        notes="Reseau carre 2D PBC, algorithme de clusters Swendsen-Wang, 80 temperatures uniformes [1.50, 3.20].",
    ),
    "ising_classical_L64": SystemSpec(
        system_id="ising_classical_L64",
        domain="ising_classical",
        label_fr="Ising 2D Classique (L=64, 4096 spins)",
        canonical_control="temperature",
        standard_fluxes=CLASSICAL_STD,
        uncommon_fluxes=CLASSICAL_UNC,
        theoretical_critical=ONSAGER_TC_2D_ISING,
        critical_label="T_c Onsager = 2.2692",
        notes="Reseau carre 2D PBC, algorithme de clusters Swendsen-Wang, 80 temperatures uniformes [1.50, 3.20].",
    ),
    # Domain 2: Quantum 1D TFIM (Exact Diagonalization)
    "ising_quantum_N8": SystemSpec(
        system_id="ising_quantum_N8",
        domain="ising_quantum",
        label_fr="Ising 1D Quantique TFIM (N=8, dim=256)",
        canonical_control="transverse_field",
        standard_fluxes=QUANTUM_STD,
        uncommon_fluxes=QUANTUM_UNC,
        theoretical_critical=PFEUTY_GC_1D_TFIM,
        critical_label="g_c Pfeuty = 1.0000",
        notes="Chaine 1D TFIM PBC (J=1), diagonalisation exacte (Lanczos/eigsh), 80 champs uniformes [0.10, 2.50].",
    ),
    "ising_quantum_N10": SystemSpec(
        system_id="ising_quantum_N10",
        domain="ising_quantum",
        label_fr="Ising 1D Quantique TFIM (N=10, dim=1024)",
        canonical_control="transverse_field",
        standard_fluxes=QUANTUM_STD,
        uncommon_fluxes=QUANTUM_UNC,
        theoretical_critical=PFEUTY_GC_1D_TFIM,
        critical_label="g_c Pfeuty = 1.0000",
        notes="Chaine 1D TFIM PBC (J=1), diagonalisation exacte (Lanczos/eigsh), 80 champs uniformes [0.10, 2.50].",
    ),
    "ising_quantum_N12": SystemSpec(
        system_id="ising_quantum_N12",
        domain="ising_quantum",
        label_fr="Ising 1D Quantique TFIM (N=12, dim=4096)",
        canonical_control="transverse_field",
        standard_fluxes=QUANTUM_STD,
        uncommon_fluxes=QUANTUM_UNC,
        theoretical_critical=PFEUTY_GC_1D_TFIM,
        critical_label="g_c Pfeuty = 1.0000",
        notes="Chaine 1D TFIM PBC (J=1), diagonalisation exacte (Lanczos/eigsh), 80 champs uniformes [0.10, 2.50].",
    ),
    "ising_quantum_N14": SystemSpec(
        system_id="ising_quantum_N14",
        domain="ising_quantum",
        label_fr="Ising 1D Quantique TFIM (N=14, dim=16384)",
        canonical_control="transverse_field",
        standard_fluxes=QUANTUM_STD,
        uncommon_fluxes=QUANTUM_UNC,
        theoretical_critical=PFEUTY_GC_1D_TFIM,
        critical_label="g_c Pfeuty = 1.0000",
        notes="Chaine 1D TFIM PBC (J=1), diagonalisation exacte (Lanczos/eigsh), verification de stabilite numerique N=14.",
    ),
    # Domain 3: Real Multi-Scale Cancers
    "cancer_wdbc_morphometry": SystemSpec(
        system_id="cancer_wdbc_morphometry",
        domain="cancer",
        label_fr="Cancer du Sein WDBC (Morphometrie cellulaire, n=569)",
        canonical_control="mean_radius",
        standard_fluxes=WDBC_STD,
        uncommon_fluxes=WDBC_UNC,
        theoretical_critical=None,
        critical_label="Frontiere clinique benin/malin (audit post-hoc)",
        notes="UCI Wisconsin Diagnostic Breast Cancer (Street et al. 1993), 569 biopsies FNA completes.",
    ),
    "cancer_tcga_coadread": SystemSpec(
        system_id="cancer_tcga_coadread",
        domain="cancer",
        label_fr="Cancer Colorectal TCGA-COADREAD (PanCancer Atlas 2018)",
        canonical_control="fraction_genome_altered",
        standard_fluxes=TCGA_STD,
        uncommon_fluxes=TCGA_UNC,
        theoretical_critical=None,
        critical_label="Dichotomie MSI-H vs CIN (audit post-hoc)",
        notes="TCGA PanCancer Atlas 2018 (coadread_tcga_pan_can_atlas_2018), cas complets sur 8 flux cliniques/omiques.",
    ),
    "cancer_tcga_luad": SystemSpec(
        system_id="cancer_tcga_luad",
        domain="cancer",
        label_fr="Cancer du Poumon TCGA-LUAD (PanCancer Atlas 2018)",
        canonical_control="fraction_genome_altered",
        standard_fluxes=TCGA_STD,
        uncommon_fluxes=TCGA_UNC,
        theoretical_critical=None,
        critical_label="Regime instabilite genomique / hypoxie",
        notes="TCGA PanCancer Atlas 2018 (luad_tcga_pan_can_atlas_2018), cas complets sur 8 flux cliniques/omiques.",
    ),
    "cancer_tcga_brca": SystemSpec(
        system_id="cancer_tcga_brca",
        domain="cancer",
        label_fr="Cancer du Sein TCGA-BRCA (PanCancer Atlas 2018)",
        canonical_control="fraction_genome_altered",
        standard_fluxes=TCGA_STD,
        uncommon_fluxes=TCGA_UNC,
        theoretical_critical=None,
        critical_label="Regime instabilite chromosomique / hypoxie",
        notes="TCGA PanCancer Atlas 2018 (brca_tcga_pan_can_atlas_2018), cas complets sur 8 flux cliniques/omiques.",
    ),
    # Domain 4: Negative Controls (H0 Falsification Calibration at physics n=80 and cancer-matched n=500)
    "null_gaussian_n80": SystemSpec(
        system_id="null_gaussian_n80",
        domain="null_control",
        label_fr="Controle Negatif H0 Gaussien i.i.d. (n=80)",
        canonical_control="std_axis_0",
        standard_fluxes=NULL_STD,
        uncommon_fluxes=NULL_UNC,
        theoretical_critical=None,
        critical_label="Aucun seuil (verite terrain H0)",
        notes="1 axe uniforme croissant + 7 flux Gaussiens i.i.d. independants (taille alignee Ising n=80).",
    ),
    "null_gaussian_n500": SystemSpec(
        system_id="null_gaussian_n500",
        domain="null_control",
        label_fr="Controle Negatif H0 Gaussien i.i.d. (n=500)",
        canonical_control="std_axis_0",
        standard_fluxes=NULL_STD,
        uncommon_fluxes=NULL_UNC,
        theoretical_critical=None,
        critical_label="Aucun seuil (verite terrain H0)",
        notes="1 axe uniforme croissant + 7 flux Gaussiens i.i.d. independants (taille alignee cohortes cancers n=500).",
    ),
}

SYSTEM_ORDER: List[str] = list(SYSTEM_SPECS.keys())


def build_ablation_subsets(spec: SystemSpec) -> List[Dict[str, object]]:
    """Construct the complete, deduplicated Remove-One & Add-One flux ablation schedule.

    Covers:
    1. FULL (K=8): all standard + uncommon fluxes
    2. STD_BASELINE (K=5): standard fluxes only (before adding any uncommon flux)
    3. ADD_UNCOMMON_<u_i> (K=6): STD_BASELINE union {u_i} for each uncommon flux (3 subsets)
    4. REMOVE_<f_j> (K=7): FULL minus {f_j} for each flux in FULL (8 subsets; note that
       removing an uncommon flux u_k is mathematically identical to adding the other two
       uncommon fluxes onto STD_BASELINE, completing the full 2^3 uncommon-flux Boolean lattice!)
    """
    full = list(spec.all_fluxes)
    std = list(spec.standard_fluxes)
    unc = list(spec.uncommon_fluxes)

    subsets: List[Dict[str, object]] = [
        {
            "subset_id": "FULL",
            "ablation_kind": "full",
            "perturbed_flux": "NONE",
            "perturbed_flux_type": "none",
            "fluxes": full,
        },
        {
            "subset_id": "STD_BASELINE",
            "ablation_kind": "std_baseline",
            "perturbed_flux": "ALL_UNCOMMON_REMOVED",
            "perturbed_flux_type": "uncommon_group",
            "fluxes": std,
        },
    ]
    for u in unc:
        subsets.append({
            "subset_id": f"ADD_{u}",
            "ablation_kind": "add_one_uncommon",
            "perturbed_flux": u,
            "perturbed_flux_type": "uncommon",
            "fluxes": std + [u],
        })
    for f in full:
        ftype = "uncommon" if f in unc else "standard"
        subsets.append({
            "subset_id": f"REMOVE_{f}",
            "ablation_kind": "remove_one_from_full",
            "perturbed_flux": f,
            "perturbed_flux_type": ftype,
            "fluxes": [c for c in full if c != f],
        })
    return subsets


def ensure_directories() -> None:
    for p in (DATA_RAW_DIR, DATA_PROCESSED_DIR, RESULTS_DIR, TABLES_DIR, AUDIT_DIR, FIGURES_DIR, DOCS_DIR):
        p.mkdir(parents=True, exist_ok=True)
