from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
import math
import numpy as np
import pandas as pd
import tempfile

# --- internal package imports ---
from .config import UniversalConfig
from .data import UniversalDataset
from .stats import cohen_d
from .agents import MultiAgentOrchestrator
from .pipeline import analyze
# --- end internal package imports ---


def recommend_column_roles(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit all numeric columns to guide control / target / flux selection without collapsing signals."""
    orch = MultiAgentOrchestrator(max_workers=2)
    rows: List[Dict[str, Any]] = []
    for col in df.columns:
        s_num = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        fin = s_num[np.isfinite(s_num)]
        n_fin = int(len(fin))
        if n_fin < 20 or float(np.std(fin)) <= 1e-12:
            rows.append({
                "column": str(col),
                "n_finite": n_fin,
                "std": float(np.std(fin)) if n_fin else 0.0,
                "is_monotone": False,
                "dt_cv": float("nan"),
                "autocorr1": float("nan"),
                "d_sat": float("nan"),
                "d_crit": float("nan"),
                "d_div": float("nan"),
                "tension_gap": float("nan"),
                "regime_signature": "DEGENERATE",
                "suggested_role": "exclude",
                "reason": "insufficient finite values or near-zero variance",
            })
            continue

        diffs = np.diff(fin)
        is_mono = bool(np.all(diffs >= 0.0) and np.any(diffs > 0.0))
        pos_diffs = diffs[diffs > 0.0]
        dt_cv = float(np.std(pos_diffs) / np.mean(pos_diffs)) if (is_mono and len(pos_diffs) >= 2 and np.mean(pos_diffs) > 0.0) else float("nan")

        if is_mono:
            rows.append({
                "column": str(col),
                "n_finite": n_fin,
                "std": float(np.std(fin)),
                "is_monotone": True,
                "dt_cv": dt_cv,
                "autocorr1": 1.0,
                "d_sat": 1.0,
                "d_crit": 1.0,
                "d_div": 1.0,
                "tension_gap": 0.0,
                "regime_signature": "MONOTONE_AXIS",
                "suggested_role": "control_candidate",
                "reason": f"monotone increasing axis (dt_cv={dt_cv:.3f})" if math.isfinite(dt_cv) else "monotone increasing axis",
            })
            continue

        hv = orch.analyze(fin, n_surrogates=0)
        ac1 = hv.results["Autocorr1"].value if "Autocorr1" in hv.results else float("nan")
        gap = hv.tension_gap
        if math.isfinite(gap) and gap > 2.5:
            role = "flux_geometric"
            reason = f"high tension_gap={gap:.2f} (stochastic/multi-scale; best as volatility or vo2_tension_shift flux)"
        elif math.isfinite(hv.d_crit) and abs(hv.d_crit - 4.0) <= 0.6:
            role = "target_or_flux_critical"
            reason = f"critical geometry d_crit={hv.d_crit:.2f}; test with --mode full IAAFT"
        else:
            role = "target_structural"
            reason = f"low/moderate dimension tension (d_sat={hv.d_sat:.2f}, d_div={hv.d_div:.2f}); strong candidate for level/slope target"

        rows.append({
            "column": str(col),
            "n_finite": n_fin,
            "std": float(np.std(fin)),
            "is_monotone": False,
            "dt_cv": float("nan"),
            "autocorr1": float(ac1),
            "d_sat": hv.d_sat,
            "d_crit": hv.d_crit,
            "d_div": hv.d_div,
            "tension_gap": gap,
            "regime_signature": hv.regime_signature,
            "suggested_role": role,
            "reason": reason,
        })

    controls = [r["column"] for r in rows if r["suggested_role"] == "control_candidate"]
    targets = [r["column"] for r in rows if r["suggested_role"] in ("target_structural", "target_or_flux_critical")]
    fluxes = [r["column"] for r in rows if r["suggested_role"] in ("flux_geometric", "target_or_flux_critical", "target_structural")]
    return {
        "recommended_control": controls[0] if controls else None,
        "control_candidates": controls,
        "recommended_targets": targets,
        "recommended_fluxes": fluxes,
        "columns": rows,
    }


def build_user_guidance(
    ds: UniversalDataset,
    best: Dict[str, Any],
    grade: Dict[str, Any],
    falsif: Dict[str, Any],
    wf: Dict[str, Any],
    holographic_vo2: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate multi-view user guidance explaining Grade, Sat/Crit/Div geometry, and per-flux behavior."""
    g_letter = str(grade.get("grade", "D"))
    det = str(best.get("detector", "none"))
    p_adj = best.get("p_channel_adjusted", best.get("p_scan_null"))

    # 1. Why this grade?
    blockers: List[str] = []
    checks = falsif.get("checks", {}) if isinstance(falsif, dict) else {}
    for chk_name, chk_val in checks.items():
        if isinstance(chk_val, dict) and chk_val.get("passed") is False:
            blockers.append(chk_name)
    wf_pers = wf.get("persistence") if isinstance(wf, dict) else None
    if isinstance(wf_pers, (int, float)) and math.isfinite(float(wf_pers)) and float(wf_pers) < 0.7:
        blockers.append(f"walk_forward_persistence={float(wf_pers):.2f}")

    if g_letter in ("A", "B"):
        grade_expl = f"Grade {g_letter}: {det} confirmed (p_adj={_fmt_num(p_adj, 4)}) and survived falsification checks."
    elif g_letter == "C":
        blk = ", ".join(blockers) if blockers else "moderate effect or borderline persistence"
        grade_expl = f"Grade C: {det} found a candidate break, but robustness was capped by: {blk}."
    else:
        blk = ", ".join(blockers) if blockers else "no significant break above null/surrogates"
        grade_expl = f"Grade D: no reliable break confirmed ({blk}). Treat segment as stationary/noisy or inspect geometric fluxes."

    # 2. Sat / Crit / Div interpretation
    full_vo2 = holographic_vo2.get("full", {}) if isinstance(holographic_vo2, dict) else {}
    sig = str(full_vo2.get("regime_signature", "UNKNOWN"))
    gap = full_vo2.get("tension_gap", float("nan"))
    if sig == "SATURATED":
        geom_expl = (
            f"SATURATED (gap={_fmt_num(gap, 2)}): C1 and C3 agree at low dimension. "
            "Classical mean/slope detectors (level_shift, slope_break) are well-suited."
        )
    elif sig == "NONLINEAR_STRUCTURE":
        geom_expl = (
            "NONLINEAR_STRUCTURE (PermutationEntropy IAAFT p <= 0.03): structure beyond linear autocorrelation "
            "(covers deterministic chaos and nonlinear volatility clustering; note: power drops below ~8 dB SNR)."
        )
    elif sig == "UNDERPOWERED_SURROGATES":
        geom_expl = (
            "UNDERPOWERED_SURROGATES: fewer than 33 surrogates provided; p <= 0.03 is mathematically unattainable "
            "(increase n_surrogates >= 99)."
        )
    elif sig in ("DIM_ANOMALY_VS_SURROGATE", "LINEAR_OR_STOCHASTIC_NULL"):
        geom_expl = (
            f"{sig}: surrogate-calibrated geometric classification (no fixed 2.5/4.2 threshold; "
            "tlog_* values remain descriptive heuristics)."
        )
    elif sig in ("TENSION_SPLIT", "DIVERGENT"):
        geom_expl = (
            f"{sig} (gap={_fmt_num(gap, 2)}): strong scale divergence (d_div >> d_sat). "
            "Simple mean shifts can mislead; prioritize volatility_shift or vo2_tension_shift."
        )
    else:
        geom_expl = "Geometric signature unavailable."

    # 3. Per-flux individual profiles (without collapsing fluxes together)
    orch = MultiAgentOrchestrator(max_workers=1)
    split_idx = best.get("idx")
    flux_profiles: List[Dict[str, Any]] = []
    for fname in ds.flux_names:
        arr = np.asarray(ds.fluxes[fname], dtype=float)
        hv = orch.analyze(arr, n_surrogates=0)
        d_at_t0 = float("nan")
        if isinstance(split_idx, (int, np.integer)) and 5 <= int(split_idx) <= len(arr) - 5:
            si = int(split_idx)
            d_at_t0 = float(cohen_d(arr[:si], arr[si:]))
        flux_role = "signal_carrier" if (math.isfinite(d_at_t0) and abs(d_at_t0) >= 0.8) else (
            "geometric_volatility_flux" if (math.isfinite(hv.tension_gap) and hv.tension_gap > 2.5) else "background_or_weak"
        )
        flux_profiles.append({
            "flux": fname,
            "is_target": bool(fname == ds.target_name),
            "cohen_d_at_T0": d_at_t0,
            "d_sat": hv.d_sat,
            "d_crit": hv.d_crit,
            "d_div": hv.d_div,
            "tension_gap": hv.tension_gap,
            "regime_signature": hv.regime_signature,
            "flux_role": flux_role,
        })

    return {
        "grade_explanation": grade_expl,
        "geometry_explanation": geom_expl,
        "blockers": blockers,
        "axis_guidance": (
            f"Control '{ds.control_name}' is {ds.metadata.get('axis_regularity', 'unknown')} "
            f"(dt_cv={_fmt_num(ds.metadata.get('dt_cv'), 3)})."
        ),
        "flux_profiles": flux_profiles,
    }


def _fmt_num(v: Any, dec: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{dec}f}"
    return "N/A"


def scan_all_targets(
    df: pd.DataFrame,
    control: Optional[str] = None,
    mode: str = "fast",
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate every eligible column as target without collapsing to a single winner."""
    roles = recommend_column_roles(df)
    ctrl_col = control or roles.get("recommended_control")
    candidates = [
        r for r in roles["columns"]
        if r["column"] != ctrl_col and r["suggested_role"] != "exclude"
    ]
    cfg = UniversalConfig(mode=mode, seed=seed, verbose=False)
    summary_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ulog_multi_tgt_") as td:
        for r in candidates:
            tgt = r["column"]
            flux_cols = [c["column"] for c in candidates if c["column"] != tgt]
            res = analyze(
                df,
                control=ctrl_col,
                target=tgt,
                fluxes=flux_cols if flux_cols else None,
                config=cfg,
                output_dir=str(Path(td) / tgt),
            )
            sc = res.get("scan", {})
            vo2 = res.get("holographic_vo2", {}).get("full", {})
            summary_rows.append({
                "target": tgt,
                "control": res["universal_contract"]["control"],
                "grade": res["grade"]["grade"],
                "detector": sc.get("detector"),
                "T0": sc.get("control_value"),
                "cohen_d": sc.get("cohen_d"),
                "p_adj": sc.get("p_channel_adjusted"),
                "d_sat": vo2.get("d_sat"),
                "d_crit": vo2.get("d_crit"),
                "d_div": vo2.get("d_div"),
                "tension_gap": vo2.get("tension_gap"),
                "regime_signature": vo2.get("regime_signature"),
                "suggested_role": r["suggested_role"],
            })
    return {
        "control_used": ctrl_col,
        "column_roles": roles,
        "targets_evaluated": summary_rows,
    }



