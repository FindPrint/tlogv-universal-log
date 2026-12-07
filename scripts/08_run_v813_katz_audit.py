"""Paired M=199 IAAFT Longitudinal Benchmark: UNIVERSAL_LOG v8.12.0 vs v8.13.0 (C7 Katz Guard).

Evaluates all 4 longitudinal systems (4 x 56 = 224 FULL rotated Control x Target pairs)
using identical M=199 IAAFT surrogate realizations per pair so that differences between
v8.12.0 (Katz included unconditionally) and v8.13.0 (Katz auto-excluded from MaxT when
|Autocorr1| > 0.50) have zero Monte Carlo variance.

Outputs:
  - results/tables/longitudinal_v813_katz_paired_M199.csv
  - results/audit/v813_katz_longitudinal_audit.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import universal_log  # noqa: E402
from tlogv_study.config import AUDIT_DIR, DATA_PROCESSED_DIR, TABLES_DIR  # noqa: E402
from tlogv_study.data_longitudinal import LONGITUDINAL_SPECS  # noqa: E402
from universal_log.tension_grammar import _tg_bh_adjust  # noqa: E402


def _eval_paired_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    df = pd.read_csv(task["csv_path"])
    ctrl = task["control"]
    tgt = task["target"]
    ctx_cols = list(task["context_cols"])
    n_surr = int(task["n_surrogates"])
    alpha = float(task["alpha"])
    seed = int(task["seed"])

    c_raw = df[ctrl].to_numpy(dtype=float)
    order = np.argsort(c_raw, kind="stable")
    y_sorted = df[tgt].to_numpy(dtype=float)[order]
    ctx_sorted = (
        np.column_stack([df[c].to_numpy(dtype=float)[order] for c in ctx_cols])
        if ctx_cols else np.zeros((len(y_sorted), 0))
    )
    res_vec = universal_log._tg_ridge_residual(y_sorted, ctx_sorted)
    orch = universal_log.MultiAgentOrchestrator(max_workers=1)

    # Single surrogate evaluation; then paired v8.12.0 vs v8.13.0 MaxT inference on identical surrogates
    hv = orch.analyze(
        res_vec,
        n_surrogates=n_surr,
        surrogate_mode="iaaft",
        seed=seed,
        alpha=alpha,
        exclude_boundary_sensitive=None,  # v8.13.0 default (auto |acf1| > 0.50)
    )
    mt_v812 = universal_log.compute_maxT_global_pvalue(
        hv.results,
        orch.agents,
        n_surrogates_requested=n_surr,
        n_surrogates_generated=n_surr,
        alpha=alpha,
        exclude_boundary_sensitive=False,  # v8.12.0 behavior
    )
    mt_v813 = universal_log.compute_maxT_global_pvalue(
        hv.results,
        orch.agents,
        n_surrogates_requested=n_surr,
        n_surrogates_generated=n_surr,
        alpha=alpha,
        exclude_boundary_sensitive=None,  # v8.13.0 auto |acf1| > 0.50
    )
    fold = universal_log.detect_control_folding_risk(c_raw, row_ids_sorted=order)
    p12 = mt_v812.get("p_maxT_global")
    p13 = mt_v813.get("p_maxT_global")
    sig12 = bool(p12 is not None and math.isfinite(float(p12)) and float(p12) <= alpha)
    sig13 = bool(p13 is not None and math.isfinite(float(p13)) and float(p13) <= alpha)

    return {
        "system": task["system"],
        "domain": task["domain"],
        "control": ctrl,
        "target": tgt,
        "is_canonical_control": bool(ctrl == task["canonical_control"]),
        "residual_lag1_autocorr": mt_v813.get("observed_lag1_autocorr"),
        "katz_auto_excluded": bool(mt_v813.get("auto_boundary_exclusion_triggered", False)),
        "p_maxT_v812": p12,
        "driver_v812": mt_v812.get("driver_agent"),
        "sig_v812": sig12,
        "p_maxT_v813": p13,
        "driver_v813": mt_v813.get("driver_agent"),
        "sig_v813": sig13,
        "folding_risk": bool(fold["folding_risk"]),
    }


def main() -> int:
    t0 = time.perf_counter()
    tasks: List[Dict[str, Any]] = []
    for sys_name, spec in LONGITUDINAL_SPECS.items():
        cols = spec["standard"] + spec["uncommon"]
        canon = spec["control"]
        csv_path = str(DATA_PROCESSED_DIR / f"{sys_name}.csv")
        for ctrl in cols:
            for tgt in cols:
                if ctrl == tgt:
                    continue
                ctx = [c for c in cols if c != ctrl and c != tgt]
                tasks.append({
                    "system": sys_name,
                    "domain": spec["domain"],
                    "canonical_control": canon,
                    "control": ctrl,
                    "target": tgt,
                    "context_cols": ctx,
                    "csv_path": csv_path,
                    "n_surrogates": 199,
                    "alpha": 0.03,
                    "seed": universal_log._tg_stable_seed(42, "LC_FULL", sys_name, ctrl, tgt),
                })

    print(f"[V813-AUDIT] Running paired v8.12.0 vs v8.13.0 M=199 IAAFT ({len(tasks)} pairs, workers=4)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_eval_paired_pair, tasks))

    df = pd.DataFrame(rows)
    df["q_bh_v812"] = np.nan
    df["bh_sig_v812"] = False
    df["q_bh_v813"] = np.nan
    df["bh_sig_v813"] = False

    by_sys: Dict[str, Any] = {}
    for sys_name in LONGITUDINAL_SPECS:
        m = df["system"] == sys_name
        q12 = _tg_bh_adjust(df.loc[m, "p_maxT_v812"].tolist())
        q13 = _tg_bh_adjust(df.loc[m, "p_maxT_v813"].tolist())
        df.loc[m, "q_bh_v812"] = q12
        df.loc[m, "bh_sig_v812"] = np.asarray(q12, dtype=float) <= 0.05
        df.loc[m, "q_bh_v813"] = q13
        df.loc[m, "bh_sig_v813"] = np.asarray(q13, dtype=float) <= 0.05

        sub = df[m]
        canon = sub[sub["is_canonical_control"]]
        by_sys[sys_name] = {
            "n_pairs": int(len(sub)),
            "n_katz_auto_excluded": int(sub["katz_auto_excluded"].sum()),
            "pct_katz_auto_excluded": round(100.0 * float(sub["katz_auto_excluded"].mean()), 1),
            "v812_maxT_sig_count": int(sub["sig_v812"].sum()),
            "v812_maxT_sig_rate": round(float(sub["sig_v812"].mean()), 4),
            "v813_maxT_sig_count": int(sub["sig_v813"].sum()),
            "v813_maxT_sig_rate": round(float(sub["sig_v813"].mean()), 4),
            "v812_canon_maxT_sig": int(canon["sig_v812"].sum()),
            "v813_canon_maxT_sig": int(canon["sig_v813"].sum()),
            "v812_bh_fdr_05_count": int(sub["bh_sig_v812"].sum()),
            "v813_bh_fdr_05_count": int(sub["bh_sig_v813"].sum()),
            "v812_min_q_bh": round(float(sub["q_bh_v812"].min()), 4),
            "v813_min_q_bh": round(float(sub["q_bh_v813"].min()), 4),
            "v812_katz_driven_sig_pairs": int((sub["sig_v812"] & (sub["driver_v812"] == "Katz")).sum()),
            "v813_katz_driven_sig_pairs": int((sub["sig_v813"] & (sub["driver_v813"] == "Katz")).sum()),
            "v813_bh_confirmed_pairs": [
                {
                    "control": str(r["control"]),
                    "target": str(r["target"]),
                    "p_maxT": float(r["p_maxT_v813"]),
                    "q_bh": round(float(r["q_bh_v813"]), 4),
                    "driver": str(r["driver_v813"]),
                    "folding_risk": bool(r["folding_risk"]),
                }
                for _, r in sub[sub["bh_sig_v813"]].sort_values("p_maxT_v813").iterrows()
            ],
        }

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / "longitudinal_v813_katz_paired_M199.csv", index=False)

    summary = {
        "version_compared": ["v8.12.0", "v8.13.0"],
        "n_surrogates_iaaft": 199,
        "alpha_fwer_intra_pair": 0.03,
        "acf1_auto_exclusion_threshold": 0.50,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "by_system": by_sys,
    }
    (AUDIT_DIR / "v813_katz_longitudinal_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
