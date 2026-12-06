"""TLogV v1.1.0 Scientific Hardening Suite (Packs 1 + 2).

Implements four dedicated peer-review hardening modules:
1. Dual-level multiplicity control on Layer C:
   - Intra-pair FWER via canonical p_maxT_global <= 0.03 (across all IAAFT-calibratable agents)
   - Inter-pair BH-FDR across the 56 rotated pairs and across Remove/Add ablation tests
     calibrated against BOTH n=80 (pooled 4 seeds) and n=500 (cancer-matched) H0 controls.
2. Multi-Tie-Consensus Audit (B=20 random within-tie-block permutations) on every
   non-null cancer pair whose control axis has unique_ratio < 0.60.
3. WDBC Anti-Selection-Bias ("Anti-p-hacking") Control Experiment:
   Compares the 3 curated biophysical uncommon fluxes against 3 independent uniform
   random 3-flux draws from the 23 unused real WDBC features.
4. Multi-Seed Pooled H0 Null Calibration (4 independent seeds at n=80 -> 1,344 Remove-One
   transitions + cancer-matched n=500 -> 336 Remove-One transitions).
"""
from __future__ import annotations

import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .audit_suite import bh_fdr
from .config import (
    ALPHA_SURROGATE,
    AUDIT_DIR,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MASTER_SEED,
    N_PERMUTATIONS_TG4,
    N_SURROGATES_TG29,
    NULL_STD,
    NULL_UNC,
    SYSTEM_ORDER,
    SYSTEM_SPECS,
    TABLES_DIR,
    WDBC_STD,
    WDBC_UNC,
)
from .data_null import build_null_gaussian_dataset
from .monolith_bridge import load_monolith
from .rotation_ablation import (
    _eval_layer_c_chunk,
    _init_worker,
    deterministic_seed,
)


# ---------------------------------------------------------------------------
# Pillar 1: Dual-Level Multiplicity (p_maxT_global FWER + Inter-Pair BH-FDR)
# ---------------------------------------------------------------------------

def audit_pmaxt_dual_multiplicity() -> Dict[str, Any]:
    """Evaluate all 13 systems strictly under FWER-controlled p_maxT_global <= 0.03 + BH-FDR."""
    df_c = pd.read_csv(TABLES_DIR / "master_layerC_contextual_grammar.csv")
    df_c["maxt_sig"] = df_c["tg29_p_maxT_global"].fillna(1.0) <= ALPHA_SURROGATE

    full_df = df_c[df_c["subset_id"] == "FULL"].copy()
    std_df = df_c[df_c["subset_id"] == "STD_BASELINE"].copy()
    rem_df = df_c[df_c["ablation_kind"] == "remove_one_from_full"].copy()
    add_df = df_c[df_c["ablation_kind"] == "add_one_uncommon"].copy()

    # Build lookup of FULL and STD maxt_sig per (system_id, control, target)
    full_lookup = full_df.set_index(["system_id", "control", "target"])["maxt_sig"].to_dict()
    std_lookup = std_df.set_index(["system_id", "control", "target"])["maxt_sig"].to_dict()

    rem_df["maxt_full"] = [full_lookup[(r.system_id, r.control, r.target)] for r in rem_df.itertuples(index=False)]
    rem_df["maxt_changed"] = rem_df["maxt_sig"] != rem_df["maxt_full"]

    # Add-One on standard pairs
    std_pairs_set = set(std_lookup.keys())
    add_std_rows = []
    for r in add_df.itertuples(index=False):
        key = (r.system_id, r.control, r.target)
        if key in std_pairs_set:
            add_std_rows.append({
                "system_id": r.system_id,
                "added_flux": r.perturbed_flux,
                "maxt_changed": bool(r.maxt_sig != std_lookup[key]),
            })
    add_std_df = pd.DataFrame(add_std_rows)

    # Null baselines (n=80 and n=500)
    n80_rem = rem_df[rem_df["system_id"] == "null_gaussian_n80"]
    n500_rem = rem_df[rem_df["system_id"] == "null_gaussian_n500"]
    k80, tot80 = int(n80_rem["maxt_changed"].sum()), len(n80_rem)
    k500, tot500 = int(n500_rem["maxt_changed"].sum()), len(n500_rem)

    sys_rows = []
    p_vs_n80 = []
    p_vs_n500 = []
    for sid in SYSTEM_ORDER:
        sf = full_df[full_df["system_id"] == sid].copy()
        sr = rem_df[rem_df["system_id"] == sid]
        sa = add_std_df[add_std_df["system_id"] == sid]
        s_all = df_c[df_c["system_id"] == sid]

        # Inter-pair BH-FDR across the 56 FULL pairs on p_maxT_global
        q_pairs = bh_fdr(sf["tg29_p_maxT_global"].fillna(1.0).tolist())
        n_q10 = int(sum(math.isfinite(q) and q <= 0.10 for q in q_pairs))
        n_q05 = int(sum(math.isfinite(q) and q <= 0.05 for q in q_pairs))
        min_q = float(np.nanmin(q_pairs)) if len(q_pairs) else float("nan")

        kr, totr = int(sr["maxt_changed"].sum()), len(sr)
        if sid.startswith("null_"):
            p80, p500 = float("nan"), float("nan")
        else:
            _, p80 = stats.fisher_exact([[kr, totr - kr], [k80, tot80 - k80]], alternative="greater")
            _, p500 = stats.fisher_exact([[kr, totr - kr], [k500, tot500 - k500]], alternative="greater")
        p_vs_n80.append(float(p80))
        p_vs_n500.append(float(p500))

        sr_std = sr[sr["perturbed_flux_type"] == "standard"]
        sr_unc = sr[sr["perturbed_flux_type"] == "uncommon"]

        sys_rows.append({
            "system_id": sid,
            "domain": SYSTEM_SPECS[sid].domain,
            "full_maxt_sig_count": int(sf["maxt_sig"].sum()),
            "full_maxt_sig_rate": float(sf["maxt_sig"].mean()),
            "full_interpair_bh_q10_count": n_q10,
            "full_interpair_bh_q05_count": n_q05,
            "full_interpair_min_q_bh": min_q,
            "all502_maxt_sig_rate": float(s_all["maxt_sig"].mean()),
            "remove_maxt_changed_count": kr,
            "remove_maxt_change_rate": kr / totr if totr else float("nan"),
            "remove_maxt_rate_std": float(sr_std["maxt_changed"].mean()),
            "remove_maxt_rate_unc": float(sr_unc["maxt_changed"].mean()),
            "remove_maxt_p_vs_n80": float(p80),
            "remove_maxt_p_vs_n500": float(p500),
            "add1_maxt_change_rate": float(sa["maxt_changed"].mean()) if len(sa) else float("nan"),
        })

    q80 = bh_fdr(p_vs_n80)
    q500 = bh_fdr(p_vs_n500)
    for row, qa, qb in zip(sys_rows, q80, q500):
        row["remove_maxt_q_bh_vs_n80"] = qa
        row["remove_maxt_q_bh_vs_n500"] = qb

    # Persist per-transition maxt table for transparency
    rem_out = rem_df[[
        "system_id", "domain", "perturbed_flux", "perturbed_flux_type",
        "control", "target", "maxt_full", "maxt_sig", "maxt_changed", "tg29_p_maxT_global",
    ]].rename(columns={"perturbed_flux": "removed_flux", "perturbed_flux_type": "removed_flux_type", "maxt_sig": "maxt_removed"})
    rem_out.to_csv(TABLES_DIR / "master_ablation_remove_pmaxt_fwer.csv", index=False)

    return {
        "alpha_intra_pair_fwer": ALPHA_SURROGATE,
        "null_n80_remove_maxt_rate": k80 / tot80 if tot80 else float("nan"),
        "null_n500_remove_maxt_rate": k500 / tot500 if tot500 else float("nan"),
        "by_system": sys_rows,
    }


# ---------------------------------------------------------------------------
# Pillar 2: Multi-Tie-Consensus Audit (B=20) on Quantized-Axis Cancer Pairs
# ---------------------------------------------------------------------------

def _tie_consensus_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    ulog = load_monolith()
    orch = ulog.MultiAgentOrchestrator(max_workers=1)
    df = pd.read_csv(task["csv_path"])
    ctrl = task["control"]
    tgt = task["target"]
    ctx_cols = list(task["ctx_cols"])
    n_shuffles = int(task["n_shuffles"])

    c_vals = df[ctrl].to_numpy(dtype=np.float64)
    uniq_ratio = float(len(np.unique(c_vals))) / float(len(c_vals))

    verdicts: List[str] = []
    non_null_flags: List[bool] = []
    maxt_flags: List[bool] = []
    gaps: List[float] = []

    seed_base = deterministic_seed(MASTER_SEED + 2026, task["system_id"], ctrl, tgt)
    rng = np.random.default_rng(seed_base)
    for sh in range(n_shuffles):
        if sh == 0:
            order = np.argsort(c_vals, kind="stable")
        else:
            jitter = rng.random(len(c_vals))
            order = np.lexsort((jitter, c_vals))
        y_s = df[tgt].to_numpy(dtype=np.float64)[order]
        X_s = np.column_stack([df[c].to_numpy(dtype=np.float64)[order] for c in ctx_cols])
        res = ulog._tg_ridge_residual(y_s, X_s)
        hv = orch.analyze(res, n_surrogates=N_SURROGATES_TG29, surrogate_mode="iaaft", seed=seed_base + sh)
        v = str(hv.regime_signature)
        verdicts.append(v)
        non_null_flags.append(v != "LINEAR_OR_STOCHASTIC_NULL")
        pm = hv.p_maxT_global
        maxt_flags.append(bool(pm is not None and math.isfinite(float(pm)) and float(pm) <= ALPHA_SURROGATE))
        gaps.append(float(hv.tension_gap))

    base_v = verdicts[0]
    exact_rate = float(np.mean([v == base_v for v in verdicts]))
    nn_rate = float(np.mean(non_null_flags))
    maxt_rate = float(np.mean(maxt_flags))
    return {
        "system_id": task["system_id"],
        "control": ctrl,
        "target": tgt,
        "pair_category": task["pair_category"],
        "control_unique_ratio": round(uniq_ratio, 4),
        "baseline_verdict_tg29": task["baseline_verdict_tg29"],
        "baseline_p_maxT": float(task["baseline_p_maxT"]),
        "n_shuffles": n_shuffles,
        "exact_verdict_consensus": round(exact_rate, 4),
        "non_null_consensus_rate": round(nn_rate, 4),
        "maxt_sig_consensus_rate": round(maxt_rate, 4),
        "robust_non_null_ge80": bool(nn_rate >= 0.80),
        "robust_maxt_ge80": bool(maxt_rate >= 0.80),
        "gap_mean": round(float(np.nanmean(gaps)), 4),
        "gap_std": round(float(np.nanstd(gaps)), 5),
        "verdict_distribution": pd.Series(verdicts).value_counts().to_dict(),
    }


def run_multi_tie_consensus_audit(n_shuffles: int = 20, max_workers: int = 4) -> Dict[str, Any]:
    """Run B=20 tie-block permutations on ALL non-null cancer pairs with unique_ratio < 0.60."""
    df_c = pd.read_csv(TABLES_DIR / "master_layerC_contextual_grammar.csv")
    df_a = pd.read_csv(TABLES_DIR / "master_layerA_rotation.csv")
    uniq_map = df_a.set_index(["system_id", "control"])["control_unique_ratio"].to_dict()

    full_cancer = df_c[(df_c["domain"] == "cancer") & (df_c["subset_id"] == "FULL")].copy()
    is_signal = (full_cancer["verdict_tg29"] != "LINEAR_OR_STOCHASTIC_NULL") | (
        full_cancer["tg29_p_maxT_global"].fillna(1.0) <= ALPHA_SURROGATE
    )
    cand = full_cancer[is_signal].copy()

    tasks: List[Dict[str, Any]] = []
    for r in cand.itertuples(index=False):
        ur = float(uniq_map.get((r.system_id, r.control), 1.0))
        if ur >= 0.60:
            continue
        spec = SYSTEM_SPECS[r.system_id]
        ctx_cols = [c for c in spec.all_fluxes if c != r.control and c != r.target]
        tasks.append({
            "system_id": r.system_id,
            "csv_path": str(DATA_PROCESSED_DIR / f"{r.system_id}.csv"),
            "control": r.control,
            "target": r.target,
            "pair_category": r.pair_category,
            "ctx_cols": ctx_cols,
            "baseline_verdict_tg29": r.verdict_tg29,
            "baseline_p_maxT": r.tg29_p_maxT_global,
            "n_shuffles": int(n_shuffles),
        })

    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_tie_consensus_worker, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())

    rows.sort(key=lambda d: (d["system_id"], -d["non_null_consensus_rate"], d["control"], d["target"]))
    n_rob_nn = sum(1 for r in rows if r["robust_non_null_ge80"])
    n_rob_maxt = sum(1 for r in rows if r["robust_maxt_ge80"])
    return {
        "n_shuffles": int(n_shuffles),
        "unique_ratio_threshold": 0.60,
        "n_quantized_signal_pairs_audited": len(rows),
        "n_robust_non_null_ge80": int(n_rob_nn),
        "n_robust_maxt_ge80": int(n_rob_maxt),
        "runtime_s": round(time.time() - t0, 2),
        "pairs": rows,
    }


# ---------------------------------------------------------------------------
# Pillar 3: WDBC Anti-Selection-Bias ("Anti-p-hacking") Random-Flux Control
# ---------------------------------------------------------------------------

def _build_wdbc_random_control_df(draw_seed: int) -> Tuple[pd.DataFrame, Tuple[str, str, str]]:
    """Build WDBC dataset pairing the 5 standard fluxes with 3 uniform random unused real features."""
    raw = pd.read_csv(DATA_RAW_DIR / "wdbc_sklearn_raw.csv")
    std_raw_map = {
        "mean_radius": "mean radius",
        "mean_texture": "mean texture",
        "mean_compactness": "mean compactness",
        "mean_concavity": "mean concavity",
        "mean_smoothness": "mean smoothness",
    }
    excluded = set(std_raw_map.values()) | {"mean fractal dimension", "target"}
    pool_cols = sorted([c for c in raw.columns if c not in excluded])
    rng = np.random.default_rng(draw_seed)
    chosen = tuple(str(x) for x in rng.choice(pool_cols, size=3, replace=False))

    data = {k: raw[v].to_numpy(dtype=np.float64) for k, v in std_raw_map.items()}
    clean_chosen = []
    for col in chosen:
        cname = "rand_" + col.replace(" ", "_")
        data[cname] = raw[col].to_numpy(dtype=np.float64)
        clean_chosen.append(cname)
    return pd.DataFrame(data), tuple(clean_chosen)  # type: ignore[return-value]


def run_wdbc_anti_selection_bias_control(max_workers: int = 4) -> Dict[str, Any]:
    """Compare curated WDBC uncommon fluxes vs 3 independent random 3-flux draws from real WDBC columns."""
    out_cache = AUDIT_DIR / "wdbc_random_control_states.csv"
    t0 = time.time()

    # Load curated WDBC Layer C baseline for exact apples-to-apples comparison
    cur_c = pd.read_csv(TABLES_DIR / "cancer_wdbc_morphometry_layerC_contextual_grammar.csv")
    cur_std = cur_c[cur_c["subset_id"] == "STD_BASELINE"].set_index(["control", "target"])
    cur_full = cur_c[cur_c["subset_id"] == "FULL"].set_index(["control", "target"])
    cur_rem_unc = cur_c[
        (cur_c["ablation_kind"] == "remove_one_from_full") & (cur_c["perturbed_flux_type"] == "uncommon")
    ]
    cur_full_dict = cur_full.to_dict(orient="index")
    cur_std_dict = cur_std.to_dict(orient="index")

    cur_rem_tg29 = float(np.mean([
        r.verdict_tg29 != cur_full_dict[(r.control, r.target)]["verdict_tg29"]
        for r in cur_rem_unc.itertuples(index=False)
    ]))
    cur_rem_maxt = float(np.mean([
        (r.tg29_p_maxT_global <= ALPHA_SURROGATE) != (cur_full_dict[(r.control, r.target)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE)
        for r in cur_rem_unc.itertuples(index=False)
    ]))
    cur_add_tg29 = float(np.mean([
        cur_full_dict[(c, y)]["verdict_tg29"] != cur_std_dict[(c, y)]["verdict_tg29"]
        for (c, y) in cur_std_dict
    ]))
    cur_add_maxt = float(np.mean([
        (cur_full_dict[(c, y)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE) != (cur_std_dict[(c, y)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE)
        for (c, y) in cur_std_dict
    ]))
    cur_add_dr2 = float(np.median([
        cur_full_dict[(c, y)]["r2_context"] - cur_std_dict[(c, y)]["r2_context"]
        for (c, y) in cur_std_dict
    ]))
    cur_full_non_null = float((cur_full["verdict_tg29"] != "LINEAR_OR_STOCHASTIC_NULL").mean())
    cur_full_maxt = float((cur_full["tg29_p_maxT_global"] <= ALPHA_SURROGATE).mean())

    curated_summary = {
        "draw_id": "CURATED_UNCOMMON",
        "added_fluxes": list(WDBC_UNC),
        "remove_added3_tg29_change_rate": round(cur_rem_tg29, 4),
        "remove_added3_maxt_change_rate": round(cur_rem_maxt, 4),
        "std_to_full_tg29_change_rate": round(cur_add_tg29, 4),
        "std_to_full_maxt_change_rate": round(cur_add_maxt, 4),
        "std_to_full_median_delta_r2": round(cur_add_dr2, 4),
        "full_non_null_tg29_rate": round(cur_full_non_null, 4),
        "full_maxt_sig_rate": round(cur_full_maxt, 4),
    }

    draw_specs = [
        ("RAND_DRAW_1", 101),
        ("RAND_DRAW_2", 202),
        ("RAND_DRAW_3", 303),
    ]
    draw_flux_map: Dict[str, List[str]] = {}
    all_tasks: List[Dict[str, Any]] = []
    tmp_csvs: Dict[str, Path] = {}

    for draw_id, dseed in draw_specs:
        df_r, chosen3 = _build_wdbc_random_control_df(dseed)
        draw_flux_map[draw_id] = list(chosen3)
        tmp_p = AUDIT_DIR / f"_wdbc_{draw_id.lower()}.csv"
        df_r.to_csv(tmp_p, index=False)
        tmp_csvs[draw_id] = tmp_p
        full_cols = list(WDBC_STD) + list(chosen3)
        std_set = set(WDBC_STD)

        # Evaluate FULL (56) + 3 REMOVE_<chosen> (126) = 182 states per random draw
        subsets = [("FULL", "full", "NONE", "none", full_cols)]
        for ch in chosen3:
            subsets.append((f"REMOVE_{ch}", "remove_one_from_full", ch, "uncommon", [c for c in full_cols if c != ch]))
        for sub_id, akind, pflux, ptype, sfluxes in subsets:
            for ctrl, tgt in itertools.permutations(sfluxes, 2):
                ctx = [c for c in sfluxes if c != ctrl and c != tgt]
                all_tasks.append({
                    "system_id": draw_id,
                    "domain": "wdbc_random_control",
                    "csv_path": str(tmp_p),
                    "subset_id": sub_id,
                    "ablation_kind": akind,
                    "perturbed_flux": pflux,
                    "perturbed_flux_type": ptype,
                    "canonical_control": "mean_radius",
                    "control": ctrl,
                    "control_type": "standard" if ctrl in std_set else "uncommon",
                    "target": tgt,
                    "target_type": "standard" if tgt in std_set else "uncommon",
                    "context_cols": ctx,
                    "seed": MASTER_SEED,
                    "n_surrogates_tg29": N_SURROGATES_TG29,
                    "n_perm_tg4": N_PERMUTATIONS_TG4,
                })

    if out_cache.exists():
        df_rand = pd.read_csv(out_cache)
    else:
        chunk_size = max(1, math.ceil(len(all_tasks) / (max_workers * 8)))
        chunks = [all_tasks[i:i + chunk_size] for i in range(0, len(all_tasks), chunk_size)]
        rows_r: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            futs = [pool.submit(_eval_layer_c_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                rows_r.extend(fut.result())
        df_rand = pd.DataFrame(rows_r)
        df_rand.to_csv(out_cache, index=False)

    # Clean up temporary CSVs
    for p in tmp_csvs.values():
        p.unlink(missing_ok=True)

    random_summaries = []
    for draw_id, _ in draw_specs:
        sub = df_rand[df_rand["system_id"] == draw_id]
        rf = sub[sub["subset_id"] == "FULL"].set_index(["control", "target"])
        rf_dict = rf.to_dict(orient="index")
        rr = sub[sub["ablation_kind"] == "remove_one_from_full"]

        rem_tg29 = float(np.mean([
            r.verdict_tg29 != rf_dict[(r.control, r.target)]["verdict_tg29"]
            for r in rr.itertuples(index=False)
        ]))
        rem_maxt = float(np.mean([
            (r.tg29_p_maxT_global <= ALPHA_SURROGATE) != (rf_dict[(r.control, r.target)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE)
            for r in rr.itertuples(index=False)
        ]))
        add_tg29 = float(np.mean([
            rf_dict[(c, y)]["verdict_tg29"] != cur_std_dict[(c, y)]["verdict_tg29"]
            for (c, y) in cur_std_dict
        ]))
        add_maxt = float(np.mean([
            (rf_dict[(c, y)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE) != (cur_std_dict[(c, y)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE)
            for (c, y) in cur_std_dict
        ]))
        add_dr2 = float(np.median([
            rf_dict[(c, y)]["r2_context"] - cur_std_dict[(c, y)]["r2_context"]
            for (c, y) in cur_std_dict
        ]))
        random_summaries.append({
            "draw_id": draw_id,
            "added_fluxes": draw_flux_map[draw_id],
            "remove_added3_tg29_change_rate": round(rem_tg29, 4),
            "remove_added3_maxt_change_rate": round(rem_maxt, 4),
            "std_to_full_tg29_change_rate": round(add_tg29, 4),
            "std_to_full_maxt_change_rate": round(add_maxt, 4),
            "std_to_full_median_delta_r2": round(add_dr2, 4),
            "full_non_null_tg29_rate": round(float((rf["verdict_tg29"] != "LINEAR_OR_STOCHASTIC_NULL").mean()), 4),
            "full_maxt_sig_rate": round(float((rf["tg29_p_maxT_global"] <= ALPHA_SURROGATE).mean()), 4),
        })

    # Exact Fisher comparison: Curated 126 Remove-One transitions vs Pooled 378 Random transitions
    k_cur = int(round(cur_rem_tg29 * 126))
    k_rand_tot = int(sum(round(d["remove_added3_tg29_change_rate"] * 126) for d in random_summaries))
    _, p_cur_vs_rand_tg29 = stats.fisher_exact([[k_cur, 126 - k_cur], [k_rand_tot, 378 - k_rand_tot]], alternative="two-sided")

    km_cur = int(round(cur_rem_maxt * 126))
    km_rand_tot = int(sum(round(d["remove_added3_maxt_change_rate"] * 126) for d in random_summaries))
    _, p_cur_vs_rand_maxt = stats.fisher_exact([[km_cur, 126 - km_cur], [km_rand_tot, 378 - km_rand_tot]], alternative="two-sided")

    return {
        "curated": curated_summary,
        "random_draws": random_summaries,
        "random_pooled_mean_remove_tg29": round(float(np.mean([d["remove_added3_tg29_change_rate"] for d in random_summaries])), 4),
        "random_pooled_mean_remove_maxt": round(float(np.mean([d["remove_added3_maxt_change_rate"] for d in random_summaries])), 4),
        "random_pooled_mean_full_maxt": round(float(np.mean([d["full_maxt_sig_rate"] for d in random_summaries])), 4),
        "random_pooled_mean_delta_r2": round(float(np.mean([d["std_to_full_median_delta_r2"] for d in random_summaries])), 4),
        "fisher_p_curated_vs_random_remove_tg29": float(p_cur_vs_rand_tg29),
        "fisher_p_curated_vs_random_remove_maxt": float(p_cur_vs_rand_maxt),
        "runtime_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Pillar 4: Multi-Seed Pooled H0 Null Calibration (4 seeds x n=80 + n=500)
# ---------------------------------------------------------------------------

def run_pooled_h0_calibration(max_workers: int = 4) -> Dict[str, Any]:
    """Pool 4 independent n=80 Gaussian H0 seeds (1,344 Remove-One transitions) + n=500 H0."""
    out_cache = AUDIT_DIR / "h0_multiseed_n80_states.csv"
    t0 = time.time()

    extra_seeds = [
        ("null_n80_s2", 200003),
        ("null_n80_s3", 300007),
        ("null_n80_s4", 400009),
    ]
    full_cols = list(NULL_STD) + list(NULL_UNC)
    std_set = set(NULL_STD)

    if out_cache.exists():
        df_extra = pd.read_csv(out_cache)
    else:
        all_tasks: List[Dict[str, Any]] = []
        tmp_paths: List[Path] = []
        for sid, offset in extra_seeds:
            df_n, _ = build_null_gaussian_dataset(n_points=80, seed=MASTER_SEED, seed_offset=offset)
            tp = AUDIT_DIR / f"_{sid}.csv"
            df_n.to_csv(tp, index=False)
            tmp_paths.append(tp)
            subsets = [("FULL", "full", "NONE", "none", full_cols)]
            for f in full_cols:
                subsets.append((f"REMOVE_{f}", "remove_one_from_full", f, "standard" if f in std_set else "uncommon", [c for c in full_cols if c != f]))
            for sub_id, akind, pflux, ptype, sfluxes in subsets:
                for ctrl, tgt in itertools.permutations(sfluxes, 2):
                    ctx = [c for c in sfluxes if c != ctrl and c != tgt]
                    all_tasks.append({
                        "system_id": sid,
                        "domain": "null_control",
                        "csv_path": str(tp),
                        "subset_id": sub_id,
                        "ablation_kind": akind,
                        "perturbed_flux": pflux,
                        "perturbed_flux_type": ptype,
                        "canonical_control": "std_axis_0",
                        "control": ctrl,
                        "control_type": "standard" if ctrl in std_set else "uncommon",
                        "target": tgt,
                        "target_type": "standard" if tgt in std_set else "uncommon",
                        "context_cols": ctx,
                        "seed": MASTER_SEED + offset % 1000,
                        "n_surrogates_tg29": N_SURROGATES_TG29,
                        "n_perm_tg4": N_PERMUTATIONS_TG4,
                    })
        chunk_size = max(1, math.ceil(len(all_tasks) / (max_workers * 8)))
        chunks = [all_tasks[i:i + chunk_size] for i in range(0, len(all_tasks), chunk_size)]
        rows: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker) as pool:
            futs = [pool.submit(_eval_layer_c_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                rows.extend(fut.result())
        df_extra = pd.DataFrame(rows)
        df_extra.to_csv(out_cache, index=False)
        for tp in tmp_paths:
            tp.unlink(missing_ok=True)

    # Combine primary null_gaussian_n80 + 3 extra seeds = 4 independent seeds (1,344 transitions)
    base_n80 = pd.read_csv(TABLES_DIR / "null_gaussian_n80_layerC_contextual_grammar.csv")
    base_n80 = base_n80[base_n80["ablation_kind"].isin(["full", "remove_one_from_full"])]
    pooled_n80 = pd.concat([base_n80, df_extra], ignore_index=True)

    def _summarize_null(df_sub: pd.DataFrame, label: str) -> Dict[str, Any]:
        full_s = df_sub[df_sub["subset_id"] == "FULL"]
        rem_s = df_sub[df_sub["ablation_kind"] == "remove_one_from_full"]
        f_map = full_s.set_index(["system_id", "control", "target"]).to_dict(orient="index")
        chg29 = [r.verdict_tg29 != f_map[(r.system_id, r.control, r.target)]["verdict_tg29"] for r in rem_s.itertuples(index=False)]
        chg4 = [r.verdict_tg4 != f_map[(r.system_id, r.control, r.target)]["verdict_tg4"] for r in rem_s.itertuples(index=False)]
        chg_maxt = [
            (r.tg29_p_maxT_global <= ALPHA_SURROGATE) != (f_map[(r.system_id, r.control, r.target)]["tg29_p_maxT_global"] <= ALPHA_SURROGATE)
            for r in rem_s.itertuples(index=False)
        ]
        n_tr = len(chg29)
        p29 = float(np.mean(chg29))
        p_maxt_rem = float(np.mean(chg_maxt))
        return {
            "label": label,
            "n_full_pairs": int(len(full_s)),
            "n_remove_transitions": int(n_tr),
            "full_tg29_nl_rate": round(float((full_s["verdict_tg29"] == "NONLINEAR_STRUCTURE").mean()), 4),
            "full_tg29_non_null_rate": round(float((full_s["verdict_tg29"] != "LINEAR_OR_STOCHASTIC_NULL").mean()), 4),
            "full_maxt_sig_rate": round(float((full_s["tg29_p_maxT_global"] <= ALPHA_SURROGATE).mean()), 4),
            "remove_tg29_change_rate": round(p29, 4),
            "remove_tg29_se": round(math.sqrt(p29 * (1.0 - p29) / n_tr), 4),
            "remove_tg4_change_rate": round(float(np.mean(chg4)), 4),
            "remove_maxt_change_rate": round(p_maxt_rem, 4),
            "remove_maxt_se": round(math.sqrt(p_maxt_rem * (1.0 - p_maxt_rem) / n_tr), 4),
        }

    n500 = pd.read_csv(TABLES_DIR / "null_gaussian_n500_layerC_contextual_grammar.csv")
    n500 = n500[n500["ablation_kind"].isin(["full", "remove_one_from_full"])]

    return {
        "n80_single_seed": _summarize_null(base_n80, "H0_n80_seed1"),
        "n80_pooled_4seeds": _summarize_null(pooled_n80, "H0_n80_pooled_4seeds"),
        "n500_cancer_matched": _summarize_null(n500, "H0_n500_cancer_matched"),
        "runtime_s": round(time.time() - t0, 2),
    }


def run_all_v11_hardening(max_workers: int = 4) -> Dict[str, Any]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[v1.1] 1/4 Computing p_maxT_global FWER + Inter-Pair BH-FDR across all 13 systems...", flush=True)
    p1 = audit_pmaxt_dual_multiplicity()

    print("[v1.1] 2/4 Running B=20 Multi-Tie-Consensus audit on all quantized-axis signal cancer pairs...", flush=True)
    p2 = run_multi_tie_consensus_audit(n_shuffles=20, max_workers=max_workers)
    print(f"       Done in {p2['runtime_s']}s: {p2['n_robust_non_null_ge80']}/{p2['n_quantized_signal_pairs_audited']} robust non-null (>=80%), {p2['n_robust_maxt_ge80']} robust maxT", flush=True)

    print("[v1.1] 3/4 Running Pooled Multi-Seed H0 calibration (4 seeds x n=80 + n=500)...", flush=True)
    p4 = run_pooled_h0_calibration(max_workers=max_workers)
    print(f"       Done in {p4['runtime_s']}s: n80_4seeds TG29={p4['n80_pooled_4seeds']['remove_tg29_change_rate']*100:.2f}%±{p4['n80_pooled_4seeds']['remove_tg29_se']*100:.2f}%, maxT={p4['n80_pooled_4seeds']['remove_maxt_change_rate']*100:.2f}% | n500 maxT={p4['n500_cancer_matched']['remove_maxt_change_rate']*100:.2f}%", flush=True)

    print("[v1.1] 4/4 Running WDBC Anti-Selection-Bias control (Curated 3 vs 3 Random 3-flux draws)...", flush=True)
    p3 = run_wdbc_anti_selection_bias_control(max_workers=max_workers)
    print(f"       Done in {p3['runtime_s']}s: Curated rem_TG29={p3['curated']['remove_added3_tg29_change_rate']*100:.1f}% vs Random={p3['random_pooled_mean_remove_tg29']*100:.1f}% (p={p3['fisher_p_curated_vs_random_remove_tg29']:.4g})", flush=True)

    summary = {
        "version": "1.1.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pmaxt_dual_multiplicity": p1,
        "multi_tie_consensus_B20": p2,
        "wdbc_anti_selection_bias": p3,
        "pooled_h0_calibration": p4,
        "total_runtime_s": round(time.time() - t0, 2),
    }
    out_path = AUDIT_DIR / "v11_hardening_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
