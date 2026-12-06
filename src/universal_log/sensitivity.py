from __future__ import annotations

from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
import math
import numpy as np
import pandas as pd

# --- internal package imports ---
from .agents import MultiAgentOrchestrator, generate_surrogate
from .detection import _block_permute
from .diagnostics import _four_noise_tests
from .benchmarks import _generate_benchmark_systems
from .holographic import compute_agent_interaction_matrix, compute_inter_agent_reorganization
# --- end internal package imports ---



def export_agent_contracts_dataframe() -> pd.DataFrame:
    """Return full contract metadata for all 29 canonical agents (P2 agent_contracts table)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    rows = []
    for nm in sorted(orch.agents.keys()):
        c = orch.agents[nm].contract
        rows.append({
            "agent": c.name,
            "tlog_class": c.tlog_class.value,
            "is_dimension": bool(c.is_dimension),
            "min_points": int(c.min_points),
            "embedding_dim": int(c.embedding_dim),
            "bound_low": float(c.bounds[0]),
            "bound_high": float(c.bounds[1]),
            "complexity_hint": c.complexity_hint,
            "iaaft_calibratable": bool(c.iaaft_calibratable),
            "iaaft_invariant_marginal": bool(c.iaaft_invariant_marginal),
            "iaaft_boundary_sensitive": bool(c.iaaft_boundary_sensitive),
            "notes": c.notes,
        })
    return pd.DataFrame(rows)


def _phase_randomize(series: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """FT phase randomization preserving power spectrum while Gaussianizing marginal distribution."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    spec = np.fft.rfft(x - float(np.mean(x)))
    amp = np.abs(spec)
    phases = rng.uniform(0.0, 2.0 * math.pi, len(spec))
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    return float(np.mean(x)) + np.fft.irfft(amp * np.exp(1j * phases), n=n)


def map_29_agent_sensitivities(
    series: Sequence[float],
    *,
    seed: int = 42,
    tau_strategy: str = "fixed",
    n_reps: int = 3,
    snr_db_levels: Sequence[float] = (30.0, 20.0, 10.0),
) -> Dict[str, Any]:
    """v8.11.3 Bloc A: Cartographie empirique des 29 estimateurs face à des transformations
    contrôlées (monotone stricte sans plateau z + 0.25*z^3, multi-SNR, répétitions individuelles
    conservées et abs_rel_delta protégé près de zéro)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n = len(x)
    sd = max(float(np.std(x)), 1e-12)
    mu = float(np.mean(x))
    z_norm = (x - mu) / sd
    hv_base = orch.analyze(x, n_surrogates=0, tau_strategy=tau_strategy, seed=seed)

    reps = max(1, int(n_reps))
    transforms: Dict[str, List[Tuple[int, np.ndarray]]] = {}

    def _rep_rng(t_salt: int, r_idx: int) -> Tuple[int, np.random.Generator]:
        s = int(np.random.SeedSequence([int(seed), t_salt, r_idx]).generate_state(1)[0])
        return s, np.random.default_rng(s)

    transforms["random_permutation"] = [(s, rg.permutation(x)) for r_i in range(reps) for s, rg in [_rep_rng(1, r_i)]]
    transforms["iaaft"] = [(s, generate_surrogate(x, mode="iaaft", rng=rg)) for r_i in range(reps) for s, rg in [_rep_rng(2, r_i)]]
    transforms["phase_randomization"] = [(s, _phase_randomize(x, rg)) for r_i in range(reps) for s, rg in [_rep_rng(3, r_i)]]
    transforms["block_permutation"] = [(s, _block_permute(x, max(4, n // 15), rg)) for r_i in range(reps) for s, rg in [_rep_rng(4, r_i)]]
    transforms["affine_scale"] = [(int(seed), 3.5 * x + 10.0)]
    # Strictly monotone nonlinear transform everywhere on R (zero clip plateaus, zero ties)
    transforms["monotone_transform"] = [(int(seed), z_norm + 0.25 * (z_norm ** 3))]
    for snr_idx, snr_db in enumerate(snr_db_levels):
        sigma_n = sd * (10.0 ** (-float(snr_db) / 20.0))
        t_lbl = f"additive_noise_{int(round(snr_db))}db"
        transforms[t_lbl] = [
            (s, x + rg.normal(0.0, sigma_n, n))
            for r_i in range(reps)
            for s, rg in [_rep_rng(10 + snr_idx, r_i)]
        ]
    transforms["time_reversal"] = [(int(seed), x[::-1].copy())]

    rows: List[Dict[str, Any]] = []
    rep_rows: List[Dict[str, Any]] = []
    for t_name, sig_pairs in transforms.items():
        hvs = [(r_seed, orch.analyze(s, n_surrogates=0, tau_strategy=tau_strategy, seed=r_seed)) for r_seed, s in sig_pairs]
        for r_idx, (r_seed, hv_r) in enumerate(hvs):
            for nm in sorted(orch.agents.keys()):
                rr = hv_r.results[nm]
                rep_rows.append({
                    "agent": nm,
                    "transformation": t_name,
                    "rep_index": r_idx,
                    "rep_seed": r_seed,
                    "tau_used": int(hv_r.tau_used),
                    "value": float(rr.value) if math.isfinite(rr.value) else None,
                    "status": rr.status,
                })
        for nm in sorted(orch.agents.keys()):
            base_r = hv_base.results[nm]
            base_v = float(base_r.value) if math.isfinite(base_r.value) else None
            t_vals = [float(h.results[nm].value) for _, h in hvs if math.isfinite(h.results[nm].value)]
            if base_v is not None and t_vals:
                t_mean = float(np.mean(t_vals))
                t_std = float(np.std(t_vals, ddof=1)) if len(t_vals) > 1 else 0.0
                delta = t_mean - base_v
                abs_delta = abs(delta)
                rel = (abs_delta / abs(base_v)) if abs(base_v) >= 1e-3 else None
                st = "ok"
            else:
                t_mean = None
                t_std = None
                delta = None
                abs_delta = None
                rel = None
                st = "insufficient_or_nonfinite"
            rows.append({
                "agent": nm,
                "transformation": t_name,
                "baseline_value": base_v,
                "transformed_mean": t_mean,
                "transformed_std": t_std,
                "delta_mean": delta,
                "abs_delta": abs_delta,
                "abs_rel_delta": rel,
                "n_reps_valid": len(t_vals),
                "status": st,
            })

    return {
        "n_points": n,
        "tau_strategy": tau_strategy,
        "n_transformations": len(transforms),
        "n_agents": len(orch.agents),
        "rows": rows,
        "dataframe": pd.DataFrame(rows),
        "repetitions": rep_rows,
        "repetitions_df": pd.DataFrame(rep_rows),
    }


def generate_reorg_benchmark_signals(n: int = 300, seed: int = 42) -> Dict[str, Tuple[np.ndarray, int, str]]:
    """v8.11.3 Bloc C: Banc synthétique H0 (stationnaire), H1 (changement marginal), H2 (moments
    appariés), H2a (même multi-ensemble exact permuté), H2b (même marginale + spectre via IAAFT)."""
    rng = np.random.default_rng(seed)
    mid = n // 2
    tot = n + 200
    ar = np.zeros(tot, dtype=np.float64)
    for i in range(1, tot):
        ar[i] = 0.80 * ar[i - 1] + rng.normal(0.0, 0.4)
    h0 = ar[200:]
    h1 = h0.copy()
    h1[mid:] = 2.0 * h1[mid:] + 3.0

    # H2: matched mean=0 and std=1 (sine -> Gaussian white noise)
    t_pre = np.linspace(0.0, 12.0 * math.pi, mid)
    pre_s = np.sin(t_pre)
    pre_s = (pre_s - float(np.mean(pre_s))) / max(float(np.std(pre_s)), 1e-9)
    post_s = rng.normal(0.0, 1.0, n - mid)
    post_s = (post_s - float(np.mean(post_s))) / max(float(np.std(post_s)), 1e-9)
    h2 = np.concatenate([pre_s, post_s])

    # H2a: EXACT same multiset of values (structured AR(1) -> random permutation of itself)
    pre_a = h0[:mid].copy()
    post_a = rng.permutation(pre_a)
    if n - mid > mid:
        post_a = np.concatenate([post_a, pre_a[: (n - mid) - mid]])
    h2a = np.concatenate([pre_a, post_a[: n - mid]])

    # H2b: EXACT same marginal + matched spectrum via IAAFT (Lorenz63 -> IAAFT surrogate of itself)
    pre_b = _generate_benchmark_systems(mid, seed=seed + 31)["lorenz63"][0]
    post_b = generate_surrogate(pre_b, mode="iaaft", rng=rng)
    if n - mid > mid:
        post_b = np.concatenate([post_b, pre_b[: (n - mid) - mid]])
    h2b = np.concatenate([pre_b, post_b[: n - mid]])

    return {
        "H0_stationary_ar1": (h0, mid, "stationary_null"),
        "H1_marginal_shift": (h1, mid, "marginal_change_only"),
        "H2_dynamic_reorg_same_marginal": (h2, mid, "dynamic_reorganization_matched_moments"),
        "H2a_exact_same_values_permuted": (h2a, mid, "exact_identical_marginal_permuted_order"),
        "H2b_same_marginal_iaaft": (h2b, mid, "exact_identical_marginal_iaaft_phase"),
    }


def _sliding_window_agent_df(
    seg: np.ndarray,
    orch: MultiAgentOrchestrator,
    window_len: int,
    n_windows: int,
    tau_strategy: str,
) -> pd.DataFrame:
    m = len(seg)
    wl = max(30, min(int(window_len), m - 2))
    if m <= wl:
        return pd.DataFrame()
    starts = np.unique(np.linspace(0, m - wl, max(3, int(n_windows)), dtype=int))
    rows = []
    for st in starts:
        hv = orch.analyze(seg[st : st + wl], n_surrogates=0, tau_strategy=tau_strategy)
        rows.append({nm: (float(r.value) if math.isfinite(r.value) else np.nan) for nm, r in hv.results.items()})
    return pd.DataFrame(rows)


def test_collective_reorganization_s_reorg(
    series: Sequence[float],
    split_idx: int,
    *,
    n_surrogates: int = 99,
    alpha: float = 0.03,
    n_windows_per_side: int = 10,
    window_len: Optional[int] = None,
    seed: int = 42,
    tau_strategy: str = "fixed",
    surrogate_mode: str = "iaaft",
    include_noise_tests: bool = False,
) -> Dict[str, Any]:
    """v8.11.3 Bloc D: Statistique collective S_reorg avec double support (adaptatif et commun
    symétrique), statut explicite de résolution nulle, et 4 tests de bruit optionnels sur trajectoires."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    si = int(split_idx)
    if si < 50 or si > n - 50:
        return {"status": "invalid_split", "split_idx": si, "S_reorg_observed": None, "p_value": None}

    wl = int(window_len) if window_len is not None else max(35, min(80, min(si, n - si) // 2))

    def _compute_reorg_map(arr: np.ndarray) -> Tuple[Dict[Tuple[str, str], float], Dict[str, Any], pd.DataFrame, pd.DataFrame]:
        df_pre = _sliding_window_agent_df(arr[:si], orch, wl, n_windows_per_side, tau_strategy)
        df_post = _sliding_window_agent_df(arr[si:], orch, wl, n_windows_per_side, tau_strategy)
        inter_pre = compute_agent_interaction_matrix(df_pre, min_obs=5, exclude_observed=False)
        inter_post = compute_agent_interaction_matrix(df_post, min_obs=5, exclude_observed=False)
        reorg = compute_inter_agent_reorganization(inter_pre, inter_post)
        d_map: Dict[Tuple[str, str], float] = {
            (p["agent_a"], p["agent_b"]): float(p["delta_rho_post_minus_pre"])
            for p in reorg["pairs"]
            if p["status"] == "ok" and p["delta_rho_post_minus_pre"] is not None
        }
        return d_map, reorg, df_pre, df_post

    obs_map, reorg_obs, df_pre_obs, df_post_obs = _compute_reorg_map(x)
    s_obs_adapt = float(np.mean(np.square(list(obs_map.values())))) if obs_map else None

    rng = np.random.default_rng(seed)
    null_maps: List[Dict[Tuple[str, str], float]] = []
    null_s_adapt: List[float] = []
    null_n_pairs: List[int] = []
    for _ in range(int(n_surrogates)):
        surr = generate_surrogate(x, mode=surrogate_mode, rng=rng)
        sm, _, _, _ = _compute_reorg_map(surr)
        if sm:
            null_maps.append(sm)
            null_s_adapt.append(float(np.mean(np.square(list(sm.values())))))
            null_n_pairs.append(len(sm))

    # Symmetric common pair support across observation + all valid surrogates
    common_pairs: List[Tuple[str, str]] = []
    if obs_map and null_maps:
        common_set = set(obs_map.keys())
        for sm in null_maps:
            common_set &= set(sm.keys())
        common_pairs = sorted(common_set)

    s_obs_common: Optional[float] = None
    null_s_common: List[float] = []
    p_val_common: Optional[float] = None
    if common_pairs:
        s_obs_common = float(np.mean([obs_map[k] ** 2 for k in common_pairs]))
        null_s_common = [float(np.mean([sm[k] ** 2 for k in common_pairs])) for sm in null_maps]
        arr_nc = np.asarray(null_s_common, dtype=np.float64)
        p_val_common = float((1.0 + np.sum(arr_nc >= s_obs_common)) / (len(arr_nc) + 1.0))

    p_val_adapt: Optional[float] = None
    n_mu = n_sd = n_q95 = None
    if s_obs_adapt is not None and null_s_adapt:
        arr_na = np.asarray(null_s_adapt, dtype=np.float64)
        p_val_adapt = float((1.0 + np.sum(arr_na >= s_obs_adapt)) / (len(arr_na) + 1.0))
        ref_arr = np.asarray(null_s_common, dtype=np.float64) if null_s_common else arr_na
        n_mu = float(np.mean(ref_arr))
        n_sd = float(np.std(ref_arr, ddof=1)) if len(ref_arr) > 1 else float("nan")
        n_q95 = float(np.percentile(ref_arr, 95))

    p_min_eff = (1.0 / float(len(null_s_adapt) + 1)) if null_s_adapt else None
    if s_obs_adapt is None:
        status = "insufficient_pairs"
    elif not null_s_adapt:
        status = "no_valid_surrogates"
    elif p_min_eff is not None and p_min_eff > float(alpha) + 1e-12:
        status = "insufficient_null_resolution"
    else:
        status = "ok"

    noise_tests_out: Optional[Dict[str, Any]] = None
    if include_noise_tests:
        noise_tests_out = {"pre": {}, "post": {}}
        for nm in sorted(orch.agents.keys()):
            if nm in df_pre_obs.columns:
                noise_tests_out["pre"][nm] = _four_noise_tests(df_pre_obs[nm].to_numpy(dtype=float), seed=seed)
            if nm in df_post_obs.columns:
                noise_tests_out["post"][nm] = _four_noise_tests(df_post_obs[nm].to_numpy(dtype=float), seed=seed + 1)

    return {
        "status": status,
        "split_idx": si,
        "window_len": wl,
        "alpha": float(alpha),
        "surrogate_mode": surrogate_mode,
        "n_surrogates_requested": int(n_surrogates),
        "n_surrogates_valid": len(null_s_adapt),
        "p_min_effective": p_min_eff,
        "S_reorg_observed": s_obs_adapt,
        "S_reorg_adaptive_support": s_obs_adapt,
        "S_reorg_common_support": s_obs_common,
        "n_pairs_observed": len(obs_map),
        "n_pairs_common": len(common_pairs),
        "p_value": p_val_common if p_val_common is not None else p_val_adapt,
        "p_value_adaptive": p_val_adapt,
        "p_value_common": p_val_common,
        "null_mean": n_mu,
        "null_std": n_sd,
        "null_q95": n_q95,
        "null_S_reorg": null_s_adapt,
        "null_S_reorg_common": null_s_common,
        "null_n_pairs": null_n_pairs,
        "noise_tests_pre_post": noise_tests_out,
        "reorganization_pairs_df": reorg_obs["dataframe"],
    }

