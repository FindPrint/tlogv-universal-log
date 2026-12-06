"""Exact 2D Classical Ferromagnetic Ising Model via Swendsen-Wang Cluster Monte Carlo.

Hamiltonian: H = -J * sum_{<i,j>} s_i s_j  (J = 1, s_i in {-1, +1}, 2D square lattice, PBC).
Exact Onsager critical temperature: T_c = 2 / ln(1 + sqrt(2)) ~= 2.2691853142.

Standard fluxes (5):
    temperature, magnetization, energy, susceptibility, heat_capacity
Uncommon physical/topological fluxes (3):
    binder_cumulant, cluster_shannon_entropy, cross_susceptibility
Extended diagnostics (archived separately):
    domain_wall_density, largest_cluster_frac, second_moment_xi
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .config import CLASSICAL_STD, CLASSICAL_UNC, MASTER_SEED, ONSAGER_TC_2D_ISING


def _swendsen_wang_step(spins: np.ndarray, p_add: float, rng: np.random.Generator) -> np.ndarray:
    """Single exact Swendsen-Wang cluster update on an L x L periodic square lattice."""
    L = spins.shape[0]
    N = L * L
    h_same = spins == np.roll(spins, -1, axis=1)
    v_same = spins == np.roll(spins, -1, axis=0)
    h_act = h_same & (rng.random((L, L)) < p_add)
    v_act = v_same & (rng.random((L, L)) < p_add)

    idx = np.arange(N, dtype=np.int32).reshape(L, L)
    u = np.concatenate([idx[h_act], idx[v_act]])
    v = np.concatenate([np.roll(idx, -1, axis=1)[h_act], np.roll(idx, -1, axis=0)[v_act]])
    adj = sparse.csr_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(N, N))
    n_comp, labels = connected_components(adj, directed=False)
    flips = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_comp)
    return (spins.ravel() * flips[labels]).reshape(L, L)


def _geometric_cluster_metrics(spins: np.ndarray) -> Tuple[float, float]:
    """Compute geometric spin-cluster Shannon entropy and largest cluster fraction (PBC)."""
    L = spins.shape[0]
    N = L * L
    h_same = spins == np.roll(spins, -1, axis=1)
    v_same = spins == np.roll(spins, -1, axis=0)
    idx = np.arange(N, dtype=np.int32).reshape(L, L)
    u = np.concatenate([idx[h_same], idx[v_same]])
    v = np.concatenate([np.roll(idx, -1, axis=1)[h_same], np.roll(idx, -1, axis=0)[v_same]])
    adj = sparse.csr_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(N, N))
    _, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels).astype(np.float64)
    probs = counts / float(N)
    entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    largest_frac = float(np.max(probs))
    return entropy, largest_frac


def _structure_factor_k1(spins: np.ndarray, cos_x: np.ndarray, sin_x: np.ndarray) -> float:
    """Static magnetic structure factor S(k_1) averaged over k=(2pi/L,0) and (0,2pi/L)."""
    L = spins.shape[0]
    row_sums = spins.sum(axis=0, dtype=np.float64)
    col_sums = spins.sum(axis=1, dtype=np.float64)
    re_x = float(np.dot(row_sums, cos_x))
    im_x = float(np.dot(row_sums, sin_x))
    re_y = float(np.dot(col_sums, cos_x))
    im_y = float(np.dot(col_sums, sin_x))
    return 0.5 * ((re_x * re_x + im_x * im_x) + (re_y * re_y + im_y * im_y)) / float(L * L)


def simulate_classical_ising_2d(
    L: int,
    n_temps: int = 80,
    t_min: float = 1.50,
    t_max: float = 3.20,
    n_therm: int = 350,
    n_meas: int = 1200,
    cluster_stride: int = 4,
    seed: int = MASTER_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Run exact Swendsen-Wang MC over a uniform temperature grid for an L x L 2D Ising lattice.

    Returns:
        flux_df: Exact 8-flux canonical DataFrame (5 standard + 3 uncommon).
        diag_df: Extended physical diagnostics DataFrame.
        physics_audit: Summary dictionary checking Onsager T_c consistency.
    """
    N = L * L
    temps = np.linspace(t_min, t_max, n_temps, dtype=np.float64)
    rng = np.random.default_rng(int(seed) + 1009 * int(L))
    spins = np.ones((L, L), dtype=np.int8)

    coords = np.arange(L, dtype=np.float64)
    cos_x = np.cos(2.0 * math.pi * coords / L)
    sin_x = np.sin(2.0 * math.pi * coords / L)
    sin_pi_L = math.sin(math.pi / L)

    rows = []
    diag_rows = []
    for T in temps:
        beta = 1.0 / float(T)
        p_add = 1.0 - math.exp(-2.0 * beta)

        for _ in range(n_therm):
            spins = _swendsen_wang_step(spins, p_add, rng)

        abs_m = np.empty(n_meas, dtype=np.float64)
        e_arr = np.empty(n_meas, dtype=np.float64)
        sk1_arr = np.empty(n_meas, dtype=np.float64)
        dw_arr = np.empty(n_meas, dtype=np.float64)
        h_clust_list = []
        l_clust_list = []

        for step in range(n_meas):
            spins = _swendsen_wang_step(spins, p_add, rng)
            m_val = abs(float(spins.sum())) / float(N)
            # PBC bond energy: each undirected bond counted once (right + down)
            same_r = spins * np.roll(spins, -1, axis=1)
            same_d = spins * np.roll(spins, -1, axis=0)
            e_val = -float(same_r.sum() + same_d.sum()) / float(N)
            dw_val = float(((same_r < 0).sum() + (same_d < 0).sum())) / float(2 * N)

            abs_m[step] = m_val
            e_arr[step] = e_val
            dw_arr[step] = dw_val
            sk1_arr[step] = _structure_factor_k1(spins, cos_x, sin_x)

            if step % cluster_stride == 0:
                hc, lc = _geometric_cluster_metrics(spins)
                h_clust_list.append(hc)
                l_clust_list.append(lc)

        m1 = float(np.mean(abs_m))
        m2 = float(np.mean(abs_m ** 2))
        m4 = float(np.mean(abs_m ** 4))
        e1 = float(np.mean(e_arr))
        e2 = float(np.mean(e_arr ** 2))
        em = float(np.mean(e_arr * abs_m))

        chi = beta * N * max(0.0, m2 - m1 * m1)
        cv = (beta ** 2) * N * max(0.0, e2 - e1 * e1)
        u4 = 1.0 - (m4 / (3.0 * m2 * m2)) if m2 > 1e-15 else 0.0
        # Off-diagonal energy-magnetization cross-susceptibility: -d<|m|>/d(beta) = N*(<e><|m|> - <e|m|>)
        # Multiplying by beta^2 yields d<|m|>/dT (sign flipped so peak is positive at Tc: -d<|m|>/dT)
        chi_em = (beta ** 2) * N * (em - e1 * m1)
        # Note: as T increases, e increases and |m| decreases, so Cov(e, |m|) < 0; -Cov gives positive peak at Tc
        cross_susc = -chi_em

        h_clust = float(np.mean(h_clust_list))
        l_clust = float(np.mean(l_clust_list))
        s0 = N * m2
        sk1 = float(np.mean(sk1_arr))
        ratio = (s0 / sk1) - 1.0 if sk1 > 1e-15 else 0.0
        xi_2nd = (math.sqrt(max(0.0, ratio)) / (2.0 * sin_pi_L)) if ratio > 0.0 else 0.0

        rows.append({
            "temperature": float(T),
            "magnetization": m1,
            "energy": e1,
            "susceptibility": float(chi),
            "heat_capacity": float(cv),
            "binder_cumulant": float(u4),
            "cluster_shannon_entropy": h_clust,
            "cross_susceptibility": float(cross_susc),
        })
        diag_rows.append({
            "temperature": float(T),
            "domain_wall_density": float(np.mean(dw_arr)),
            "largest_cluster_frac": l_clust,
            "second_moment_xi": float(xi_2nd),
            "m2": m2,
            "m4": m4,
            "s_k1": sk1,
        })

    flux_df = pd.DataFrame(rows)[list(CLASSICAL_STD) + list(CLASSICAL_UNC)]
    diag_df = pd.DataFrame(diag_rows)

    t_chi_peak = float(flux_df.loc[flux_df["susceptibility"].idxmax(), "temperature"])
    t_cv_peak = float(flux_df.loc[flux_df["heat_capacity"].idxmax(), "temperature"])
    t_cross_peak = float(flux_df.loc[flux_df["cross_susceptibility"].idxmax(), "temperature"])
    idx_tc = int(np.argmin(np.abs(temps - ONSAGER_TC_2D_ISING)))
    physics_audit = {
        "L": int(L),
        "n_spins": int(N),
        "n_temps": int(n_temps),
        "n_therm": int(n_therm),
        "n_meas": int(n_meas),
        "onsager_Tc": ONSAGER_TC_2D_ISING,
        "T_peak_susceptibility": t_chi_peak,
        "T_peak_heat_capacity": t_cv_peak,
        "T_peak_cross_susceptibility": t_cross_peak,
        "err_T_peak_chi": abs(t_chi_peak - ONSAGER_TC_2D_ISING),
        "err_T_peak_cv": abs(t_cv_peak - ONSAGER_TC_2D_ISING),
        "binder_at_Tc": float(flux_df.loc[idx_tc, "binder_cumulant"]),
        "energy_at_Tmin": float(flux_df["energy"].iloc[0]),
        "mag_at_Tmin": float(flux_df["magnetization"].iloc[0]),
        "mag_at_Tmax": float(flux_df["magnetization"].iloc[-1]),
    }
    return flux_df, diag_df, physics_audit
