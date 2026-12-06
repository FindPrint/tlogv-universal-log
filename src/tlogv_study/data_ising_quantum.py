"""Exact 1D Quantum Transverse-Field Ising Model (TFIM) via Lanczos Exact Diagonalization.

Hamiltonian: H(g) = -J * sum_{i=0}^{N-1} sigma_i^z sigma_{(i+1)%N}^z - g * sum_{i=0}^{N-1} sigma_i^x
with J = 1 and periodic boundary conditions (PBC).
Exact thermodynamic-limit Quantum Critical Point (Pfeuty 1970): g_c = 1.0.
Exact critical ground-state energy density: e_0(g=1, N->inf) = -4 / pi ~= -1.2732395447,
with CFT (c = 1/2, v = 2) finite-size scaling: e_0(g=1, N) = -4/pi - pi / (6 N^2) + O(N^-4).

Standard fluxes (5):
    transverse_field, ground_energy_density, energy_gap_parity, transverse_mag, zz_rms_order
Uncommon quantum-information fluxes (3):
    entanglement_entropy, fidelity_susceptibility, concurrence_nn
Extended diagnostics (archived separately):
    wavefunction_shannon_entropy, entanglement_spectrum_gap, energy_gap_even, zz_corr_nn, zz_corr_antipodal
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigsh

from .config import ISING_1D_TFIM_E0_INF, PFEUTY_GC_1D_TFIM, QUANTUM_STD, QUANTUM_UNC


def _build_tfim_components(N: int) -> Tuple[np.ndarray, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute g-independent Hamiltonian blocks and diagonal observable vectors."""
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)

    # Diagonal H_zz = -sum_i sigma_i^z sigma_{i+1}^z (PBC)
    h_zz = np.zeros(dim, dtype=np.float64)
    sz_sum = np.zeros(dim, dtype=np.float64)
    for i in range(N):
        si = 1.0 - 2.0 * ((states >> i) & 1)
        sj = 1.0 - 2.0 * ((states >> ((i + 1) % N)) & 1)
        h_zz -= si * sj
        sz_sum += si

    # Antipodal correlation sigma_0^z sigma_{N//2}^z
    s0 = 1.0 - 2.0 * (states & 1)
    shalf = 1.0 - 2.0 * ((states >> (N // 2)) & 1)
    zz_antipodal_diag = s0 * shalf

    # Off-diagonal H_x = -sum_i sigma_i^x
    rows = []
    cols = []
    for i in range(N):
        rows.append(states)
        cols.append(states ^ (1 << i))
    rows_arr = np.concatenate(rows)
    cols_arr = np.concatenate(cols)
    vals_arr = np.full(len(rows_arr), -1.0, dtype=np.float64)
    h_x = sparse.coo_matrix((vals_arr, (rows_arr, cols_arr)), shape=(dim, dim)).tocsr()

    # Exact (sum_i sigma_i^z)^2 / N^2 for RMS ferromagnetic order parameter
    mz2_diag = (sz_sum / float(N)) ** 2
    return h_zz, h_x, mz2_diag, -h_zz / float(N), zz_antipodal_diag


def _ground_state(
    h_zz_diag: sparse.csr_matrix,
    h_x: sparse.csr_matrix,
    g: float,
    k: int = 3,
    v0: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    H = h_zz_diag + float(g) * h_x
    evals, evecs = eigsh(H, k=k, which="SA", tol=1e-12, v0=v0)
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]
    # Canonical phase fix for deterministic real eigenstates
    psi0 = evecs[:, 0]
    idx_max = int(np.argmax(np.abs(psi0)))
    if psi0[idx_max] < 0:
        psi0 = -psi0
    evecs[:, 0] = psi0
    return evals, evecs


def _half_chain_entanglement(psi0: np.ndarray, N: int) -> Tuple[float, float]:
    """Exact half-chain von Neumann entropy S_vN(N/2) and Schmidt spectrum gap."""
    half = N // 2
    mat = psi0.reshape((1 << half, 1 << (N - half)))
    svals = np.linalg.svd(mat, compute_uv=False)
    lam = svals ** 2
    lam = lam[lam > 1e-15]
    s_vn = float(-np.sum(lam * np.log(lam)))
    es_gap = float(lam[0] - lam[1]) if len(lam) >= 2 else float(lam[0])
    return s_vn, es_gap


def _wootters_concurrence_nn(psi0: np.ndarray, N: int) -> float:
    """Exact Wootters two-qubit concurrence C(rho_{0,1}) for nearest-neighbor sites 0 and 1.

    Bit i corresponds to qubit i; reshaping with site 0,1 grouped into the last two bits
    (axis order big-endian: bit N-1 ... bit 0) maps states -> (2^(N-2), 4).
    """
    mat = psi0.reshape((1 << (N - 2), 4))
    rho = mat.T @ mat  # real symmetric 4x4 reduced density matrix rho_{0,1}
    # spin-flip matrix sigma_y x sigma_y (real anti-diagonal: [0,0,0,-1], [0,0,1,0], [0,1,0,0], [-1,0,0,0])
    sy_sy = np.array(
        [
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    R = rho @ sy_sy @ rho @ sy_sy
    eigvals = np.linalg.eigvals(R)
    roots = np.sort(np.sqrt(np.maximum(0.0, np.real(eigvals))))[::-1]
    return float(max(0.0, roots[0] - roots[1] - roots[2] - roots[3]))


def simulate_quantum_tfim_1d(
    N: int,
    n_fields: int = 80,
    g_min: float = 0.10,
    g_max: float = 2.50,
    dg_fidelity: float = 1e-3,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Run exact diagonalization of 1D PBC TFIM over a uniform transverse-field grid."""
    if N % 2 != 0 or N < 4:
        raise ValueError("N must be an even integer >= 4.")

    h_zz, h_x, mz2_diag, zz_nn_diag, zz_anti_diag = _build_tfim_components(N)
    h_zz_mat = sparse.diags(h_zz, format="csr")
    gs = np.linspace(g_min, g_max, n_fields, dtype=np.float64)

    rows = []
    diag_rows = []
    v0_prev: np.ndarray | None = None

    for g in gs:
        evals, evecs = _ground_state(h_zz_mat, h_x, float(g), k=3, v0=v0_prev)
        psi0 = evecs[:, 0]
        v0_prev = psi0

        probs = psi0 ** 2
        e0 = float(evals[0]) / float(N)
        gap1 = float(evals[1] - evals[0])
        gap2 = float(evals[2] - evals[0])
        # <sum_i sigma_i^x> = -<psi0 | H_x | psi0>
        mx = float(-(psi0 @ (h_x @ psi0))) / float(N)
        mz_rms = float(math.sqrt(max(0.0, float(np.dot(probs, mz2_diag)))))
        zz_nn = float(np.dot(probs, zz_nn_diag))
        zz_anti = float(np.dot(probs, zz_anti_diag))

        s_vn, es_gap = _half_chain_entanglement(psi0, N)
        concurrence = _wootters_concurrence_nn(psi0, N)
        p_pos = probs[probs > 1e-15]
        s_shannon = float(-np.sum(p_pos * np.log(p_pos)))

        # Centered quantum fidelity susceptibility chi_F(g) = -2 ln|<psi(g-dg/2)|psi(g+dg/2)>| / (dg^2 * N)
        _, ev_minus = _ground_state(h_zz_mat, h_x, float(g) - 0.5 * dg_fidelity, k=1, v0=psi0)
        _, ev_plus = _ground_state(h_zz_mat, h_x, float(g) + 0.5 * dg_fidelity, k=1, v0=psi0)
        overlap = min(1.0, abs(float(np.dot(ev_minus[:, 0], ev_plus[:, 0]))))
        chi_f = float(-2.0 * math.log(max(overlap, 1e-15)) / ((dg_fidelity ** 2) * float(N)))

        rows.append({
            "transverse_field": float(g),
            "ground_energy_density": e0,
            "energy_gap_parity": gap1,
            "transverse_mag": mx,
            "zz_rms_order": mz_rms,
            "entanglement_entropy": s_vn,
            "fidelity_susceptibility": chi_f,
            "concurrence_nn": concurrence,
        })
        diag_rows.append({
            "transverse_field": float(g),
            "wavefunction_shannon_entropy": s_shannon,
            "entanglement_spectrum_gap": es_gap,
            "energy_gap_even": gap2,
            "zz_corr_nn": zz_nn,
            "zz_corr_antipodal": zz_anti,
        })

    flux_df = pd.DataFrame(rows)[list(QUANTUM_STD) + list(QUANTUM_UNC)]
    diag_df = pd.DataFrame(diag_rows)

    # Exact verification at g = 1.0 (CFT c=1/2 prediction) and Hellmann-Feynman check
    evals_gc, _ = _ground_state(h_zz_mat, h_x, PFEUTY_GC_1D_TFIM, k=3)
    e0_at_gc = float(evals_gc[0]) / float(N)
    cft_e0_pred = ISING_1D_TFIM_E0_INF - math.pi / (6.0 * (N ** 2))
    # Numerical Hellmann-Feynman check: -de0/dg vs m_x on interior points
    de0_dg = -np.gradient(flux_df["ground_energy_density"].to_numpy(), gs)
    hf_max_err = float(np.max(np.abs(de0_dg[2:-2] - flux_df["transverse_mag"].to_numpy()[2:-2])))

    g_peak_chif = float(flux_df.loc[flux_df["fidelity_susceptibility"].idxmax(), "transverse_field"])
    g_peak_svn = float(flux_df.loc[flux_df["entanglement_entropy"].idxmax(), "transverse_field"])
    g_peak_conc = float(flux_df.loc[flux_df["concurrence_nn"].idxmax(), "transverse_field"])
    physics_audit = {
        "N": int(N),
        "hilbert_dim": int(1 << N),
        "n_fields": int(n_fields),
        "pfeuty_gc": PFEUTY_GC_1D_TFIM,
        "e0_at_gc_exact_ed": e0_at_gc,
        "e0_at_gc_cft_c05_pred": cft_e0_pred,
        "cft_abs_error": abs(e0_at_gc - cft_e0_pred),
        "hellmann_feynman_max_err": hf_max_err,
        "g_peak_fidelity_susceptibility": g_peak_chif,
        "g_peak_entanglement_entropy": g_peak_svn,
        "g_peak_concurrence_nn": g_peak_conc,
        "err_g_peak_chif": abs(g_peak_chif - PFEUTY_GC_1D_TFIM),
    }
    return flux_df, diag_df, physics_audit
