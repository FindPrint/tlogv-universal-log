from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import math
import time

from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree  # type: ignore
    from scipy.spatial.distance import pdist as _scipy_pdist  # type: ignore
    from scipy.sparse.csgraph import minimum_spanning_tree as _scipy_mst  # type: ignore
    _HAS_CKDTREE = True
except Exception:
    _HAS_CKDTREE = False
    _scipy_pdist = None
    _scipy_mst = None


# ==============================================================================
# 1. TAXONOMIE T_LOG & CONTRATS D'AGENTS
# ==============================================================================

class TLogClass(str, Enum):
    C1_SATURATION = "C1_Saturation"     # d < 4 : régimes contraints / intégrables / courbes 1D
    C2_CRITICALITY = "C2_Criticality"   # d ~ 4 : transition / bord du chaos / géométrie locale
    C3_DIVERGENCE = "C3_Divergence"     # d > 4 : explosion combinatoire / haute dim / chaos fort
    C4_NULL = "C4_Null"                 # Hors-dimension : invariants spectraux, moments, entropie


@dataclass(frozen=True)
class EstimatorContract:
    """Agent contract. `bounds` are soft diagnostic alert thresholds (never hard truncations)."""
    name: str
    tlog_class: TLogClass
    is_dimension: bool
    min_points: int
    embedding_dim: int
    bounds: Tuple[float, float]
    complexity_hint: str
    notes: str = ""
    iaaft_calibratable: bool = True
    iaaft_invariant_marginal: bool = False
    iaaft_boundary_sensitive: bool = False


@dataclass
class AgentResult:
    name: str
    tlog_class: TLogClass
    is_dimension: bool
    value: float
    status: str                  # "ok" | "insufficient_data" | "degenerate" | "error"
    runtime_ms: float
    z_vs_null: Optional[float] = None
    p_vs_null: Optional[float] = None
    null_mean: Optional[float] = None
    null_std: Optional[float] = None
    n_surrogates_requested: int = 0
    n_surrogates_valid: int = 0
    n_surrogates_out_of_range: int = 0
    n_surrogates_failed: int = 0
    p_min_effective: Optional[float] = None
    p_vs_null_sym: Optional[float] = None
    surrogate_values: Optional[List[float]] = None
    surrogate_valid_indices: Optional[List[int]] = None
    surrogate_statuses: Optional[List[str]] = None
    surrogate_all_values: Optional[List[Optional[float]]] = None


@dataclass
class HolographicVector:
    n_points: int
    d_sat: float
    d_crit: float
    d_div: float
    d_null_score: float
    tension_gap: float           # d_div - d_sat (signal de non-convergence Voie 2)
    tlog_sat: float
    tlog_crit: float
    tlog_div: float
    regime_signature: str        # "SATURATED" | "NONLINEAR_STRUCTURE" | "TENSION_SPLIT" | ...
    tau_used: int = 1
    tau_strategy: str = "fixed"
    p_maxT_global: Optional[float] = None
    p_maxT_by_agent: Optional[Dict[str, float]] = None
    M_maxT_obs: Optional[float] = None
    M_maxT_null95: Optional[float] = None
    maxT_driver_agent: Optional[str] = None
    maxT_boundary_excluded_agents: Optional[List[str]] = None
    lag1_autocorr: Optional[float] = None
    n_input: int = 0
    n_dropped_nonfinite: int = 0
    nan_policy: str = "compact_finite"
    results: Dict[str, AgentResult] = field(default_factory=dict)


# ==============================================================================
# 2. CACHE PARTAGÉ PAR FENÊTRE (ÉLIMINE LES RECALCULS O(N^2))
# ==============================================================================

def _acf_tau(arr: np.ndarray, max_lag: int = 30) -> int:
    """First lag where autocorrelation drops <= 1/e (fallback 1)."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc))
    if var <= 1e-12 or len(x) < 20:
        return 1
    thr = math.exp(-1.0)
    for lag in range(1, min(max_lag, len(x) // 6)):
        ac = float(np.dot(xc[:-lag], xc[lag:]) / var)
        if ac <= thr:
            return int(lag)
    return 1


def _ami_tau(arr: np.ndarray, max_lag: int = 30, bins: int = 12) -> int:
    """First local minimum of Average Mutual Information (fallback _acf_tau)."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    n = len(x)
    if n < 30 or float(np.ptp(x)) <= 1e-12:
        return 1
    edges = np.linspace(float(np.min(x)), float(np.max(x)) + 1e-12, bins + 1)
    q = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    lim = min(max_lag, n // 6)
    amis: List[float] = []
    for lag in range(1, lim + 1):
        a = q[:-lag]
        b = q[lag:]
        joint = np.bincount(a * bins + b, minlength=bins * bins).reshape(bins, bins).astype(np.float64)
        p_xy = joint / float(len(a))
        p_x = np.sum(p_xy, axis=1, keepdims=True)
        p_y = np.sum(p_xy, axis=0, keepdims=True)
        nz = p_xy > 0.0
        denom = p_x * p_y
        mi = float(np.sum(p_xy[nz] * np.log(p_xy[nz] / np.maximum(denom[nz], 1e-18))))
        amis.append(mi)
        if len(amis) >= 3 and amis[-2] < amis[-3] and amis[-2] <= amis[-1]:
            return int(lag - 1)
    return _acf_tau(x, max_lag=max_lag)


class SharedSignalContext:
    """
    Calcule paresseusement et met en cache les structures coûteuses partagées
    entre plusieurs agents sur une même fenêtre de signal 1D.
    """

    def __init__(self, series: Sequence[float], max_embed_pts: int = 300, default_tau: int = 1) -> None:
        arr = np.asarray(series, dtype=np.float64).ravel()
        self.finite_mask = np.isfinite(arr)
        self.n_input = int(arr.size)
        self.n_dropped_nonfinite = int((~self.finite_mask).sum())
        self.nan_policy = "compact_finite"
        self.raw = arr[self.finite_mask]
        self.n = int(self.raw.size)
        self.max_embed_pts = int(max_embed_pts)
        self.default_tau = max(1, int(default_tau))

        self._std: Optional[float] = None
        self._ptp: Optional[float] = None
        self._psd: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._embeddings: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        self._knn_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._pdist_cache: Dict[Tuple[int, int, int], Optional[np.ndarray]] = {}
        self._vis_adj: Optional[np.ndarray] = None
        self._mfdfa_h: Dict[Tuple[float, ...], Optional[np.ndarray]] = {}

    @property
    def std(self) -> float:
        if self._std is None:
            self._std = float(np.std(self.raw)) if self.n > 0 else 0.0
        return self._std

    @property
    def ptp(self) -> float:
        if self._ptp is None:
            self._ptp = float(np.ptp(self.raw)) if self.n > 0 else 0.0
        return self._ptp

    def embedding(self, dim: int, tau: int = 1, cap: Optional[int] = None) -> Optional[np.ndarray]:
        cap_eff = self.max_embed_pts if cap is None else cap
        key = (dim, tau, cap_eff)
        if key in self._embeddings:
            return self._embeddings[key]
        m = self.n - (dim - 1) * tau
        if m < 10 or dim < 1:
            self._embeddings[key] = None
            return None
        idx = np.arange(m)[:, None] + np.arange(dim)[None, :] * tau
        emb = self.raw[idx]
        if cap_eff > 0 and len(emb) > cap_eff:
            sel = np.linspace(0, len(emb) - 1, cap_eff, dtype=int)
            emb = emb[sel]
        self._embeddings[key] = emb
        return emb

    def knn(self, dim: int, k: int, tau: int = 1, cap: Optional[int] = None) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Retourne (emb, distances_kNN, indices_kNN) en O(N log N) via cKDTree si dispo."""
        emb = self.embedding(dim, tau=tau, cap=cap)
        if emb is None or len(emb) <= k + 1:
            return None
        cap_eff = self.max_embed_pts if cap is None else cap
        key = (dim, k, tau, cap_eff)
        if key in self._knn_cache:
            return self._knn_cache[key]

        k_eff = min(k, len(emb) - 1)
        if _HAS_CKDTREE:
            tree = _cKDTree(emb)
            dists, idxs = tree.query(emb, k=k_eff + 1)
            dists = dists[:, 1:]
            idxs = idxs[:, 1:]
        else:
            diff = emb[:, None, :] - emb[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=2))
            np.fill_diagonal(dmat, np.inf)
            part = np.argpartition(dmat, kth=k_eff - 1, axis=1)[:, :k_eff]
            nd = np.take_along_axis(dmat, part, axis=1)
            order = np.argsort(nd, axis=1)
            idxs = np.take_along_axis(part, order, axis=1)
            dists = np.take_along_axis(nd, order, axis=1)

        self._knn_cache[key] = (emb, dists, idxs)
        return self._knn_cache[key]

    def pdist(self, dim: int, tau: int = 1, cap: Optional[int] = None) -> Optional[np.ndarray]:
        """Distances par paires en C (scipy.spatial.distance.pdist) avec cache par fenêtre."""
        cap_eff = self.max_embed_pts if cap is None else cap
        key = (dim, tau, cap_eff)
        if key in self._pdist_cache:
            return self._pdist_cache[key]
        emb = self.embedding(dim=dim, tau=tau, cap=cap)
        if emb is None or len(emb) < 15:
            self._pdist_cache[key] = None
            return None
        if _scipy_pdist is not None:
            d = _scipy_pdist(emb, metric="euclidean")
        else:
            diff = emb[:, None, :] - emb[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=2))
            d = dmat[np.triu_indices_from(dmat, k=1)]
        d = d[d > 0.0]
        self._pdist_cache[key] = d if len(d) >= 10 else None
        return self._pdist_cache[key]

    def psd(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._psd is None:
            x = self.raw - np.mean(self.raw)
            fft_vals = np.fft.rfft(x)
            power = (np.abs(fft_vals) ** 2) / max(self.n, 1)
            freqs = np.fft.rfftfreq(self.n, d=1.0)
            self._psd = (freqs[1:], power[1:])
        return self._psd

    def visibility_adjacency(self, cap: int = 200) -> Optional[np.ndarray]:
        """Graphe de visibilité naturelle (partagé entre VisibilityGraph et GraphCluster)."""
        if self._vis_adj is not None:
            return self._vis_adj
        if self.n < 20:
            return None
        x = self.raw
        if len(x) > cap:
            x = x[np.linspace(0, len(x) - 1, cap, dtype=int)]
        n = len(x)
        adj = np.zeros((n, n), dtype=np.uint8)
        for i in range(n - 1):
            max_slope = -np.inf
            xi = x[i]
            for j in range(i + 1, n):
                slope = (x[j] - xi) / (j - i)
                if slope > max_slope:
                    max_slope = slope
                    adj[i, j] = 1
                    adj[j, i] = 1
        self._vis_adj = adj
        return adj

    def mfdfa_h(self, q_list: Sequence[float]) -> Optional[np.ndarray]:
        key = tuple(float(q) for q in q_list)
        if key in self._mfdfa_h:
            return self._mfdfa_h[key]
        x = self.raw
        if len(x) < 40 or self.std == 0.0:
            self._mfdfa_h[key] = None
            return None
        y = np.cumsum(x - np.mean(x))
        scales = [s for s in (4, 8, 12, 16, 24, 32) if s <= len(y) // 4]
        if len(scales) < 3:
            self._mfdfa_h[key] = None
            return None

        qs = np.asarray(key, dtype=np.float64)
        fq_mat = np.full((len(qs), len(scales)), np.nan, dtype=np.float64)
        for si, s in enumerate(scales):
            n_seg = len(y) // s
            if n_seg < 2:
                continue
            segs = y[: n_seg * s].reshape(n_seg, s)
            t = np.arange(s, dtype=np.float64)
            t_c = t - t.mean()
            denom = float(np.sum(t_c * t_c))
            slopes = np.sum((segs - segs.mean(axis=1, keepdims=True)) * t_c, axis=1) / denom
            intercepts = segs.mean(axis=1) - slopes * t.mean()
            trends = slopes[:, None] * t[None, :] + intercepts[:, None]
            vars_s = np.maximum(np.mean((segs - trends) ** 2, axis=1), 1e-18)
            for qi, q in enumerate(qs):
                if abs(q) < 1e-9:
                    fq_mat[qi, si] = float(np.exp(0.5 * np.mean(np.log(vars_s))))
                else:
                    fq_mat[qi, si] = float((np.mean(vars_s ** (q / 2.0))) ** (1.0 / q))

        log_s = np.log(np.asarray(scales, dtype=np.float64))
        hs = np.full(len(qs), np.nan, dtype=np.float64)
        for qi in range(len(qs)):
            row = fq_mat[qi]
            ok = np.isfinite(row) & (row > 0.0)
            if int(np.sum(ok)) >= 3:
                hs[qi] = float(np.polyfit(log_s[ok], np.log(row[ok]), 1)[0])
        self._mfdfa_h[key] = hs
        return hs


# ==============================================================================
# 3. GÉNÉRATEUR DE SUBSTITUTS (IAAFT / AR1 / PERMUTATION) ANTI-SURAJUSTEMENT
# ==============================================================================

def generate_surrogate(
    series: np.ndarray,
    mode: str = "iaaft",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(42)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 8:
        return x.copy()

    if mode == "perm":
        return rng.permutation(x)

    if mode == "ar1":
        mu = float(np.mean(x))
        xc = x - mu
        denom = float(np.dot(xc[:-1], xc[:-1]))
        phi = float(np.dot(xc[:-1], xc[1:]) / denom) if denom > 1e-12 else 0.0
        phi = float(np.clip(phi, -0.98, 0.98))
        resid = xc[1:] - phi * xc[:-1]
        out = np.empty(n, dtype=np.float64)
        out[0] = xc[0]
        drawn = rng.choice(resid, size=n - 1, replace=True)
        for i in range(1, n):
            out[i] = phi * out[i - 1] + drawn[i - 1]
        return out + mu

    # Default: Adaptive IAAFT (v8.10.2)
    surr, _ = generate_surrogate_iaaft_adaptive(x, rng, max_iter=100, tol_fft=1e-3, return_projections=False)
    return surr


@dataclass
class IAAFTDiagnostics:
    """Diagnostics de convergence IAAFT par substitut (v8.10.6 enrichi)."""
    n_iterations: int
    stop_reason: str
    eps_fft_final: float
    eps_fft_best: float
    eps_fft_centered_final: float
    eps_fft_band_low: float
    eps_fft_band_mid: float
    eps_fft_band_high: float
    eps_rank_final: float
    eps_rank_spectrum: float
    eps_fft_history: List[float]
    eps_rank_history: List[float]
    spectrum_exact: Optional[np.ndarray] = None
    amplitude_exact: Optional[np.ndarray] = None
    best_iteration: int = 0
    eps_fft_selected: float = float("nan")


def generate_surrogate_iaaft_adaptive(
    series: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 100,
    tol_fft: float = 1e-3,
    plateau_window: int = 5,
    plateau_tol: float = 1e-6,
    return_projections: bool = True,
    return_best: bool = False,
) -> Tuple[np.ndarray, IAAFTDiagnostics]:
    """IAAFT adaptatif v8.10.6 : traçabilité best_iteration et option return_best garantissant
    que le substitut retourné correspond exactement à eps_fft_selected."""
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 8:
        return x.copy(), IAAFTDiagnostics(0, "insufficient", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [], [], None, None, 0, 0.0)

    sorted_x = np.sort(x)
    amp_target = np.abs(np.fft.rfft(x))
    amp_target_c = np.abs(np.fft.rfft(x - np.mean(x)))
    norm_target = max(float(np.linalg.norm(amp_target)), 1e-18)
    norm_target_c = max(float(np.linalg.norm(amp_target_c[1:])), 1e-18)
    norm_sorted = max(float(np.linalg.norm(sorted_x)), 1e-18)

    n_freq = len(amp_target)
    b_low = max(2, n_freq // 8)
    b_mid = max(b_low + 1, n_freq // 3)

    surr = rng.permutation(x)
    eps_fft_hist: List[float] = []
    eps_rank_hist: List[float] = []
    spectrum_exact = surr.copy()
    amplitude_exact = surr.copy()
    best_amplitude_exact = surr.copy()
    best_spectrum_exact = surr.copy()
    stop_reason = "max_iter"
    n_iter = 0
    best_iter = 0
    eps_fft_best = float("inf")
    diff = np.zeros_like(amp_target)

    for it in range(max_iter):
        n_iter = it + 1
        phases = np.angle(np.fft.rfft(surr))
        spec = amp_target * np.exp(1j * phases)
        spectrum_exact = np.fft.irfft(spec, n=n)

        ranks = np.argsort(np.argsort(spectrum_exact))
        amplitude_exact = sorted_x[ranks]

        amp_curr = np.abs(np.fft.rfft(amplitude_exact))
        diff = amp_target - amp_curr
        eps_fft = float(np.linalg.norm(diff) / norm_target)
        eps_fft_hist.append(eps_fft)
        if eps_fft < eps_fft_best:
            eps_fft_best = eps_fft
            best_iter = n_iter
            best_amplitude_exact = amplitude_exact.copy()
            best_spectrum_exact = spectrum_exact.copy()

        eps_rank = float(np.linalg.norm(np.sort(amplitude_exact) - sorted_x) / norm_sorted)
        eps_rank_hist.append(eps_rank)

        if eps_fft < tol_fft:
            stop_reason = "converged_fft"
            break
        if len(eps_fft_hist) > plateau_window:
            recent = eps_fft_hist[-plateau_window:]
            if max(abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))) < plateau_tol:
                stop_reason = "plateau"
                break
        surr = amplitude_exact

    selected_amp = best_amplitude_exact if return_best else amplitude_exact
    selected_spec = best_spectrum_exact if return_best else spectrum_exact
    amp_sel = np.abs(np.fft.rfft(selected_amp))
    diff_sel = amp_target - amp_sel
    eps_fft_selected = float(np.linalg.norm(diff_sel) / norm_target)
    amp_sel_c = np.abs(np.fft.rfft(selected_amp - np.mean(selected_amp)))
    diff_c = amp_target_c[1:] - amp_sel_c[1:]
    eps_fft_centered = float(np.linalg.norm(diff_c) / norm_target_c)
    eps_band_low = float(np.linalg.norm(diff_sel[1:b_low]) / max(float(np.linalg.norm(amp_target[1:b_low])), 1e-18))
    eps_band_mid = float(np.linalg.norm(diff_sel[b_low:b_mid]) / max(float(np.linalg.norm(amp_target[b_low:b_mid])), 1e-18))
    eps_band_high = float(np.linalg.norm(diff_sel[b_mid:]) / max(float(np.linalg.norm(amp_target[b_mid:])), 1e-18))
    eps_rank_spectrum = float(np.linalg.norm(np.sort(selected_spec) - sorted_x) / norm_sorted)

    diag = IAAFTDiagnostics(
        n_iterations=n_iter,
        stop_reason=stop_reason,
        eps_fft_final=eps_fft_hist[-1] if eps_fft_hist else float("nan"),
        eps_fft_best=eps_fft_best if eps_fft_best < float("inf") else float("nan"),
        eps_fft_centered_final=eps_fft_centered,
        eps_fft_band_low=eps_band_low,
        eps_fft_band_mid=eps_band_mid,
        eps_fft_band_high=eps_band_high,
        eps_rank_final=eps_rank_hist[-1] if eps_rank_hist else float("nan"),
        eps_rank_spectrum=eps_rank_spectrum,
        eps_fft_history=eps_fft_hist,
        eps_rank_history=eps_rank_hist,
        spectrum_exact=selected_spec if return_projections else None,
        amplitude_exact=selected_amp if return_projections else None,
        best_iteration=best_iter,
        eps_fft_selected=eps_fft_selected,
    )
    return selected_amp, diag


def compare_iaaft_projections(
    series: np.ndarray,
    n_surrogates: int = 99,
    seed: int = 42,
    max_iter: int = 100,
    tol_fft: float = 1e-3,
) -> Dict[str, Any]:
    """Compare amplitude-exact vs spectrum-exact IAAFT projections across calibratable agents."""
    from scipy.stats import spearmanr
    orch = MultiAgentOrchestrator(max_workers=1)
    ctx_obs = SharedSignalContext(series)
    rng = np.random.default_rng(seed)

    amp_surrs: List[np.ndarray] = []
    spec_surrs: List[np.ndarray] = []
    diags: List[IAAFTDiagnostics] = []
    for _ in range(n_surrogates):
        amp_s, diag = generate_surrogate_iaaft_adaptive(
            ctx_obs.raw, rng, max_iter=max_iter, tol_fft=tol_fft, return_projections=True
        )
        amp_surrs.append(amp_s)
        spec_surrs.append(diag.spectrum_exact if diag.spectrum_exact is not None else amp_s)
        diags.append(diag)

    amp_ctxs = [SharedSignalContext(s) for s in amp_surrs]
    spec_ctxs = [SharedSignalContext(s) for s in spec_surrs]

    comparison: Dict[str, Dict[str, Any]] = {}
    for nm, agent in orch.agents.items():
        if not agent.contract.iaaft_calibratable:
            continue
        r_obs = agent.run(ctx_obs)
        if r_obs.status not in ("ok", "out_of_expected_range"):
            continue
        amp_vals: List[float] = []
        spec_vals: List[float] = []
        for i in range(n_surrogates):
            r_a = agent.run(amp_ctxs[i])
            r_s = agent.run(spec_ctxs[i])
            if r_a.status in ("ok", "out_of_expected_range") and math.isfinite(r_a.value):
                amp_vals.append(r_a.value)
            if r_s.status in ("ok", "out_of_expected_range") and math.isfinite(r_s.value):
                spec_vals.append(r_s.value)
        if len(amp_vals) >= 10 and len(spec_vals) >= 10:
            m_len = min(len(amp_vals), len(spec_vals))
            rho, p_sp = spearmanr(amp_vals[:m_len], spec_vals[:m_len])
            comparison[nm] = {
                "observed": r_obs.value,
                "amp_mean": float(np.mean(amp_vals)),
                "spec_mean": float(np.mean(spec_vals)),
                "delta_mean": float(np.mean(spec_vals) - np.mean(amp_vals)),
                "spearman_amp_vs_spec": float(rho) if math.isfinite(rho) else 0.0,
                "spearman_p": float(p_sp) if math.isfinite(p_sp) else 1.0,
            }

    return {
        "n_surrogates": n_surrogates,
        "convergence_summary": {
            "mean_iterations": float(np.mean([d.n_iterations for d in diags])),
            "stop_reasons": {
                reason: sum(1 for d in diags if d.stop_reason == reason)
                for reason in ("converged_fft", "plateau", "max_iter")
            },
            "mean_eps_fft_final": float(np.mean([d.eps_fft_final for d in diags])),
            "mean_eps_rank_final": float(np.mean([d.eps_rank_final for d in diags])),
        },
        "agent_comparison": comparison,
    }


# ==============================================================================
# 4. IMPLÉMENTATIONS DES 29 ESTIMATEURS (SUR CONTEXTE PARTAGÉ)
# ==============================================================================

def _fn_higuchi(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    n = ctx.n
    kmax = min(10, n // 4)
    if kmax < 2:
        return float("nan")
    lk, ks = [], []
    for k in range(1, kmax + 1):
        lm = []
        for m in range(k):
            seg = x[m::k]
            if len(seg) < 2:
                continue
            norm = (n - 1.0) / (max(len(seg) - 1, 1) * k)
            length = float(np.sum(np.abs(np.diff(seg))) * norm) / k
            if length > 0.0:
                lm.append(length)
        if lm:
            lk.append(math.log(float(np.mean(lm))))
            ks.append(math.log(1.0 / k))
    if len(ks) < 2:
        return float("nan")
    return float(np.polyfit(ks, lk, 1)[0])


def _fn_dfa_dim(ctx: SharedSignalContext) -> float:
    """Retourne la dimension fractale D = 2 - alpha_DFA (harmonisée C1)."""
    hs = ctx.mfdfa_h((2.0,))
    if hs is None or not np.isfinite(hs[0]):
        return float("nan")
    return float(2.0 - hs[0])


def _fn_katz(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    diffs = np.abs(np.diff(x))
    L = float(np.sum(np.sqrt(1.0 + diffs * diffs)))
    if L <= 0.0:
        return float("nan")
    dists = np.sqrt(np.arange(len(x), dtype=np.float64) ** 2 + (x - x[0]) ** 2)
    d = float(np.max(dists))
    if d <= 0.0:
        return float("nan")
    n = len(x) - 1
    denom = math.log10(n) + math.log10(d / L)
    return float(math.log10(n) / denom) if abs(denom) > 1e-12 else float("nan")


def _fn_petrosian(ctx: SharedSignalContext) -> float:
    dx = np.diff(ctx.raw)
    signs = np.sign(dx)
    signs = signs[signs != 0]
    n = len(ctx.raw)
    if len(signs) < 2:
        return 1.0
    n_delta = int(np.sum(signs[1:] != signs[:-1]))
    denom = math.log10(n) + math.log10(n / (n + 0.4 * n_delta))
    return float(math.log10(n) / denom) if abs(denom) > 1e-12 else float("nan")


def _fn_sevcik(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    ptp = ctx.ptp
    if ptp <= 0.0:
        return 1.0
    n = len(x)
    xn = np.linspace(0.0, 1.0, n)
    yn = (x - np.min(x)) / ptp
    L = float(np.sum(np.sqrt(np.diff(xn) ** 2 + np.diff(yn) ** 2)))
    if L <= 0.0:
        return 1.0
    return float(1.0 + math.log(L) / math.log(2.0 * (n - 1)))


def _fn_boxcount(ctx: SharedSignalContext) -> float:
    """v8.10.6: 2D Minkowski-Bouligand polyline box-counting aligned with est_boxcount."""
    x = ctx.raw
    n = ctx.n
    ptp = ctx.ptp
    if n < 32 or ptp <= 0.0:
        return float("nan")
    xn = (x - float(np.min(x))) / ptp
    counts: List[int] = []
    valid_scales: List[int] = []
    for s in (2, 4, 8, 16):
        if s >= n // 2:
            continue
        bx = np.minimum(s - 1, (np.arange(n, dtype=float) / n * s).astype(int))
        by = np.minimum(s - 1, np.floor(xn * s).astype(int))
        n_boxes = 0
        for col in range(s):
            mask = bx == col
            if not np.any(mask):
                continue
            ys = by[mask]
            lo = int(np.min(ys))
            hi = int(np.max(ys))
            idx_first = int(np.argmax(mask))
            if idx_first > 0:
                prev_y = int(by[idx_first - 1])
                lo = min(lo, prev_y)
                hi = max(hi, prev_y)
            n_boxes += hi - lo + 1
        if n_boxes > 0:
            counts.append(n_boxes)
            valid_scales.append(s)
    if len(counts) < 2:
        return float("nan")
    return float(np.polyfit(np.log(np.asarray(valid_scales, dtype=float)), np.log(np.asarray(counts, dtype=float)), 1)[0])


def _fn_hurst_rs(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    if ctx.std == 0.0:
        return float("nan")
    sizes = [s for s in (8, 16, 32, 64, 128) if s <= ctx.n // 2]
    if len(sizes) < 2:
        return float("nan")
    rs_vals, log_s = [], []
    for s in sizes:
        n_seg = ctx.n // s
        segs = x[: n_seg * s].reshape(n_seg, s)
        centered = segs - segs.mean(axis=1, keepdims=True)
        z = np.cumsum(centered, axis=1)
        r = np.ptp(z, axis=1)
        sd = np.std(segs, axis=1)
        ok = sd > 1e-12
        if np.any(ok):
            rs_vals.append(math.log(float(np.mean(r[ok] / sd[ok]))))
            log_s.append(math.log(s))
    if len(rs_vals) < 2:
        return float("nan")
    return float(np.polyfit(log_s, rs_vals, 1)[0])


def _fn_sample_entropy(ctx: SharedSignalContext, m: int = 2, r_frac: float = 0.2) -> float:
    x = ctx.raw[:300] if ctx.n > 300 else ctx.raw
    sd = float(np.std(x))
    if sd == 0.0 or len(x) < m + 5:
        return float("nan")
    r = r_frac * sd

    def _phi(dim: int) -> float:
        n_v = len(x) - dim
        if n_v < 2:
            return 0.0
        emb = np.lib.stride_tricks.sliding_window_view(x[: len(x) - (1 if dim == m else 0)], dim)[:n_v]
        # Chebychev distance par blocs pour limiter la RAM
        dmat = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        np.fill_diagonal(dmat, np.inf)
        return float(np.sum(dmat <= r)) / (n_v * (n_v - 1))

    a = _phi(m + 1)
    b = _phi(m)
    if a <= 0.0 or b <= 0.0:
        return float("nan")
    return float(-math.log(a / b))


def _fn_perm_entropy(ctx: SharedSignalContext, order: int = 3, tau: Optional[int] = None) -> float:
    t_eff = ctx.default_tau if tau is None else int(tau)
    emb = ctx.embedding(order, tau=t_eff, cap=0)
    if emb is None or len(emb) < 5:
        return float("nan")
    perms = np.argsort(emb, axis=1)
    _, counts = np.unique(perms, axis=0, return_counts=True)
    p = counts / float(np.sum(counts))
    h = -float(np.sum(p * np.log(p)))
    return float(h / math.log(math.factorial(order)))


def _fn_spectral_beta(ctx: SharedSignalContext) -> float:
    freqs, power = ctx.psd()
    ok = (freqs > 0.0) & (power > 0.0)
    if int(np.sum(ok)) < 5:
        return float("nan")
    slope = float(np.polyfit(np.log10(freqs[ok]), np.log10(power[ok]), 1)[0])
    return float(-slope)


def _fn_lz_complexity(ctx: SharedSignalContext) -> float:
    """v8.10.6: Kaspar-Schuster LZ76 complexity aligned with est_lz_complexity."""
    x = ctx.raw
    n = len(x)
    if n < 20 or ctx.ptp == 0.0:
        return float("nan")
    med = float(np.median(x))
    s = "".join("1" if v > med else "0" for v in x)
    i, k, l = 0, 1, 1
    c = 1
    k_max = 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return float(c / (n / max(math.log2(n), 1e-9)))


def _fn_autocorr1(ctx: SharedSignalContext) -> float:
    x = ctx.raw
    if ctx.std == 0.0:
        return float("nan")
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    return float(np.dot(xc[:-1], xc[1:]) / denom) if denom > 0.0 else float("nan")


def _fn_skew(ctx: SharedSignalContext) -> float:
    sd = ctx.std
    if sd == 0.0:
        return 0.0
    z = (ctx.raw - np.mean(ctx.raw)) / sd
    return float(np.mean(z ** 3))


def _fn_kurtosis(ctx: SharedSignalContext) -> float:
    sd = ctx.std
    if sd == 0.0:
        return 0.0
    z = (ctx.raw - np.mean(ctx.raw)) / sd
    return float(np.mean(z ** 4) - 3.0)


def _fn_corr_dim_d2(ctx: SharedSignalContext) -> float:
    d = ctx.pdist(dim=5, tau=ctx.default_tau)
    if d is None or len(d) < 15:
        return float("nan")
    rs = np.percentile(d, [10, 25, 50, 75])
    if np.any(rs <= 0.0) or len(np.unique(rs)) < 2:
        return float("nan")
    cs = [float(np.mean(d < r)) for r in rs]
    if any(c <= 0.0 for c in cs):
        return float("nan")
    return float(np.polyfit(np.log(rs), np.log(cs), 1)[0])


def _fn_grassberger_procaccia(ctx: SharedSignalContext) -> float:
    slopes = []
    for dim in (3, 4, 5):
        d = ctx.pdist(dim=dim, tau=ctx.default_tau)
        if d is None or len(d) < 15:
            continue
        rs = np.percentile(d, [10, 25, 50, 75])
        if np.any(rs <= 0.0) or len(np.unique(rs)) < 2:
            continue
        cs = [float(np.mean(d < r)) for r in rs]
        if all(c > 0.0 for c in cs):
            slopes.append(float(np.polyfit(np.log(rs), np.log(cs), 1)[0]))
    return float(np.median(slopes)) if slopes else float("nan")


def _fn_information_d1(ctx: SharedSignalContext, dim: int = 3, bins: int = 8) -> float:
    if ctx.ptp == 0.0:
        return float("nan")
    emb = ctx.embedding(dim=dim, tau=ctx.default_tau)
    if emb is None:
        return float("nan")
    hist, _ = np.histogramdd(emb, bins=bins)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist.ravel() / tot
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)) / math.log(bins))


def _fn_two_nn(ctx: SharedSignalContext) -> float:
    res = ctx.knn(dim=5, k=2, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    _, dists, _ = res
    ratio = dists[:, 1] / np.maximum(dists[:, 0], 1e-12)
    ratio = ratio[np.isfinite(ratio) & (ratio > 1.0)]
    if len(ratio) < 10:
        return float("nan")
    return float(1.0 / np.mean(np.log(ratio)))


def _fn_danco(ctx: SharedSignalContext) -> float:
    res = ctx.knn(dim=5, k=6, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    emb, nd, nn_idx = res
    ok = (nd[:, 0] > 1e-12) & np.isfinite(nd[:, -1])
    if int(np.sum(ok)) < 10:
        return float("nan")
    ratios = np.log(nd[ok, -1:] / np.maximum(nd[ok, :-1], 1e-12))
    means = np.mean(ratios, axis=1)
    means = means[means > 0.0]
    if len(means) < 10:
        return float("nan")
    d_mle = float(np.mean(1.0 / means))

    v1 = emb[nn_idx[:, 0]] - emb
    v2 = emb[nn_idx[:, 1]] - emb
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-12) & (n2 > 1e-12)
    if int(np.sum(valid)) >= 10:
        cos_v = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
        mean_cos2 = float(np.mean(cos_v ** 2))
        if mean_cos2 > 1e-8:
            d_ang = 1.0 / mean_cos2
            d_val = 2.0 / (1.0 / d_mle + 1.0 / d_ang) if d_ang < d_mle else d_mle
            return float(min(d_val, float(emb.shape[1])))
    return float(min(d_mle, float(emb.shape[1])))


def _fn_visibility_graph(ctx: SharedSignalContext) -> float:
    adj = ctx.visibility_adjacency()
    if adj is None:
        return float("nan")
    deg = np.sum(adj, axis=1)
    deg = deg[deg >= 2]
    if len(deg) < 10:
        return float("nan")
    dmin = float(np.min(deg))
    denom = float(np.sum(np.log(deg / (dmin - 0.5))))
    return float(1.0 + len(deg) / denom) if denom > 1e-12 else float("nan")


def _fn_fisher_dimension(ctx: SharedSignalContext, bins: int = 16) -> float:
    if ctx.std == 0.0:
        return float("nan")
    hist, _ = np.histogram(ctx.raw, bins=bins, density=True)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist / tot
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p)))) if len(p) else float("nan")


def _fn_levina_bickel(ctx: SharedSignalContext) -> float:
    """Classe 3 : embed=8 pour ne pas brider artificiellement d <= 2."""
    res = ctx.knn(dim=8, k=10, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    _, dists, _ = res
    dists = np.maximum(dists, 1e-12)
    vals = np.mean(np.log(dists[:, -1:] / dists[:, :-1]), axis=1)
    vals = vals[vals > 0.0]
    return float(1.0 / np.mean(vals)) if len(vals) else float("nan")


def _fn_pca_participation(ctx: SharedSignalContext) -> float:
    """Classe 3 : embed=8 pour autoriser PR > 4 en haute dimension."""
    emb = ctx.embedding(dim=8, tau=ctx.default_tau)
    if emb is None:
        return float("nan")
    w = np.linalg.eigvalsh(np.cov(emb.T))
    w = w[w > 0.0]
    if len(w) == 0:
        return float("nan")
    p = w / np.sum(w)
    return float(1.0 / np.sum(p * p))


def _fn_local_pca(ctx: SharedSignalContext) -> float:
    """Classe 3 : embed=8, k=20."""
    res = ctx.knn(dim=8, k=20, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    emb, _, nn_idx = res
    neighbors = emb[nn_idx]
    centered = neighbors - np.mean(neighbors, axis=1, keepdims=True)
    covs = np.einsum("nki,nkj->nij", centered, centered) / max(nn_idx.shape[1] - 1, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(covs), 0.0)
    sums = np.sum(eigvals, axis=1)
    ok = sums > 0.0
    if not np.any(ok):
        return float("nan")
    q = eigvals[ok] / sums[ok, None]
    pr = 1.0 / np.sum(q * q, axis=1)
    return float(np.median(pr))


def _fn_graph_cluster(ctx: SharedSignalContext) -> float:
    adj = ctx.visibility_adjacency()
    if adj is None:
        return float("nan")
    A = adj.astype(np.float64)
    deg = np.sum(A, axis=1)
    tri = np.diag(A @ A @ A)
    denom = deg * (deg - 1.0)
    ok = denom > 0.0
    if not np.any(ok):
        return 0.0
    return float(np.mean(tri[ok] / denom[ok]))


def _fn_persistent_homology(ctx: SharedSignalContext) -> float:
    """H0 entropie persistante via MST en C (scipy.sparse.csgraph) avec repli Union-Find."""
    emb = ctx.embedding(dim=2, tau=ctx.default_tau, cap=180)
    if emb is None or len(emb) < 20:
        return float("nan")
    n = len(emb)
    if _scipy_pdist is not None and _scipy_mst is not None:
        from scipy.spatial.distance import squareform
        dmat = squareform(_scipy_pdist(emb, metric="euclidean"))
        mst = _scipy_mst(dmat)
        d_arr = mst.data
    else:
        diff = emb[:, None, :] - emb[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=2))
        iu, ju = np.triu_indices(n, k=1)
        weights = dmat[iu, ju]
        order = np.argsort(weights)
        parent = np.arange(n, dtype=int)

        def _find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        deaths = []
        for idx in order:
            ra = _find(int(iu[idx]))
            rb = _find(int(ju[idx]))
            if ra != rb:
                parent[rb] = ra
                deaths.append(float(weights[idx]))
                if len(deaths) == n - 1:
                    break
        d_arr = np.asarray(deaths, dtype=np.float64)
    d_arr = d_arr[d_arr > 0.0]
    if len(d_arr) < 3:
        return float("nan")
    p = d_arr / np.sum(d_arr)
    return float(-np.sum(p * np.log(p)))


def _fn_mfa(ctx: SharedSignalContext) -> float:
    h = ctx.mfdfa_h((-4.0, -2.0, 0.0, 2.0, 4.0))
    if h is None or int(np.sum(np.isfinite(h))) < 3:
        return float("nan")
    return float(np.nanmax(h) - np.nanmin(h))


def _fn_mfdfa_spectrum(ctx: SharedSignalContext) -> float:
    qs = (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0)
    h = ctx.mfdfa_h(qs)
    if h is None or int(np.sum(np.isfinite(h))) < 4:
        return float("nan")
    tau = np.asarray(qs) * h - 1.0
    ok = np.isfinite(tau)
    return float(np.nanmax(tau[ok]) - np.nanmin(tau[ok]))


def _fn_lyapunov_rosenstein(ctx: SharedSignalContext, max_t: int = 10) -> float:
    res = ctx.knn(dim=3, k=1, tau=ctx.default_tau)
    if res is None:
        return float("nan")
    emb, _, nn_idx = res
    n = len(emb)
    if n <= max_t + 5:
        return float("nan")
    nn = nn_idx[:, 0]
    divs, ts = [], []
    for dt in range(1, max_t + 1):
        valid = (np.arange(n) + dt < n) & (nn + dt < n) & (np.abs(np.arange(n) - nn) > 2)
        if int(np.sum(valid)) < 5:
            continue
        i_idx = np.where(valid)[0]
        dist = np.linalg.norm(emb[i_idx + dt] - emb[nn[i_idx] + dt], axis=1)
        dist = dist[dist > 1e-12]
        if len(dist) >= 5:
            divs.append(float(np.mean(np.log(dist))))
            ts.append(float(dt))
    if len(ts) < 3:
        return float("nan")
    return float(np.polyfit(ts, divs, 1)[0])


# ==============================================================================
# 5. CLASSE AGENT & REGISTRE COMPLET DES 29 AGENTS
# ==============================================================================

class EstimatorAgent:
    """Agent autonome encapsulant un estimateur, son contrat, son exécution et son audit nul."""

    def __init__(self, contract: EstimatorContract, fn: Callable[[SharedSignalContext], float]) -> None:
        self.contract = contract
        self._fn = fn

    def run(self, ctx: SharedSignalContext) -> AgentResult:
        t0 = time.perf_counter()
        if ctx.n < self.contract.min_points:
            return AgentResult(
                name=self.contract.name,
                tlog_class=self.contract.tlog_class,
                is_dimension=self.contract.is_dimension,
                value=float("nan"),
                status="insufficient_data",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if ctx.std == 0.0:
            return AgentResult(
                name=self.contract.name,
                tlog_class=self.contract.tlog_class,
                is_dimension=self.contract.is_dimension,
                value=float("nan"),
                status="degenerate",
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
            )
        try:
            val = float(self._fn(ctx))
            if not math.isfinite(val):
                status = "error"
            else:
                lo_b, hi_b = self.contract.bounds
                status = "ok" if (lo_b <= val <= hi_b) else "out_of_expected_range"
        except Exception:
            val = float("nan")
            status = "error"
        return AgentResult(
            name=self.contract.name,
            tlog_class=self.contract.tlog_class,
            is_dimension=self.contract.is_dimension,
            value=val,
            status=status,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def audit_against_null(
        self,
        ctx: SharedSignalContext,
        surrogate_contexts: Sequence[SharedSignalContext],
    ) -> AgentResult:
        res = self.run(ctx)
        n_req = len(surrogate_contexts)
        res.n_surrogates_requested = n_req
        if res.status not in ("ok", "out_of_expected_range"):
            res.n_surrogates_failed = n_req
            return res
        null_vals: List[float] = []
        valid_indices: List[int] = []
        all_statuses: List[str] = []
        all_vals: List[Optional[float]] = []
        n_oor = 0
        n_fail = 0
        for idx_s, sctx in enumerate(surrogate_contexts):
            sr = self.run(sctx)
            all_statuses.append(sr.status)
            if sr.status in ("ok", "out_of_expected_range") and math.isfinite(sr.value):
                null_vals.append(sr.value)
                valid_indices.append(idx_s)
                all_vals.append(float(sr.value))
                if sr.status == "out_of_expected_range":
                    n_oor += 1
            else:
                all_vals.append(None)
                n_fail += 1
        n_val = len(null_vals)
        res.n_surrogates_valid = n_val
        res.n_surrogates_out_of_range = n_oor
        res.n_surrogates_failed = n_fail
        res.p_min_effective = (1.0 / (n_val + 1.0)) if n_val > 0 else None
        res.surrogate_valid_indices = valid_indices
        res.surrogate_statuses = all_statuses
        res.surrogate_all_values = all_vals
        if n_val >= 3:
            arr = np.asarray(null_vals, dtype=np.float64)
            mu = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1))
            res.null_mean = mu
            res.null_std = sd
            res.z_vs_null = (res.value - mu) / sd if sd > 1e-12 else 0.0
            exceed = int(np.sum(np.abs(arr - mu) >= abs(res.value - mu)))
            res.p_vs_null = (exceed + 1.0) / (n_val + 1.0)
            # Symmetric rank statistic on S = {S_obs, S_1, ..., S_B} centered at median(S)
            combined = np.concatenate(([res.value], arr))
            c_med = float(np.median(combined))
            exceed_sym = int(np.sum(np.abs(combined - c_med) >= abs(res.value - c_med)))
            res.p_vs_null_sym = exceed_sym / float(n_val + 1)
            res.surrogate_values = null_vals
        return res


def build_29_estimator_agents() -> Dict[str, EstimatorAgent]:
    """Construit les 29 agents canoniques alignés sur les 4 classes T_log."""
    specs: List[Tuple[EstimatorContract, Callable[[SharedSignalContext], float]]] = [
        # --- Classe 1 : Saturation (d < 4, courbes 1D) ---
        (EstimatorContract("Higuchi", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N*kmax)"), _fn_higuchi),
        (EstimatorContract("DFA", TLogClass.C1_SATURATION, True, 40, 1, (0.0, 2.0), "O(N)", "D = 2 - alpha_DFA"), _fn_dfa_dim),
        (EstimatorContract("Katz", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N)", "Boundary-sensitive under circular IAAFT on autocorrelated processes", True, False, True), _fn_katz),
        (EstimatorContract("Petrosian", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N)"), _fn_petrosian),
        (EstimatorContract("Sevcik", TLogClass.C1_SATURATION, True, 20, 1, (1.0, 2.0), "O(N)"), _fn_sevcik),
        (EstimatorContract("BoxCounting", TLogClass.C1_SATURATION, True, 30, 1, (1.0, 2.0), "O(N)"), _fn_boxcount),
        (EstimatorContract("PermutationEntropy", TLogClass.C1_SATURATION, False, 20, 3, (0.0, 1.0), "O(N)"), _fn_perm_entropy),

        # --- Classe 2 : Criticité (d ~ 4, géométrie locale & transitions) ---
        (EstimatorContract("CorrelationD2", TLogClass.C2_CRITICALITY, True, 50, 5, (0.0, 5.0), "O(M^2)"), _fn_corr_dim_d2),
        (EstimatorContract("GrassbergerProcaccia", TLogClass.C2_CRITICALITY, True, 50, 5, (0.0, 5.0), "O(M^2)"), _fn_grassberger_procaccia),
        (EstimatorContract("InformationD1", TLogClass.C2_CRITICALITY, True, 50, 3, (0.0, 3.0), "O(N)"), _fn_information_d1),
        (EstimatorContract("TwoNN", TLogClass.C2_CRITICALITY, True, 30, 5, (0.0, 5.0), "O(M log M)"), _fn_two_nn),
        (EstimatorContract("Danco", TLogClass.C2_CRITICALITY, True, 30, 5, (0.0, 5.0), "O(M log M)"), _fn_danco),
        (EstimatorContract("VisibilityGraph", TLogClass.C2_CRITICALITY, False, 30, 1, (1.0, 6.0), "O(N^2)"), _fn_visibility_graph),
        (EstimatorContract("FisherDimension", TLogClass.C2_CRITICALITY, False, 20, 1, (1.0, 16.0), "O(N)", "Invariant under exact-amplitude IAAFT", True, True), _fn_fisher_dimension),

        # --- Classe 3 : Divergence (d > 4, haute dimension & complexité combinatoire) ---
        (EstimatorContract("LevinaBickel", TLogClass.C3_DIVERGENCE, True, 40, 8, (0.0, 8.0), "O(M log M)"), _fn_levina_bickel),
        (EstimatorContract("PCA_Participation", TLogClass.C3_DIVERGENCE, True, 30, 8, (1.0, 8.0), "O(M*d^2)"), _fn_pca_participation),
        (EstimatorContract("LocalPCA", TLogClass.C3_DIVERGENCE, True, 40, 8, (1.0, 8.0), "O(M*k*d^2)"), _fn_local_pca),
        (EstimatorContract("GraphCluster", TLogClass.C3_DIVERGENCE, False, 30, 1, (0.0, 1.0), "O(N^2)"), _fn_graph_cluster),
        (EstimatorContract("PersistentHomology", TLogClass.C3_DIVERGENCE, False, 25, 2, (0.0, 6.0), "O(M^2 log M)"), _fn_persistent_homology),
        (EstimatorContract("MFA", TLogClass.C3_DIVERGENCE, False, 40, 1, (0.0, 3.0), "O(N)"), _fn_mfa),
        (EstimatorContract("KolmogorovLZ", TLogClass.C3_DIVERGENCE, False, 20, 1, (0.0, 2.0), "O(N^2)"), _fn_lz_complexity),

        # --- Classe 4 : Null & Dynamique non-dimensionnelle ---
        (EstimatorContract("Hurst", TLogClass.C4_NULL, False, 40, 1, (0.0, 1.0), "O(N)"), _fn_hurst_rs),
        (EstimatorContract("SampleEn", TLogClass.C4_NULL, False, 30, 2, (0.0, 5.0), "O(M^2)"), _fn_sample_entropy),
        (EstimatorContract("SpectralBeta", TLogClass.C4_NULL, False, 20, 1, (-4.0, 4.0), "O(N log N)", "Unreliable under IAAFT (approx spectrum)", False), _fn_spectral_beta),
        (EstimatorContract("LyapunovRosenstein", TLogClass.C4_NULL, False, 40, 3, (-1.0, 2.0), "O(M log M)"), _fn_lyapunov_rosenstein),
        (EstimatorContract("MFDFASpectrum", TLogClass.C4_NULL, False, 40, 1, (0.0, 30.0), "O(N)", "Soft alert bounds; non-truncating"), _fn_mfdfa_spectrum),
        (EstimatorContract("Autocorr1", TLogClass.C4_NULL, False, 15, 1, (-1.0, 1.0), "O(N)"), _fn_autocorr1),
        (EstimatorContract("Skewness", TLogClass.C4_NULL, False, 15, 1, (-10.0, 10.0), "O(N)", "Invariant under exact-amplitude IAAFT", True, True), _fn_skew),
        (EstimatorContract("Kurtosis", TLogClass.C4_NULL, False, 15, 1, (-3.0, 50.0), "O(N)", "Invariant under exact-amplitude IAAFT", True, True), _fn_kurtosis),
    ]
    agents = {contract.name: EstimatorAgent(contract, fn) for contract, fn in specs}
    assert len(agents) == 29
    return agents


# ==============================================================================
# 6. ORCHESTRATEUR & TRIANGULATION HOLOGRAPHIQUE (VOIE 2)
# ==============================================================================


def compute_maxT_global_pvalue(
    results: Dict[str, AgentResult],
    agents: Dict[str, EstimatorAgent],
    n_surrogates_requested: Optional[int] = None,
    n_surrogates_generated: Optional[int] = None,
    alpha: float = 0.03,
    exclude_boundary_sensitive: Optional[bool] = None,
    auto_exclude_boundary_acf_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    v8.13.0 : MaxT symétrique avec préservation stricte de l'appariement
    inter-substituts par intersection des indices valides, et exclusion
    automatique des agents sensibles aux bords IAAFT (``Katz``) lorsque
    ``|Autocorr1| > auto_exclude_boundary_acf_threshold`` (défaut 0.50).
    """
    ac_res = results.get("Autocorr1")
    obs_lag1_acf = (
        float(ac_res.value)
        if (ac_res is not None and math.isfinite(float(ac_res.value)))
        else float("nan")
    )
    if exclude_boundary_sensitive is None:
        auto_triggered = bool(
            math.isfinite(obs_lag1_acf)
            and abs(obs_lag1_acf) > float(auto_exclude_boundary_acf_threshold)
        )
        eff_exclude_boundary = auto_triggered
    else:
        auto_triggered = False
        eff_exclude_boundary = bool(exclude_boundary_sensitive)

    excluded_boundary: List[str] = []
    candidates: Dict[str, Dict[int, float]] = {}
    for nm, ag in agents.items():
        if not ag.contract.iaaft_calibratable:
            continue
        if eff_exclude_boundary and ag.contract.iaaft_boundary_sensitive:
            excluded_boundary.append(nm)
            continue
        r = results.get(nm)
        if (
            r is None
            or not math.isfinite(r.value)
            or r.surrogate_values is None
            or r.surrogate_valid_indices is None
            or len(r.surrogate_values) < 10
        ):
            continue
        candidates[nm] = dict(zip(r.surrogate_valid_indices, r.surrogate_values))

    if len(candidates) < 2:
        return {
            "status": "unavailable",
            "p_maxT_global": None,
            "p_maxT_by_agent": {},
            "M_observed": None,
            "M_null_95": None,
            "driver_agent": None,
            "agents_tested": len(candidates),
            "n_surrogates_used": 0,
            "alignment_method": "index_intersection_v8.10.6",
        }

    common_indices = sorted(set.intersection(*(set(m.keys()) for m in candidates.values())))
    if len(common_indices) < 10:
        return {
            "status": "insufficient_aligned_surrogates",
            "p_maxT_global": None,
            "p_maxT_by_agent": {},
            "M_observed": None,
            "M_null_95": None,
            "driver_agent": None,
            "agents_tested": len(candidates),
            "n_surrogates_used": len(common_indices),
            "alignment_method": "index_intersection_v8.10.6",
        }

    valid_names = sorted(candidates.keys())
    obs_vec = np.array([float(results[nm].value) for nm in valid_names], dtype=np.float64)
    mat = np.array([[candidates[nm][idx] for nm in valid_names] for idx in common_indices], dtype=np.float64)

    comb = np.vstack([obs_vec[None, :], mat])
    med = np.median(comb, axis=0)
    mad = np.median(np.abs(comb - med), axis=0) * 1.4826
    std_c = np.std(comb, axis=0)
    scale = np.where(mad > 1e-12, mad, np.where(std_c > 1e-12, std_c, 0.0))

    z_comb = np.zeros_like(comb)
    nonzero = scale > 0.0
    z_comb[:, nonzero] = (comb[:, nonzero] - med[nonzero]) / scale[nonzero]

    m_all = np.max(np.abs(z_comb), axis=1)
    m_obs = float(m_all[0])
    m_surr = m_all[1:]
    p_glob = float(np.sum(m_all >= m_obs)) / float(len(m_all))
    abs_obs_z = np.abs(z_comb[0])
    p_by_agent: Dict[str, float] = {
        valid_names[j]: float(np.sum(m_all >= abs_obs_z[j])) / float(len(m_all))
        for j in range(len(valid_names))
    }
    driver_idx = int(np.argmax(abs_obs_z))
    n_common = len(common_indices)
    n_req = int(n_surrogates_requested) if n_surrogates_requested is not None else max(
        (int(r.n_surrogates_requested) for r in results.values()), default=0
    )
    n_gen = int(n_surrogates_generated) if n_surrogates_generated is not None else n_req
    min_b_req = int(math.ceil(1.0 / max(float(alpha), 1e-12) - 1.0))
    retention = float(n_common / max(n_req, 1))
    return {
        "status": "ok",
        "p_maxT_global": p_glob,
        "p_maxT_by_agent": p_by_agent,
        "M_observed": m_obs,
        "M_null_95": float(np.percentile(m_surr, 95)),
        "driver_agent": valid_names[driver_idx],
        "agents_tested": len(valid_names),
        "n_surrogates_used": n_common,
        "n_surrogates_dropped": max(n_req - n_common, 0),
        "alignment_method": "index_intersection_v8.10.6",
        "p_min_effective": 1.0 / (n_common + 1.0),
        "alpha": float(alpha),
        "min_surrogates_required_for_alpha": min_b_req,
        "n_surrogates_requested": n_req,
        "n_surrogates_generated": n_gen,
        "n_surrogates_common": n_common,
        "common_surrogate_indices": common_indices,
        "surrogate_retention_ratio": retention,
        "surrogate_retention_vs_generated": float(n_common / max(n_gen, 1)),
        "maxT_inference_status": "ok" if n_common >= min_b_req else f"underpowered_for_alpha_{alpha}",
        "retention_warning": "intersection retention < 0.80" if retention < 0.80 else None,
        "agents_excluded_non_calibratable": [nm for nm, ag in agents.items() if not ag.contract.iaaft_calibratable],
        "agents_iaaft_invariant_marginal": [nm for nm, ag in agents.items() if ag.contract.iaaft_invariant_marginal],
        "agents_iaaft_boundary_sensitive": [nm for nm, ag in agents.items() if ag.contract.iaaft_boundary_sensitive],
        "exclude_boundary_sensitive": bool(eff_exclude_boundary),
        "auto_boundary_exclusion_triggered": bool(auto_triggered),
        "auto_exclude_boundary_acf_threshold": float(auto_exclude_boundary_acf_threshold),
        "observed_lag1_autocorr": obs_lag1_acf if math.isfinite(obs_lag1_acf) else None,
        "agents_excluded_boundary_sensitive": sorted(excluded_boundary),
        "agents_excluded_insufficient": [nm for nm in agents if nm not in candidates],
    }


def _rk4_rossler(n: int, dt: float = 0.05, warmup: int = 1000, seed: int = 42) -> np.ndarray:
    """4th-order Runge-Kutta integration for Rossler attractor (avoids Euler geometric distortion)."""
    rg = np.random.default_rng(seed)
    state = np.array([0.1 + rg.normal(0.0, 0.02), 0.1, 0.1], dtype=np.float64)

    def _f(s: np.ndarray) -> np.ndarray:
        x, y, z = s
        return np.array([-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)], dtype=np.float64)

    for _ in range(warmup):
        k1 = _f(state)
        k2 = _f(state + 0.5 * dt * k1)
        k3 = _f(state + 0.5 * dt * k2)
        k4 = _f(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k1 = _f(state)
        k2 = _f(state + 0.5 * dt * k1)
        k3 = _f(state + 0.5 * dt * k2)
        k4 = _f(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[i] = state[0]
    return (out - np.mean(out)) / max(float(np.std(out)), 1e-9)


def audit_iaaft_spectral_leakage(
    n: int = 300,
    n_surrogates: int = 99,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Measure relative L2 FFT amplitude error (eps_FFT) introduced by IAAFT rank-matching
    on RK4 Rossler@15dB and AR(2)@warm300, and correlate eps_FFT with agent values across surrogates.
    """
    from scipy.stats import spearmanr
    orch = MultiAgentOrchestrator(max_workers=1)
    rg = np.random.default_rng(seed)

    ross = _rk4_rossler(n=n, seed=seed) + rg.normal(0.0, 10.0 ** (-15.0 / 20.0), n)
    tot_ar = n + 300
    ar2 = np.zeros(tot_ar)
    for i in range(2, tot_ar):
        ar2[i] = 1.2 * ar2[i - 1] - 0.5 * ar2[i - 2] + rg.normal(0.0, 0.3)
    ar2 = ar2[300:]

    watch_agents = ("PCA_Participation", "Higuchi", "Katz", "LevinaBickel", "SampleEn", "PermutationEntropy", "SpectralBeta")
    out: Dict[str, Any] = {}
    for label, sig in (("rossler_rk4_15db", ross), ("ar2_warm300", ar2)):
        ctx = SharedSignalContext(sig)
        amp_orig = np.abs(np.fft.rfft(ctx.raw))
        norm_orig = max(float(np.linalg.norm(amp_orig)), 1e-12)
        rng_s = np.random.default_rng(seed + 101)
        surrs = [generate_surrogate(ctx.raw, mode="iaaft", rng=rng_s) for _ in range(n_surrogates)]
        s_ctxs = [SharedSignalContext(s) for s in surrs]
        eps_fft = [float(np.linalg.norm(amp_orig - np.abs(np.fft.rfft(sc.raw))) / norm_orig) for sc in s_ctxs]

        agent_corrs: Dict[str, Dict[str, Any]] = {}
        for an in watch_agents:
            ag = orch.agents[an]
            obs_r = ag.audit_against_null(ctx, s_ctxs)
            vals = obs_r.surrogate_values or []
            if len(vals) == len(eps_fft) and len(vals) >= 10 and float(np.std(vals)) > 1e-12:
                rho, p_sp = spearmanr(eps_fft, vals)
                agent_corrs[an] = {
                    "p_vs_null": obs_r.p_vs_null,
                    "spearman_rho_eps_fft": float(rho) if math.isfinite(rho) else 0.0,
                    "spearman_p": float(p_sp) if math.isfinite(p_sp) else 1.0,
                }
            else:
                agent_corrs[an] = {"p_vs_null": obs_r.p_vs_null, "spearman_rho_eps_fft": 0.0, "spearman_p": 1.0}
        out[label] = {
            "mean_eps_fft": float(np.mean(eps_fft)),
            "max_eps_fft": float(np.max(eps_fft)),
            "agents": agent_corrs,
        }
    return out


class MultiAgentOrchestrator:
    """
    Exécute les 29 agents sur un contexte partagé et construit le vecteur
    holographique Voie 2 [d_sat, d_crit, d_div, d_null] sans moyennage inter-classes.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self.agents = build_29_estimator_agents()
        self.max_workers = max_workers

    def analyze(
        self,
        series: Sequence[float],
        n_surrogates: int = 0,
        surrogate_mode: str = "iaaft",
        seed: int = 42,
        parallel: bool = False,
        tau_strategy: str = "fixed",
        tau: Optional[int] = None,
        alpha: float = 0.03,
        exclude_boundary_sensitive: Optional[bool] = None,
        auto_exclude_boundary_acf_threshold: float = 0.50,
    ) -> HolographicVector:
        arr_raw = np.asarray(series, dtype=np.float64).ravel()
        arr_fin = arr_raw[np.isfinite(arr_raw)]
        if tau is not None:
            tau_eff = max(1, int(tau))
        elif tau_strategy == "acf":
            tau_eff = _acf_tau(arr_fin)
        elif tau_strategy == "ami":
            tau_eff = _ami_tau(arr_fin)
        else:
            tau_eff = 1
        ctx = SharedSignalContext(arr_fin, default_tau=tau_eff)
        surr_ctxs: List[SharedSignalContext] = []
        if n_surrogates > 0 and ctx.n >= 20:
            rng = np.random.default_rng(seed)
            surr_ctxs = [
                SharedSignalContext(generate_surrogate(ctx.raw, mode=surrogate_mode, rng=rng), default_tau=tau_eff)
                for _ in range(n_surrogates)
            ]

        def _exec(agent: EstimatorAgent) -> AgentResult:
            if surr_ctxs:
                return agent.audit_against_null(ctx, surr_ctxs)
            return agent.run(ctx)

        if parallel and self.max_workers > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                res_list = list(pool.map(_exec, self.agents.values()))
        else:
            res_list = [_exec(ag) for ag in self.agents.values()]

        results = {r.name: r for r in res_list}

        def _class_median(cls: TLogClass, dim_only: bool = True) -> float:
            vals = [
                r.value for r in res_list
                if r.tlog_class == cls and r.status in ("ok", "out_of_expected_range") and (not dim_only or r.is_dimension)
            ]
            return float(np.median(vals)) if vals else float("nan")

        d_sat = _class_median(TLogClass.C1_SATURATION, dim_only=True)
        d_crit = _class_median(TLogClass.C2_CRITICALITY, dim_only=True)
        d_div = _class_median(TLogClass.C3_DIVERGENCE, dim_only=True)
        c4_vals = [abs(r.value) for r in res_list if r.tlog_class == TLogClass.C4_NULL and r.status in ("ok", "out_of_expected_range")]
        d_null_score = float(np.median(c4_vals)) if c4_vals else float("nan")

        log_n = math.log(max(ctx.n, 2))
        tlog_sat = (d_sat - 4.0) * log_n if math.isfinite(d_sat) else float("nan")
        tlog_crit = (d_crit - 4.0) * log_n if math.isfinite(d_crit) else float("nan")
        tlog_div = (d_div - 4.0) * log_n if math.isfinite(d_div) else float("nan")

        tension_gap = (d_div - d_sat) if (math.isfinite(d_div) and math.isfinite(d_sat)) else float("nan")

        # v8.9.5: NONLINEAR_STRUCTURE uses PermutationEntropy empirical IAAFT p-value only (Levina kept secondary)
        p_perm_en = results["PermutationEntropy"].p_vs_null if "PermutationEntropy" in results else None
        has_nl = (p_perm_en is not None and p_perm_en <= 0.03)

        # Calibrated surrogate check for DIVERGENT / TENSION_SPLIT when surrogates are available
        surr_div_p = results["LevinaBickel"].p_vs_null if "LevinaBickel" in results else None
        perm_valid_n = results["PermutationEntropy"].n_surrogates_valid if "PermutationEntropy" in results else 0
        lev_valid_n = results["LevinaBickel"].n_surrogates_valid if "LevinaBickel" in results else 0
        if surr_ctxs and ((len(surr_ctxs) + 1) * 0.03 < 1.0):
            sig = "UNDERPOWERED_SURROGATES"
        elif surr_ctxs and ((perm_valid_n + 1) * 0.03 < 1.0):
            sig = "INSUFFICIENT_VALID_SURROGATES"
        elif has_nl:
            sig = "NONLINEAR_STRUCTURE"
        elif surr_ctxs:
            if (lev_valid_n + 1) * 0.03 < 1.0:
                sig = "INSUFFICIENT_VALID_SURROGATES"
            elif surr_div_p is not None and surr_div_p <= 0.03:
                sig = "DIM_ANOMALY_VS_SURROGATE"
            else:
                sig = "LINEAR_OR_STOCHASTIC_NULL"
        else:
            # Descriptive heuristic thresholds when n_surrogates == 0 (exploratory only)
            if math.isfinite(tension_gap) and tension_gap > 2.5:
                sig = "TENSION_SPLIT"
            elif math.isfinite(d_div) and d_div > 4.2:
                sig = "DIVERGENT"
            else:
                sig = "SATURATED"

        eff_excl_arg = (
            False
            if (exclude_boundary_sensitive is None and surrogate_mode != "iaaft")
            else exclude_boundary_sensitive
        )
        maxt_info = (
            compute_maxT_global_pvalue(
                results,
                self.agents,
                n_surrogates_requested=len(surr_ctxs),
                n_surrogates_generated=len(surr_ctxs),
                alpha=float(alpha),
                exclude_boundary_sensitive=eff_excl_arg,
                auto_exclude_boundary_acf_threshold=float(auto_exclude_boundary_acf_threshold),
            )
            if surr_ctxs
            else {}
        )
        ac_res_hv = results.get("Autocorr1")
        lag1_val = (
            float(ac_res_hv.value)
            if (ac_res_hv is not None and math.isfinite(float(ac_res_hv.value)))
            else None
        )
        return HolographicVector(
            n_points=ctx.n,
            d_sat=d_sat,
            d_crit=d_crit,
            d_div=d_div,
            d_null_score=d_null_score,
            tension_gap=tension_gap,
            tlog_sat=tlog_sat,
            tlog_crit=tlog_crit,
            tlog_div=tlog_div,
            regime_signature=sig,
            tau_used=tau_eff,
            tau_strategy=tau_strategy,
            p_maxT_global=maxt_info.get("p_maxT_global"),
            p_maxT_by_agent=maxt_info.get("p_maxT_by_agent"),
            M_maxT_obs=maxt_info.get("M_observed"),
            M_maxT_null95=maxt_info.get("M_null_95"),
            maxT_driver_agent=maxt_info.get("driver_agent"),
            maxT_boundary_excluded_agents=maxt_info.get("agents_excluded_boundary_sensitive"),
            lag1_autocorr=lag1_val,
            n_input=ctx.n_input,
            n_dropped_nonfinite=ctx.n_dropped_nonfinite,
            nan_policy=ctx.nan_policy,
            results=results,
        )




def batch_evaluate_windows(
    windows: Sequence[Sequence[float]],
    max_workers: int = 4,
    n_surrogates: int = 0,
    surrogate_mode: str = "iaaft",
) -> List[HolographicVector]:
    """Evaluate multiple windows concurrently with SharedSignalContext per window."""
    orch = MultiAgentOrchestrator(max_workers=1)
    if max_workers > 1 and len(windows) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(
                lambda w: orch.analyze(w, n_surrogates=n_surrogates, surrogate_mode=surrogate_mode, parallel=False),
                windows,
            ))
    return [orch.analyze(w, n_surrogates=n_surrogates, surrogate_mode=surrogate_mode, parallel=False) for w in windows]



