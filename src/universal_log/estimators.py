"""29 complexity, entropy, fractal, correlation, and topological estimators.

Includes bug fixes and vectorization over v7.1.5:
- Fixed ``est_lz_complexity`` (Kaspar-Schuster LZ76 algorithm; previous ``i > 0`` bug
  caused constant output ``log2(n)/n`` for every signal).
- Fixed ``est_boxcount`` (true 2D Minkowski-Bouligand polyline box counting in [1, 2]).
- Fixed ``est_higuchi`` (standard ``N_m = len(idx) - 1`` normalization and constant guard).
- Fixed ``est_hurst_rs`` (averaged R/S across all non-overlapping sub-blocks per scale).
- Fixed ``est_lyapunov_rosenstein`` (added Theiler temporal exclusion window).
- Removed dead duplicate ``est_danco`` definition; kept explicit NaN placeholder.
- Vectorized ``_mfdfa_q_spectrum``, ``est_dfa``, ``est_local_pca``, ``est_perm_entropy``,
  ``est_sample_entropy`` (via cKDTree), and shared visibility-graph adjacency in
  ``apply_estimators()``.
- Implemented true permutation-null calibration for ``compute_tlog()`` (P8).
"""

from __future__ import annotations

# --- internal package imports ---
from .data import _finite, _safe_float
from .agents import MultiAgentOrchestrator, SharedSignalContext
# --- end internal package imports ---

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist



def _embed(x: Any, dim: int = 2, tau: int = 1) -> Optional[np.ndarray]:
    """Delay-embed a 1D series into shape (L, dim)."""
    xf = _finite(x)
    if len(xf) < (dim - 1) * tau + 2:
        return None
    n = len(xf)
    length = n - (dim - 1) * tau
    return np.column_stack([xf[i * tau : i * tau + length] for i in range(dim)])


def est_higuchi(x: Any, kmax: int = 10) -> float:
    """Higuchi fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 20 or np.ptp(xf) == 0.0:
        return float("nan")
    lk: List[float] = []
    ks_used: List[int] = []
    for k in range(1, min(kmax, n // 4) + 1):
        lm: List[float] = []
        for m in range(k):
            idx = np.arange(m, n, k)
            n_intervals = len(idx) - 1
            if n_intervals < 1:
                continue
            curve_len = float(np.sum(np.abs(np.diff(xf[idx]))))
            lm.append(curve_len * (n - 1) / (n_intervals * k * k))
        if lm:
            mean_lk = float(np.mean(lm))
            if mean_lk > 0.0:
                lk.append(mean_lk)
                ks_used.append(k)
    if len(lk) < 3:
        return float("nan")
    ks_arr = np.asarray(ks_used, dtype=float)
    return float(np.polyfit(np.log(1.0 / ks_arr), np.log(np.asarray(lk)), 1)[0])


def est_katz(x: Any) -> float:
    """Katz fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 10:
        return float("nan")
    length = float(np.sum(np.abs(np.diff(xf))))
    diam = float(np.max(np.abs(xf - xf[0])))
    if length <= 0.0 or diam <= 0.0:
        return float("nan")
    denom = math.log10(n) + math.log10(diam / length)
    if denom == 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(math.log10(n) / denom)


def est_petrosian(x: Any) -> float:
    """Petrosian fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 10 or np.ptp(xf) == 0.0:
        return float("nan")
    d = np.diff(np.sign(np.diff(xf)))
    n_delta = int(np.sum(d != 0))
    if n_delta == 0:
        return float("nan")
    return float(math.log10(n) / (math.log10(n) + math.log10(n / (n + 0.4 * n_delta))))


def est_sevcik(x: Any) -> float:
    """Sevcik fractal dimension estimator."""
    xf = _finite(x)
    n = len(xf)
    if n < 10 or np.ptp(xf) == 0.0:
        return float("nan")
    xn = (xf - np.min(xf)) / np.ptp(xf)
    yn = np.linspace(0.0, 1.0, n)
    length = float(np.sum(np.sqrt(np.diff(xn) ** 2 + np.diff(yn) ** 2)))
    if length <= 0.0:
        return float("nan")
    return float(1.0 + math.log(length) / math.log(2.0 * (n - 1)))


def est_boxcount(x: Any, scales: Sequence[int] = (2, 4, 8, 16)) -> float:
    """2D Minkowski-Bouligand box-counting dimension on normalized (t, x) curve."""
    xf = _finite(x)
    n = len(xf)
    ptp = float(np.ptp(xf))
    if n < 32 or ptp == 0.0:
        return float("nan")

    xn = (xf - np.min(xf)) / ptp
    counts: List[int] = []
    valid_scales: List[int] = []

    for s in scales:
        if s >= n // 2:
            continue
        bx = np.minimum(s - 1, (np.arange(n, dtype=float) / n * s).astype(int))
        by = np.minimum(s - 1, np.floor(xn * s).astype(int))
        # For each x-column, count all y-bins spanned including vertical continuity
        # between consecutive sample points so steep jumps cover intermediate boxes.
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


def est_dfa(x: Any, scales: Sequence[int] = (4, 8, 16, 32)) -> float:
    """Detrended Fluctuation Analysis (order-1, vectorized)."""
    xf = _finite(x)
    n = len(xf)
    if n < 40 or np.ptp(xf) == 0.0:
        return float("nan")
    y = np.cumsum(xf - np.mean(xf))
    fs: List[float] = []
    sc: List[int] = []
    for s in scales:
        if s >= n // 2:
            continue
        m = n // s
        if m < 2:
            continue
        segs = y[: m * s].reshape(m, s)
        t = np.arange(s, dtype=float)
        tc = t - np.mean(t)
        denom = float(np.sum(tc * tc))
        ym = np.mean(segs, axis=1, keepdims=True)
        b = np.sum((segs - ym) * tc[None, :], axis=1, keepdims=True) / denom
        a = ym - b * np.mean(t)
        resid = segs - (a + b * t[None, :])
        rms = float(np.sqrt(np.mean(resid * resid)))
        if rms > 0.0:
            fs.append(rms)
            sc.append(s)
    if len(fs) < 2:
        return float("nan")
    return float(np.polyfit(np.log(np.asarray(sc, dtype=float)), np.log(np.asarray(fs, dtype=float)), 1)[0])


def est_hurst_rs(x: Any) -> float:
    """Rescaled range (R/S) Hurst exponent averaged across non-overlapping blocks."""
    xf = _finite(x)
    n = len(xf)
    if n < 20 or np.ptp(xf) == 0.0:
        return float("nan")
    vals: List[Tuple[int, float]] = []
    for size in sorted({max(8, n // 8), max(8, n // 4), max(8, n // 2), n}):
        if size < 8 or size > n:
            continue
        n_blocks = n // size
        rs_blocks: List[float] = []
        for b in range(n_blocks):
            seg = xf[b * size : (b + 1) * size]
            s = float(np.std(seg, ddof=1))
            if s <= 0.0:
                continue
            dev = np.cumsum(seg - np.mean(seg))
            r = float(np.ptp(dev))
            if r > 0.0:
                rs_blocks.append(r / s)
        if rs_blocks:
            vals.append((size, float(np.mean(rs_blocks))))
    if len(vals) < 2:
        return float("nan")
    return float(np.polyfit(np.log([v[0] for v in vals]), np.log([v[1] for v in vals]), 1)[0])


def est_sample_entropy(x: Any, m: int = 2, r_frac: float = 0.2) -> float:
    """Sample entropy computed via cKDTree (Chebyshev metric) in C."""
    xf = _finite(x)
    n = len(xf)
    if n < 30:
        return float("nan")
    sd = float(np.std(xf, ddof=1))
    r = r_frac * sd
    if r <= 0.0 or not math.isfinite(r):
        return float("nan")

    def _phi(mm: int) -> float:
        emb = np.lib.stride_tricks.sliding_window_view(xf, mm)
        k_len = len(emb)
        if k_len < 2:
            return 0.0
        tree = cKDTree(emb)
        n_pairs = len(tree.query_pairs(r, p=np.inf))
        return (2.0 * n_pairs) / (k_len * (k_len - 1))

    a, b = _phi(m), _phi(m + 1)
    if a <= 0.0 or b <= 0.0:
        return float("nan")
    return float(-math.log(b / a))


def est_perm_entropy(x: Any, order: int = 3, tau: int = 1) -> float:
    """Normalized permutation entropy (vectorized ordinal encoding)."""
    xf = _finite(x)
    n = len(xf)
    span = (order - 1) * tau + 1
    if n < 30 or n < span:
        return float("nan")

    win = np.lib.stride_tricks.sliding_window_view(xf, span)[:, ::tau]
    ranks = np.argsort(np.argsort(win, axis=1, kind="stable"), axis=1)
    powers = (order ** np.arange(order - 1, -1, -1, dtype=np.int64))
    codes = ranks @ powers
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / float(np.sum(counts))
    probs = probs[probs > 0.0]
    if len(probs) == 0:
        return float("nan")
    return float(-np.sum(probs * np.log(probs)) / math.log(math.factorial(order)))


def est_spectral_beta(x: Any) -> float:
    """Spectral exponent beta from log-log power spectrum slope."""
    xf = _finite(x)
    n = len(xf)
    if n < 32 or np.ptp(xf) == 0.0:
        return float("nan")
    spec = np.abs(np.fft.rfft(xf - np.mean(xf))) ** 2
    freq = np.fft.rfftfreq(n)[1:]
    spec = spec[1:]
    mask = (freq > 0.0) & (spec > 0.0)
    if int(np.sum(mask)) < 5:
        return float("nan")
    return float(-np.polyfit(np.log(freq[mask]), np.log(spec[mask]), 1)[0])


def est_lz_complexity(x: Any) -> float:
    """Normalized Lempel-Ziv (LZ76, Kaspar & Schuster 1987) complexity on median-binarized series."""
    xf = _finite(x)
    n = len(xf)
    if n < 20 or np.ptp(xf) == 0.0:
        return float("nan")
    med = float(np.median(xf))
    s = "".join("1" if v > med else "0" for v in xf)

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


def est_autocorr1(x: Any) -> float:
    """Lag-1 Pearson autocorrelation."""
    xf = _finite(x)
    if len(xf) < 10 or np.std(xf) == 0.0:
        return float("nan")
    return float(np.corrcoef(xf[:-1], xf[1:])[0, 1])


def est_skew(x: Any) -> float:
    """Sample skewness."""
    xf = _finite(x)
    if len(xf) < 5 or np.std(xf) == 0.0:
        return float("nan")
    m, s = float(np.mean(xf)), float(np.std(xf))
    return float(np.mean(((xf - m) / s) ** 3))


def est_kurtosis(x: Any) -> float:
    """Excess kurtosis."""
    xf = _finite(x)
    if len(xf) < 5 or np.std(xf) == 0.0:
        return float("nan")
    m, s = float(np.mean(xf)), float(np.std(xf))
    return float(np.mean(((xf - m) / s) ** 4) - 3.0)


def est_corr_dim_d2(x: Any, dim: int = 2) -> float:
    """Correlation dimension D2 estimator."""
    xf = _finite(x)
    if len(xf) < 50:
        return float("nan")
    emb = _embed(xf, dim=dim)
    if emb is None:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]
    d = pdist(emb)
    d = d[d > 0.0]
    if len(d) < 10:
        return float("nan")
    rs = np.percentile(d, [10, 25, 50, 75])
    if np.any(rs <= 0.0) or len(np.unique(rs)) < 2:
        return float("nan")
    cs = [float(np.mean(d < r)) for r in rs]
    if any(c <= 0.0 for c in cs):
        return float("nan")
    return float(np.polyfit(np.log(rs), np.log(cs), 1)[0])


def est_levina_bickel(x: Any, k: int = 10) -> float:
    """Levina-Bickel MLE intrinsic dimension estimator."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=2)
    if emb is None or len(emb) <= k + 1:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]
    dist_mat = np.sort(cdist(emb, emb), axis=1)[:, 1 : k + 1]
    dist_mat = np.maximum(dist_mat, 1e-12)
    vals = np.mean(np.log(dist_mat[:, -1:] / dist_mat[:, :-1]), axis=1)
    vals = vals[vals > 0.0]
    if len(vals) == 0:
        return float("nan")
    return float(1.0 / np.mean(vals))


def est_pca_participation(x: Any, dim: int = 3) -> float:
    """Global PCA participation ratio."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=dim)
    if emb is None:
        return float("nan")
    w = np.linalg.eigvalsh(np.cov(emb.T))
    w = w[w > 0.0]
    if len(w) == 0:
        return float("nan")
    p = w / np.sum(w)
    return float(1.0 / np.sum(p ** 2))


def est_information_d1(x: Any, dim: int = 2, bins: int = 8) -> float:
    """Normalized 2D phase-space Shannon entropy proxy (D1-style)."""
    xf = _finite(x)
    if len(xf) < 50 or np.ptp(xf) == 0.0:
        return float("nan")
    emb = _embed(xf, dim=dim)
    if emb is None:
        return float("nan")
    hist, _ = np.histogramdd(emb, bins=bins)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist.ravel() / tot
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)) / math.log(bins))


def est_two_nn(x: Any) -> float:
    """Two-NN intrinsic dimension estimator."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=2)
    if emb is None:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]
    d = np.sort(cdist(emb, emb), axis=1)[:, 1:3]
    ratio = d[:, 1] / np.maximum(d[:, 0], 1e-12)
    ratio = ratio[np.isfinite(ratio) & (ratio > 1.0)]
    if len(ratio) < 10:
        return float("nan")
    return float(1.0 / np.mean(np.log(ratio)))


def est_lyapunov_rosenstein(x: Any, dim: int = 2, tau: int = 1, max_t: int = 10) -> float:
    """Rosenstein largest Lyapunov exponent estimator with Theiler window."""
    xf = _finite(x)
    if len(xf) < 60 or np.ptp(xf) == 0.0:
        return float("nan")
    emb = _embed(xf, dim=dim, tau=tau)
    if emb is None or len(emb) < max_t + 8:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]

    m = len(emb)
    dist_mat = cdist(emb, emb)
    theiler = max(2, min(10, m // 15))
    idx_grid = np.arange(m)
    mask_theiler = np.abs(idx_grid[:, None] - idx_grid[None, :]) <= theiler
    dist_mat[mask_theiler] = np.inf
    nn = np.argmin(dist_mat, axis=1)

    divs: List[float] = []
    for t in range(1, max_t + 1):
        valid = np.arange(m - t)
        keep = nn[valid] + t < m
        if not np.any(keep):
            continue
        i_ok = valid[keep]
        j_ok = nn[i_ok]
        diffs = emb[i_ok + t] - emb[j_ok + t]
        norms = np.linalg.norm(diffs, axis=1)
        divs.append(float(np.mean(np.log(np.maximum(norms, 1e-12)))))
    if len(divs) < 3:
        return float("nan")
    return float(np.polyfit(np.arange(1, len(divs) + 1, dtype=float), np.asarray(divs), 1)[0])


def est_grassberger_procaccia(x: Any, dims: Tuple[int, ...] = (2, 3, 4), tau: int = 1) -> float:
    """Grassberger-Procaccia multi-dimension correlation exponent."""
    xf = _finite(x)
    if len(xf) < 60:
        return float("nan")
    cs: List[float] = []
    for dim in dims:
        emb = _embed(xf, dim=dim, tau=tau)
        if emb is None or len(emb) < 30:
            continue
        if len(emb) > 250:
            emb = emb[np.linspace(0, len(emb) - 1, 250).astype(int)]
        d = pdist(emb)
        d = d[d > 0.0]
        if len(d) < 100:
            continue
        radii = np.quantile(d, [0.05, 0.08, 0.12, 0.18, 0.25])
        corr = np.array([np.mean(d < r) for r in radii])
        good = (corr > 0.0) & np.isfinite(corr) & (radii > 0.0)
        if int(np.sum(good)) >= 3 and len(np.unique(radii[good])) >= 2:
            slope = float(np.polyfit(np.log(radii[good]), np.log(corr[good]), 1)[0])
            cs.append(slope)
    return float(np.median(cs)) if cs else float("nan")


def _natural_visibility_adjacency(x: Any, max_n: int = 240) -> Optional[List[Set[int]]]:
    """Construct natural visibility graph adjacency list."""
    xf = _finite(x)
    if len(xf) < 8:
        return None
    if len(xf) > max_n:
        xf = xf[np.linspace(0, len(xf) - 1, max_n).astype(int)]
    n = len(xf)
    adj: List[Set[int]] = [set() for _ in range(n)]
    for i in range(n - 1):
        adj[i].add(i + 1)
        adj[i + 1].add(i)
    for i in range(n - 2):
        slope = -np.inf
        xi = xf[i]
        for j in range(i + 2, n):
            cur = (xf[j] - xi) / (j - i)
            if cur > slope:
                adj[i].add(j)
                adj[j].add(i)
                slope = cur
    return adj


def _visibility_tail_from_adj(adj: Optional[List[Set[int]]]) -> float:
    if adj is None:
        return float("nan")
    deg = np.asarray([len(a) for a in adj], dtype=float)
    deg = deg[deg > 0.0]
    if len(deg) < 8:
        return float("nan")
    vals = np.sort(deg)
    tail = vals[max(0, int(0.6 * len(vals))) :]
    if len(tail) < 4 or np.all(tail == tail[0]) or tail.min() <= 0.0:
        return float("nan")
    denom = float(np.sum(np.log(tail / tail.min())))
    if denom <= 0.0:
        return float("nan")
    return float(1.0 + len(tail) / denom)


def _graph_cluster_from_adj(adj: Optional[List[Set[int]]]) -> float:
    if adj is None:
        return float("nan")
    vals: List[float] = []
    for nei in adj:
        k = len(nei)
        if k < 2:
            continue
        links = sum(len(nei & adj[a]) for a in nei) // 2
        vals.append(2.0 * links / (k * (k - 1)))
    return float(np.mean(vals)) if vals else float("nan")


def est_visibility_graph(x: Any) -> float:
    """Degree-tail power-law exponent of the natural visibility graph."""
    return _visibility_tail_from_adj(_natural_visibility_adjacency(x))


def est_graph_cluster(x: Any) -> float:
    """Mean local clustering coefficient of the natural visibility graph."""
    return _graph_cluster_from_adj(_natural_visibility_adjacency(x))


def est_fisher_dimension(x: Any, bins: int = 16) -> float:
    """Effective informational perplexity exp(H) of the empirical distribution."""
    xf = _finite(x)
    if len(xf) < 20 or np.std(xf) == 0.0:
        return float("nan")
    hist, _ = np.histogram(xf, bins=bins, density=True)
    tot = float(np.sum(hist))
    if tot <= 0.0:
        return float("nan")
    p = hist / tot
    p = p[p > 0.0]
    return float(np.exp(-np.sum(p * np.log(p)))) if len(p) else float("nan")


def est_local_pca(x: Any, dim: int = 5, k: int = 20) -> float:
    """Local k-NN PCA participation ratio (batched NumPy eigvalsh)."""
    xf = _finite(x)
    emb = _embed(xf, dim=dim)
    if emb is None or len(emb) < k + 2:
        return float("nan")
    if len(emb) > 300:
        emb = emb[np.linspace(0, len(emb) - 1, 300).astype(int)]

    n_pts = len(emb)
    k_eff = min(k, n_pts - 1)
    dist_mat = cdist(emb, emb)
    np.fill_diagonal(dist_mat, np.inf)
    nn_idx = np.argpartition(dist_mat, k_eff, axis=1)[:, :k_eff]  # (n_pts, k_eff)
    neighbors = emb[nn_idx]  # (n_pts, k_eff, dim)
    centered = neighbors - np.mean(neighbors, axis=1, keepdims=True)
    covs = np.einsum("nki,nkj->nij", centered, centered) / max(k_eff - 1, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(covs), 0.0)
    sums = np.sum(eigvals, axis=1)
    valid = sums > 0.0
    if not np.any(valid):
        return float("nan")
    q = eigvals[valid] / sums[valid, None]
    pr = 1.0 / np.sum(q * q, axis=1)
    return float(np.median(pr))


def est_h0_union_find(x: Any) -> float:
    """Autonomous H0 persistent-homology scaling dimension via union-find (no external deps).

    Estimates scaling exponent d in N(eps) ~ eps^{-d} over 3D Takens embedding connected-component
    death scales (extracted from Voie 1 v6.5.0). Blind 26-series replication vs IAAFT: 0/13 FPR, 3/13 TPR.
    """
    xf = _finite(x)
    if len(xf) < 25 or float(np.std(xf)) <= 1e-12:
        return float("nan")
    z = (xf - float(np.mean(xf))) / float(np.std(xf))
    emb = _embed(z, dim=3, tau=1)
    if emb is None or len(emb) < 20:
        return float("nan")
    if len(emb) > 64:
        emb = emb[np.linspace(0, len(emb) - 1, 64).astype(int)]
    n = len(emb)
    diff = emb[:, None, :] - emb[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(n, k=1)
    dvec = dist[iu]
    finite = dvec[np.isfinite(dvec) & (dvec > 0.0)]
    if len(finite) < 20:
        return float("nan")
    np.fill_diagonal(dist, np.inf)
    nn = np.min(dist, axis=1)
    nn = nn[np.isfinite(nn) & (nn > 0.0)]
    if len(nn) < 8:
        return float("nan")
    r_min = float(np.quantile(nn, 0.25))
    r_max = float(np.quantile(finite, 0.12))
    if not math.isfinite(r_min) or r_min <= 0.0:
        return float("nan")
    if r_max <= r_min * 1.05:
        r_max = float(np.quantile(finite, 0.25))
    if r_max <= r_min:
        return float("nan")
    radii = np.unique(np.geomspace(r_min, r_max, 7))
    order = np.argsort(dvec)
    edges_i, edges_j, edges_d = iu[0][order], iu[1][order], dvec[order]

    parent = list(range(n))
    rank = [0] * n

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1
        return True

    comp = n
    ei = 0
    xs: List[float] = []
    ys: List[float] = []
    for r in radii:
        while ei < len(edges_d) and edges_d[ei] <= r:
            if union(int(edges_i[ei]), int(edges_j[ei])):
                comp -= 1
            ei += 1
        if r > 1e-12 and comp >= 2:
            xs.append(math.log(1.0 / float(r)))
            ys.append(math.log(float(comp)))
    if len(xs) < 3:
        return float("nan")
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    if float(np.std(xa)) <= 1e-12:
        return float("nan")
    slope, intercept = np.polyfit(xa, ya, 1)
    ss_res = float(np.sum((ya - (slope * xa + intercept)) ** 2))
    ss_tot = float(np.sum((ya - float(np.mean(ya))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    if not math.isfinite(slope) or r2 < 0.2:
        return float("nan")
    return float(np.clip(slope, 0.0, 12.0))


def est_persistent_homology(x: Any) -> float:
    """Persistent homology summary: Ripser 0D/1D persistent entropy if installed, else autonomous H0_UnionFind."""
    xf = _finite(x)
    if len(xf) < 20:
        return float("nan")
    try:
        from ripser import ripser  # type: ignore
    except ImportError:
        return est_h0_union_find(xf)

    emb = _embed(xf, dim=2)
    if emb is None:
        return float("nan")
    if len(emb) > 250:
        emb = emb[np.linspace(0, len(emb) - 1, 250).astype(int)]
    dgms = ripser(emb, maxdim=1)["dgms"]
    lifetimes: List[float] = []
    for dgm in dgms:
        if len(dgm):
            life = dgm[:, 1] - dgm[:, 0]
            life = life[np.isfinite(life) & (life > 0.0)]
            lifetimes.extend(life.tolist())
    if len(lifetimes) < 2:
        return float("nan")
    q = np.asarray(lifetimes, dtype=float)
    q = q / np.sum(q)
    return float(-np.sum(q * np.log(q)))


def _mfdfa_q_spectrum(x: Any, q_values: Sequence[float]) -> Optional[np.ndarray]:
    """Vectorized multifractal DFA generalized Hurst spectrum h(q)."""
    xf = _finite(x)
    n = len(xf)
    if n < 80 or np.std(xf) == 0.0:
        return None
    y = np.cumsum(xf - np.mean(xf))
    scales = sorted(
        {
            max(8, n // 32),
            max(10, n // 16),
            max(12, n // 8),
            max(16, n // 4),
        }
    )
    scales = [v for v in scales if v < n // 2]
    if len(scales) < 3:
        return None

    # Compute local segment variances ONCE per scale, then evaluate all q values
    vars_by_scale: List[Tuple[int, np.ndarray]] = []
    for scale in scales:
        m = n // scale
        if m < 2:
            continue
        t = np.arange(scale, dtype=float)
        tc = t - np.mean(t)
        denom = float(np.sum(tc * tc))
        segs_f = y[: m * scale].reshape(m, scale)
        segs_b = y[n - m * scale :].reshape(m, scale)
        segs = np.vstack([segs_f, segs_b])
        ym = np.mean(segs, axis=1, keepdims=True)
        b = np.sum((segs - ym) * tc[None, :], axis=1, keepdims=True) / denom
        a = ym - b * np.mean(t)
        resid = segs - (a + b * t[None, :])
        local_var = np.mean(resid * resid, axis=1)
        local_var = local_var[local_var > 0.0]
        if len(local_var) >= 4:
            vars_by_scale.append((scale, local_var))

    if len(vars_by_scale) < 3:
        return None

    hq: List[float] = []
    for q in q_values:
        fs: List[float] = []
        ss: List[int] = []
        for scale, a_var in vars_by_scale:
            if q != 0:
                f_val = float((np.mean(a_var ** (q / 2.0))) ** (1.0 / q))
            else:
                f_val = float(np.exp(0.5 * np.mean(np.log(a_var))))
            if f_val > 0.0 and math.isfinite(f_val):
                fs.append(f_val)
                ss.append(scale)
        if len(fs) >= 3:
            hq.append(float(np.polyfit(np.log(np.asarray(ss, dtype=float)), np.log(np.asarray(fs)), 1)[0]))
        else:
            hq.append(float("nan"))
    return np.asarray(hq, dtype=float)


def est_mfa(x: Any) -> float:
    """Multifractal Hurst-exponent width h(q_max) - h(q_min)."""
    h = _mfdfa_q_spectrum(x, [-4.0, -2.0, 0.0, 2.0, 4.0])
    if h is None or int(np.sum(np.isfinite(h))) < 3:
        return float("nan")
    return float(np.nanmax(h) - np.nanmin(h))


def est_mfdfa_spectrum(x: Any) -> float:
    """Width of multifractal scaling exponent tau(q) = q*h(q) - 1."""
    q = np.asarray([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0], dtype=float)
    h = _mfdfa_q_spectrum(x, q)
    if h is None or int(np.sum(np.isfinite(h))) < 4:
        return float("nan")
    tau = q * h - 1.0
    good = np.isfinite(tau)
    return float(np.nanmax(tau[good]) - np.nanmin(tau[good]))


def est_danco(x: Any, k: int = 6) -> float:
    """Angular-corrected MLE intrinsic dimension (DANCo-style, embedded dim=5)."""
    xf = _finite(x)
    if len(xf) < 30:
        return float("nan")
    emb = _embed(xf, dim=5)
    if emb is None or len(emb) < k + 8:
        return float("nan")
    if len(emb) > 160:
        emb = emb[np.linspace(0, len(emb) - 1, 160).astype(int)]
    n_p = len(emb)
    kk = min(k, n_p - 1)
    dmat = cdist(emb, emb)
    np.fill_diagonal(dmat, np.inf)
    nn_idx = np.argpartition(dmat, kth=kk - 1, axis=1)[:, :kk]
    nd = np.take_along_axis(dmat, nn_idx, axis=1)
    order = np.argsort(nd, axis=1)
    nn_idx = np.take_along_axis(nn_idx, order, axis=1)
    nd = np.take_along_axis(nd, order, axis=1)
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


ESTIMATORS: List[Tuple[str, Callable[[Any], float], bool]] = [
    ("Higuchi", est_higuchi, True),
    ("DFA", est_dfa, True),
    ("Katz", est_katz, True),
    ("Hurst", est_hurst_rs, False),
    ("SampleEn", est_sample_entropy, False),
    ("Petrosian", est_petrosian, True),
    ("Sevcik", est_sevcik, True),
    ("BoxCounting", est_boxcount, True),
    ("PermutationEntropy", est_perm_entropy, False),
    ("CorrelationD2", est_corr_dim_d2, True),
    ("GrassbergerProcaccia", est_grassberger_procaccia, True),
    ("InformationD1", est_information_d1, True),
    ("LevinaBickel", est_levina_bickel, True),
    ("TwoNN", est_two_nn, True),
    ("PCA_Participation", est_pca_participation, True),
    ("LyapunovRosenstein", est_lyapunov_rosenstein, False),
    ("SpectralBeta", est_spectral_beta, False),
    ("KolmogorovLZ", est_lz_complexity, False),
    ("VisibilityGraph", est_visibility_graph, False),
    ("Danco", est_danco, True),
    ("FisherDimension", est_fisher_dimension, False),
    ("LocalPCA", est_local_pca, True),
    ("GraphCluster", est_graph_cluster, False),
    ("PersistentHomology", est_persistent_homology, False),
    ("MFA", est_mfa, False),
    ("MFDFASpectrum", est_mfdfa_spectrum, False),
    ("Autocorr1", est_autocorr1, False),
    ("Skewness", est_skew, False),
    ("Kurtosis", est_kurtosis, False),
]
assert len(ESTIMATORS) == 29

DIMENSION_NAMES: Set[str] = {n for n, _, d in ESTIMATORS if d}


def _unique_estimators() -> List[Tuple[str, Callable[[Any], float], bool]]:
    """Return deduplicated estimators by underlying callable name."""
    seen: Set[str] = set()
    out: List[Tuple[str, Callable[[Any], float], bool]] = []
    for name, fn, is_dim in ESTIMATORS:
        key = getattr(fn, "__name__", str(fn))
        if key in seen:
            continue
        seen.add(key)
        out.append((name, fn, is_dim))
    return out


UNIQUE_ESTIMATORS = _unique_estimators()
UNIQUE_DIMENSION_NAMES: Set[str] = {n for n, _, d in UNIQUE_ESTIMATORS if d}


_SHARED_AGENT_ORCH: Optional["MultiAgentOrchestrator"] = None


def apply_estimators(series: Any) -> Dict[str, float]:
    """Evaluate all 29 estimators via SharedSignalContext + EstimatorAgents (zero duplicate O(N^2) work)."""
    global _SHARED_AGENT_ORCH
    if _SHARED_AGENT_ORCH is None:
        _SHARED_AGENT_ORCH = MultiAgentOrchestrator(max_workers=2)
    ctx = SharedSignalContext(series)
    out: Dict[str, float] = {}
    for name, agent in _SHARED_AGENT_ORCH.agents.items():
        res = agent.run(ctx)
        # Preserve raw alpha convention for DFA in L5 if needed, while Voie 2 uses 2-alpha
        if name == "DFA" and res.status in ("ok", "out_of_expected_range"):
            out[name] = _safe_float(2.0 - res.value)
        else:
            out[name] = _safe_float(res.value)
    return out


def apply_dimension_estimators(series: Any) -> Dict[str, float]:
    """Evaluate unique dimension estimators via the unified SharedSignalContext + Agent engine."""
    all_est = apply_estimators(series)
    return {name: all_est.get(name, float("nan")) for name in UNIQUE_DIMENSION_NAMES}


def compute_tlog(
    est: Dict[str, float],
    n: int,
    series: Any = None,
    n_perm: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute T_log complexity diagnostic calibrated against its permutation null (P8).

    When ``series`` is provided, ``d_median`` is calibrated against ``n_perm`` temporal
    permutations of ``series`` (preserving marginal distribution while breaking order):
        t_log = (d_median - d_null_median) * log(n)
        z_score = (d_median - d_null_median) / max(d_null_std, 1e-6)
    If ``series`` is omitted, falls back to uncalibrated ``d_median`` summary with
    ``t_log = NaN`` (no magic domain reference constant).
    """
    seen_fn: Set[str] = set()
    dims: List[float] = []
    for name, fn, is_dim in ESTIMATORS:
        if not is_dim:
            continue
        key = getattr(fn, "__name__", str(fn))
        if key in seen_fn:
            continue
        seen_fn.add(key)
        v = est.get(name, float("nan"))
        if math.isfinite(v):
            dims.append(float(v))

    if not dims or n <= 1:
        return {
            "t_log": float("nan"),
            "d_median": float("nan"),
            "d_null_median": float("nan"),
            "d_null_std": float("nan"),
            "z_score": float("nan"),
            "p_permutation": float("nan"),
            "n_dimension_estimators": 0,
            "calibrated": False,
            "note": "not computable — diagnostic only",
        }

    d_med = float(np.median(dims))
    if series is None or n_perm < 1:
        return {
            "t_log": float("nan"),
            "d_median": d_med,
            "d_null_median": float("nan"),
            "d_null_std": float("nan"),
            "z_score": float("nan"),
            "p_permutation": float("nan"),
            "n_dimension_estimators": len(dims),
            "calibrated": False,
            "note": "uncalibrated (pass series for permutation-null calibration) — diagnostic only",
        }

    xf = _finite(series)
    rng = np.random.default_rng(seed)
    null_medians: List[float] = []
    for _ in range(int(n_perm)):
        perm = rng.permutation(xf)
        perm_dims = [v for v in apply_dimension_estimators(perm).values() if math.isfinite(v)]
        if perm_dims:
            null_medians.append(float(np.median(perm_dims)))

    if len(null_medians) < 3:
        return {
            "t_log": float("nan"),
            "d_median": d_med,
            "d_null_median": float("nan"),
            "d_null_std": float("nan"),
            "z_score": float("nan"),
            "p_permutation": float("nan"),
            "n_dimension_estimators": len(dims),
            "calibrated": False,
            "note": "permutation null insufficient — diagnostic only",
        }

    null_arr = np.asarray(null_medians, dtype=float)
    d_null_med = float(np.median(null_arr))
    d_null_std = float(np.std(null_arr, ddof=1))
    delta = d_med - d_null_med
    t_log_cal = float(delta * math.log(n))
    z_score = float(delta / max(d_null_std, 1e-6))
    p_perm = float((1 + np.sum(np.abs(null_arr - d_null_med) >= abs(delta))) / (len(null_arr) + 1))

    return {
        "t_log": t_log_cal,
        "d_median": d_med,
        "d_null_median": d_null_med,
        "d_null_std": d_null_std,
        "z_score": z_score,
        "p_permutation": p_perm,
        "n_dimension_estimators": len(dims),
        "calibrated": True,
        "note": "permutation-calibrated diagnostic only, never proof",
    }

