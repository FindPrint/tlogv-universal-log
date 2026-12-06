"""Threshold scanning, multi-channel structural break detection, and F1/F2 cascade."""

from __future__ import annotations

# --- internal package imports ---
from .stats import bootstrap_ci_cohen_d, cohen_d, permutation_p_value, stability_weight
from .agents import SharedSignalContext, _fn_higuchi, _fn_levina_bickel, _fn_pca_participation, _fn_petrosian, _fn_sevcik, generate_surrogate
# --- end internal package imports ---

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np



def _gaussian_smooth_finite(y: Any, sigma: float = 2.0, truncate: float = 4.0) -> np.ndarray:
    """Apply 1D Gaussian smoothing independently across contiguous finite blocks."""
    a = np.asarray(y, dtype=float)
    out = np.full(a.shape, np.nan, dtype=float)
    good = np.isfinite(a)
    if int(np.sum(good)) == 0:
        return out

    ids = np.flatnonzero(good)
    cuts = np.where(np.diff(ids) > 1)[0] + 1
    for block in np.split(ids, cuts):
        vals = a[block]
        if len(vals) == 1:
            out[block] = vals
            continue
        radius = max(1, int(truncate * float(sigma)))
        grid = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-0.5 * (grid / float(sigma)) ** 2)
        kernel /= np.sum(kernel)
        pad = np.pad(vals, (radius, radius), mode="reflect")
        out[block] = np.convolve(pad, kernel, mode="valid")
    return out


def _f1_f2(y: Any, p_coord: Any = None, gaussian_sigma: float = 2.0) -> Dict[str, Any]:
    """Compute first and second derivatives (F1, F2) of smoothed target wrt control."""
    a = np.asarray(y, dtype=float)
    x = np.arange(len(a), dtype=float) if p_coord is None else np.asarray(p_coord, dtype=float)
    if len(x) != len(a):
        raise ValueError("p_coord and y must have the same length.")

    smooth = _gaussian_smooth_finite(a, sigma=gaussian_sigma)
    f1 = np.full(a.shape, np.nan, dtype=float)
    f2 = np.full(a.shape, np.nan, dtype=float)
    good = np.isfinite(smooth) & np.isfinite(x)
    ids = np.flatnonzero(good)
    cuts = np.where(np.diff(ids) > 1)[0] + 1 if len(ids) else []
    blocks = np.split(ids, cuts) if len(ids) else []

    for block in blocks:
        if len(block) < 2:
            continue
        xb = x[block]
        if np.any(np.diff(xb) <= 0.0):
            continue
        f1b = np.gradient(smooth[block], xb, edge_order=1)
        f1[block] = f1b
        if len(block) >= 3:
            f2[block] = np.gradient(f1b, xb, edge_order=1)

    fin1 = f1[np.isfinite(f1)]
    fin2 = f2[np.isfinite(f2)]
    return {
        "status": "ok" if len(fin1) >= 2 else "insufficient_data",
        "gaussian_sigma": float(gaussian_sigma),
        "smoothing": "Gaussian, finite contiguous blocks only",
        "f1_definition": "gradient(y_smooth, p_coord)",
        "f2_definition": "gradient(F1, p_coord)",
        "f1": f1.tolist(),
        "f2": f2.tolist(),
        "f1_mean": float(np.mean(fin1)) if len(fin1) else float("nan"),
        "f1_std": float(np.std(fin1)) if len(fin1) else float("nan"),
        "f2_mean": float(np.mean(fin2)) if len(fin2) else float("nan"),
        "f2_std": float(np.std(fin2)) if len(fin2) else float("nan"),
        "n_finite_f1": int(len(fin1)),
        "n_finite_f2": int(len(fin2)),
    }


def _sliding_cohen_d_vec(
    target: np.ndarray,
    w: int,
    variance_floor_ratio: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """O(n) prefix-sum vectorized sliding-window Cohen's d for centered finite array.

    When ``variance_floor_ratio > 0`` (empirical-Bayes / SAM regularization),
    the pooled local standard deviation is stabilized as
    ``sqrt(0.5 * (v_pre + v_post) + (variance_floor_ratio * sigma_global)^2)``
    to prevent flat plateau variance collapse from inflating tiny drifts.
    """
    n = len(target)
    if n < 2 * w + 1 or w < 2:
        return np.array([], dtype=int), np.array([], dtype=float)

    xc = target - float(np.mean(target))
    sigma_global = float(np.std(xc))
    floor_sq = (float(variance_floor_ratio) * sigma_global) ** 2 if variance_floor_ratio > 0.0 else 0.0
    cs1 = np.concatenate(([0.0], np.cumsum(xc, dtype=float)))
    cs2 = np.concatenate(([0.0], np.cumsum(xc * xc, dtype=float)))

    idx = np.arange(w, n - w, dtype=int)
    s_pre = cs1[idx] - cs1[idx - w]
    s_post = cs1[idx + w] - cs1[idx]
    s2_pre = cs2[idx] - cs2[idx - w]
    s2_post = cs2[idx + w] - cs2[idx]

    m_pre = s_pre / w
    m_post = s_post / w
    v_pre = np.maximum(0.0, (s2_pre - s_pre * m_pre) / (w - 1))
    v_post = np.maximum(0.0, (s2_post - s_post * m_post) / (w - 1))
    pooled = np.sqrt(0.5 * (v_pre + v_post) + floor_sq)

    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(
            (pooled > 0.0) & np.isfinite(pooled),
            (m_post - m_pre) / pooled,
            np.where(m_pre == m_post, 0.0, np.nan),
        )
    return idx, d


def _sliding_cohen_d_batch(Y: np.ndarray, w: int) -> np.ndarray:
    """O(B*n) prefix-sum batched max |Cohen's d| across B finite rows of length n."""
    arr = np.asarray(Y, dtype=float)
    b_cnt, n = arr.shape
    if n < 2 * w + 1 or w < 2 or b_cnt == 0:
        return np.full(b_cnt, np.nan, dtype=float)

    xc = arr - np.mean(arr, axis=1, keepdims=True)
    cs1 = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(xc, axis=1, out=cs1[:, 1:])
    cs2 = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(xc * xc, axis=1, out=cs2[:, 1:])

    idx = np.arange(w, n - w, dtype=int)
    s_pre = cs1[:, idx] - cs1[:, idx - w]
    s_post = cs1[:, idx + w] - cs1[:, idx]
    s2_pre = cs2[:, idx] - cs2[:, idx - w]
    s2_post = cs2[:, idx + w] - cs2[:, idx]

    m_pre = s_pre / w
    m_post = s_post / w
    v_pre = np.maximum(0.0, (s2_pre - s_pre * m_pre) / (w - 1))
    v_post = np.maximum(0.0, (s2_post - s_post * m_post) / (w - 1))
    pooled = np.sqrt(0.5 * (v_pre + v_post))

    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(
            (pooled > 0.0) & np.isfinite(pooled),
            (m_post - m_pre) / pooled,
            np.where(m_pre == m_post, 0.0, np.nan),
        )
        abs_d = np.abs(d)
        all_nan = np.all(~np.isfinite(abs_d), axis=1)
        safe = np.where(np.isfinite(abs_d), abs_d, -1.0)
        out = np.max(safe, axis=1)
        out = np.where(all_nan, np.nan, out)
    return out


def _normalized_control_axis(n: int, control: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Return affine-standardized physical control coordinates u = (x - mean) / scale and scale."""
    if control is None:
        x = np.arange(n, dtype=float)
    else:
        x = np.asarray(control, dtype=float)
        if len(x) != n or not np.all(np.isfinite(x)) or float(np.ptp(x)) <= 0.0:
            x = np.arange(n, dtype=float)
    xm = float(np.mean(x))
    scale = float(np.std(x))
    if not math.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return (x - xm) / scale, scale


def _local_linear_stats_vec(
    target: np.ndarray,
    w: int,
    control: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(n) prefix-sum sliding local-linear discontinuity (d_jump) and slope change (t_slope) on physical x."""
    n = len(target)
    if n < 2 * w + 1 or w < 4:
        empty_i = np.array([], dtype=int)
        empty_f = np.array([], dtype=float)
        return empty_i, empty_f, empty_f

    u, _ = _normalized_control_axis(n, control)
    yc = np.asarray(target, dtype=float)
    yc = yc - float(np.mean(yc))

    cs_u = np.concatenate(([0.0], np.cumsum(u, dtype=float)))
    cs_u2 = np.concatenate(([0.0], np.cumsum(u * u, dtype=float)))
    cs_y = np.concatenate(([0.0], np.cumsum(yc, dtype=float)))
    cs_y2 = np.concatenate(([0.0], np.cumsum(yc * yc, dtype=float)))
    cs_uy = np.concatenate(([0.0], np.cumsum(u * yc, dtype=float)))

    k = np.arange(0, n - w + 1, dtype=int)
    su = cs_u[k + w] - cs_u[k]
    su2 = cs_u2[k + w] - cs_u2[k]
    sy = cs_y[k + w] - cs_y[k]
    sy2 = cs_y2[k + w] - cs_y2[k]
    suy_raw = cs_uy[k + w] - cs_uy[k]

    um = su / w
    ym = sy / w
    s_uu = np.maximum(0.0, su2 - su * um)
    s_yy = np.maximum(0.0, sy2 - sy * ym)
    s_uy = suy_raw - su * ym

    valid_u = s_uu > 1e-18
    safe_suu = np.where(valid_u, s_uu, 1.0)
    b = np.where(valid_u, s_uy / safe_suu, 0.0)
    a = ym - b * um
    sse = np.maximum(0.0, s_yy - b * s_uy)

    idx = np.arange(w, n - w, dtype=int)
    il = idx - w
    ir = idx
    s2_pool = (sse[il] + sse[ir]) / max(2 * w - 4, 1)
    sd = np.sqrt(np.maximum(s2_pool, 1e-18))

    # Extrapolated discontinuity evaluated at physical boundary coordinate u[idx]
    u_cut = u[idx]
    jump = (a[ir] + b[ir] * u_cut) - (a[il] + b[il] * u_cut)
    d_jump = jump / sd

    both_valid = valid_u[il] & valid_u[ir]
    inv_sum = np.where(both_valid, (1.0 / safe_suu[il]) + (1.0 / safe_suu[ir]), np.inf)
    se_slope = sd * np.sqrt(np.maximum(inv_sum, 1e-18))
    t_slope = np.where(both_valid, (b[ir] - b[il]) / np.maximum(se_slope, 1e-18), 0.0)
    return idx, d_jump, t_slope


def _local_linear_stats_batch(
    Y: np.ndarray,
    w: int,
    stat: str = "jump",
    control: Optional[np.ndarray] = None,
) -> np.ndarray:
    """O(B*n) prefix-sum batched max |d_jump| or max |t_slope| across B finite rows on physical x."""
    arr = np.asarray(Y, dtype=float)
    b_cnt, n = arr.shape
    if n < 2 * w + 1 or w < 4 or b_cnt == 0:
        return np.full(b_cnt, np.nan, dtype=float)

    u, _ = _normalized_control_axis(n, control)
    yc = arr - np.mean(arr, axis=1, keepdims=True)

    cs_u = np.concatenate(([0.0], np.cumsum(u, dtype=float)))
    cs_u2 = np.concatenate(([0.0], np.cumsum(u * u, dtype=float)))
    k = np.arange(0, n - w + 1, dtype=int)
    su = cs_u[k + w] - cs_u[k]
    su2 = cs_u2[k + w] - cs_u2[k]
    um = su / w
    s_uu = np.maximum(0.0, su2 - su * um)
    valid_u = s_uu > 1e-18
    safe_suu = np.where(valid_u, s_uu, 1.0)

    cs_y = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(yc, axis=1, out=cs_y[:, 1:])
    cs_y2 = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(yc * yc, axis=1, out=cs_y2[:, 1:])
    cs_uy = np.zeros((b_cnt, n + 1), dtype=float)
    np.cumsum(yc * u[None, :], axis=1, out=cs_uy[:, 1:])

    sy = cs_y[:, k + w] - cs_y[:, k]
    sy2 = cs_y2[:, k + w] - cs_y2[:, k]
    suy_raw = cs_uy[:, k + w] - cs_uy[:, k]

    ym = sy / w
    s_yy = np.maximum(0.0, sy2 - sy * ym)
    s_uy = suy_raw - su[None, :] * ym
    b_coef = np.where(valid_u[None, :], s_uy / safe_suu[None, :], 0.0)
    a_coef = ym - b_coef * um[None, :]
    sse = np.maximum(0.0, s_yy - b_coef * s_uy)

    idx = np.arange(w, n - w, dtype=int)
    il = idx - w
    ir = idx
    s2_pool = (sse[:, il] + sse[:, ir]) / max(2 * w - 4, 1)
    sd = np.sqrt(np.maximum(s2_pool, 1e-18))

    if stat == "slope":
        both_valid = valid_u[il] & valid_u[ir]
        inv_sum = np.where(both_valid, (1.0 / safe_suu[il]) + (1.0 / safe_suu[ir]), np.inf)
        se_slope = sd * np.sqrt(np.maximum(inv_sum[None, :], 1e-18))
        vals = np.where(both_valid[None, :], np.abs((b_coef[:, ir] - b_coef[:, il]) / np.maximum(se_slope, 1e-18)), 0.0)
    else:
        u_cut = u[idx][None, :]
        jump = (a_coef[:, ir] + b_coef[:, ir] * u_cut) - (a_coef[:, il] + b_coef[:, il] * u_cut)
        vals = np.abs(jump / sd)
    return np.max(vals, axis=1)


def _scan_max_d(
    control: Any,
    target: Any,
    window: int = 80,
    min_group: int = 4,
) -> Tuple[float, Optional[int]]:
    """Fast scan returning signed Cohen's d of maximum |d| and its index."""
    y = np.asarray(target, dtype=float)
    n = len(y)
    if n < 2 * min_group + 4:
        return float("nan"), None

    w = int(max(min_group, min(window, max(min_group, n // 3))))
    if np.all(np.isfinite(y)):
        idx, d_arr = _sliding_cohen_d_vec(y, w)
        finite_mask = np.isfinite(d_arr)
        if not np.any(finite_mask):
            return float("nan"), None
        valid_idx = idx[finite_mask]
        valid_d = d_arr[finite_mask]
        pos = int(np.argmax(np.abs(valid_d)))
        return float(valid_d[pos]), int(valid_idx[pos])

    # Fallback when NaNs remain in target
    cands = list(range(w, n - w))
    if len(cands) > 400:
        cands = sorted(
            {
                int(x)
                for x in np.linspace(w, n - w - 1, 400).astype(int)
                if w <= int(x) < n - w
            }
        )
    best_d, best_idx = float("nan"), None
    for i in cands:
        pre, post = y[max(0, i - w) : i], y[i : i + w]
        d = cohen_d(pre, post)
        if math.isfinite(d) and (best_idx is None or abs(d) > abs(best_d)):
            best_d, best_idx = float(d), int(i)
    return best_d, best_idx


def _block_permute(
    arr: np.ndarray,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Contiguous block permutation preserving local autocorrelation up to block_len."""
    n = len(arr)
    b = max(1, int(block_len))
    if b <= 1 or b >= n:
        return rng.permutation(arr)
    blocks = [arr[i : i + b] for i in range(0, n, b)]
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])[:n]


def _block_permute_batch(
    arr: np.ndarray,
    block_len: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``count`` contiguous block permutations of ``arr`` as a ``(count, n)`` array."""
    a = np.asarray(arr, dtype=float)
    n = len(a)
    m = int(count)
    b = max(1, int(block_len))
    if m <= 0:
        return np.empty((0, n), dtype=float)
    if b <= 1 or b >= n:
        return rng.permuted(np.broadcast_to(a, (m, n)), axis=1)
    if n % b == 0:
        n_blk = n // b
        blocks = a.reshape(n_blk, b)
        orders = np.argsort(rng.random((m, n_blk)), axis=1)
        return blocks[orders].reshape(m, n)
    blocks_list = [a[i : i + b] for i in range(0, n, b)]
    n_blk = len(blocks_list)
    out = np.empty((m, n), dtype=float)
    for r in range(m):
        order = rng.permutation(n_blk)
        pos = 0
        for bi in order:
            blk = blocks_list[int(bi)]
            blen = len(blk)
            out[r, pos : pos + blen] = blk
            pos += blen
    return out


def _refine_scan_p(
    screen_fn: Callable[[int, np.random.Generator], float],
    n_screen: int,
    n_refined: int,
    seed: int,
    channel_salt: int,
) -> Tuple[float, Optional[float], float, int]:
    """Screen with n_screen permutations; if p_screen <= 0.10, run an independent n_refined test."""
    rng1 = np.random.default_rng(np.random.SeedSequence([int(seed), int(channel_salt), 1]))
    p_screen = float(screen_fn(int(n_screen), rng1))
    if math.isfinite(p_screen) and p_screen <= 0.10 and int(n_refined) > int(n_screen):
        rng2 = np.random.default_rng(np.random.SeedSequence([int(seed), int(channel_salt), 2000]))
        p_refined = float(screen_fn(int(n_refined), rng2))
        return p_screen, p_refined, p_refined, int(n_refined)
    return p_screen, None, p_screen, int(n_screen)


def scan_corrected_p(
    control: Any,
    target: Any,
    window: int = 80,
    min_group: int = 4,
    n_perm: int = 200,
    seed: int = 42,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Full-scan permutation-corrected p-value eliminating search-max selection bias."""
    y = np.asarray(target, dtype=float)
    d_obs, _ = _scan_max_d(control, y, window=window, min_group=min_group)
    if not math.isfinite(d_obs):
        return float("nan"), float("nan"), float("nan")

    r_gen = rng if rng is not None else np.random.default_rng(seed)
    n = len(y)
    w = int(max(min_group, min(window, max(min_group, n // 3))))
    total = int(n_perm)

    if np.all(np.isfinite(y)) and n >= 2 * w + 1 and w >= 2:
        chunks: List[np.ndarray] = []
        done = 0
        chunk_size = 256
        while done < total:
            cur = min(chunk_size, total - done)
            perms = r_gen.permuted(np.broadcast_to(y, (cur, n)), axis=1)
            vals = _sliding_cohen_d_batch(perms, w)
            chunks.append(vals[np.isfinite(vals)])
            done += cur
        null_arr = np.concatenate(chunks) if chunks else np.array([], dtype=float)
    else:
        null_max: List[float] = []
        for _ in range(total):
            perm = r_gen.permutation(y)
            d_perm, _ = _scan_max_d(control, perm, window=window, min_group=min_group)
            if math.isfinite(d_perm):
                null_max.append(abs(d_perm))
        null_arr = np.asarray(null_max, dtype=float)

    if len(null_arr) == 0:
        return float("nan"), float("nan"), float("nan")

    p_corr = (float(np.sum(null_arr >= abs(d_obs))) + 1.0) / (len(null_arr) + 1.0)
    return float(p_corr), float(np.median(null_arr)), float(np.percentile(null_arr, 95))


def scan_threshold(
    control: Any,
    target: Any,
    window: int = 80,
    min_group: int = 4,
    seed: int = 42,
    n_boot: int = 100,
    n_perm: int = 200,
    n_scan_perm: int = 200,
    compute_scan_p: bool = True,
    n_refined_perm: int = 2000,
) -> Dict[str, Any]:
    """Scan every valid interior split using a symmetric local window [idx-w, idx) vs [idx, idx+w)."""
    y = np.asarray(target, dtype=float)
    x = np.asarray(control, dtype=float)
    n = len(y)
    if n < 2 * min_group + 4:
        return {"status": "insufficient_data", "reason": f"n={n} is too small"}

    w = int(max(min_group, min(window, max(min_group, n // 3))))
    d_best, best_idx = _scan_max_d(x, y, window=w, min_group=min_group)
    if best_idx is None or not math.isfinite(d_best):
        return {"status": "no_finite_threshold"}

    pre_win = y[max(0, best_idx - w) : best_idx]
    post_win = y[best_idx : best_idx + w]
    d, lo, hi = bootstrap_ci_cohen_d(pre_win, post_win, n_boot=n_boot, seed=seed)
    p_local = permutation_p_value(pre_win, post_win, n_perm=n_perm, seed=seed)
    d_global = cohen_d(y[:best_idx], y[best_idx:])
    p_global = permutation_p_value(y[:best_idx], y[best_idx:], n_perm=n_perm, seed=seed + 7)

    p_screen: Optional[float] = None
    p_refined: Optional[float] = None
    n_perm_used = 0
    if compute_scan_p:
        stage_stats: Dict[int, Tuple[float, float]] = {}

        def _lvl_scan(m_perm: int, r_gen: np.random.Generator) -> float:
            pc, med, p95 = scan_corrected_p(
                x, y, window=w, min_group=min_group, n_perm=m_perm, seed=seed + 11, rng=r_gen
            )
            stage_stats[m_perm] = (med, p95)
            return pc

        p_screen, p_refined, p_scan_corr, n_perm_used = _refine_scan_p(
            _lvl_scan, int(n_scan_perm), int(n_refined_perm), seed, channel_salt=11
        )
        p_scan_null_med, p_scan_null_p95 = stage_stats.get(n_perm_used, (float("nan"), float("nan")))
    else:
        p_scan_corr, p_scan_null_med, p_scan_null_p95 = float("nan"), float("nan"), float("nan")

    p_decide = (
        p_scan_corr
        if math.isfinite(p_scan_corr)
        else (max(p_local, p_global) if math.isfinite(p_global) else p_local)
    )

    return {
        "status": "ok",
        "detector": "level_shift",
        "idx": int(best_idx),
        "control_value": float(x[best_idx]),
        "cohen_d": float(d),
        "n_pre": int(len(pre_win)),
        "n_post": int(len(post_win)),
        "mean_pre": float(np.mean(pre_win)),
        "mean_post": float(np.mean(post_win)),
        "window_used": int(w),
        "window": int(window),
        "cohen_d_ci_low": float(lo),
        "cohen_d_ci_high": float(hi),
        "p_permutation": float(p_decide),
        "p_permutation_local": float(p_local),
        "p_permutation_global": float(p_global),
        "p_permutation_scan_corrected": float(p_scan_corr),
        "p_screen": p_screen,
        "p_refined": p_refined,
        "n_scan_perm_used": int(n_perm_used),
        "p_scan_null": float(p_decide),
        "p_channel_raw": float(p_decide),
        "null_model": "target_permutation_scan",
        "p_scan_null_median_abs_d": float(p_scan_null_med),
        "p_scan_null_p95_abs_d": float(p_scan_null_p95),
        "cohen_d_global": float(d_global),
    }


def _ar1_lag1(
    seg: np.ndarray,
    detrend: bool = True,
    x_seg: Optional[np.ndarray] = None,
    ref_scale: float = 0.0,
) -> float:
    """Estimate lag-1 autocorrelation inside a segment (optionally linearly detrended on physical x).

    Centers the segment prior to linear detrending and treats residuals whose standard deviation
    is indistinguishable from IEEE-754 floating-point roundoff (``<= 1000 * eps * scale``) as
    exact zero-noise segments (returning ``0.0`` without inflating autocorrelation on roundoff).
    """
    if x_seg is not None and len(x_seg) == len(seg):
        mask = np.isfinite(seg) & np.isfinite(x_seg)
        fin = np.asarray(seg[mask], dtype=float)
        xf: Optional[np.ndarray] = np.asarray(x_seg[mask], dtype=float)
    else:
        fin = seg[np.isfinite(seg)]
        xf = None
    if len(fin) < 12:
        return 0.0
    fin_c = fin - float(np.mean(fin))
    fin_std = float(np.std(fin_c))
    eps = float(np.finfo(float).eps)
    scale = max(float(ref_scale), fin_std, float(np.max(np.abs(fin))))
    r_tol = max(1e3 * eps * scale, float(np.finfo(float).tiny))
    if fin_std <= r_tol:
        return 0.0
    if detrend:
        if xf is not None and float(np.std(xf)) > 1e-18:
            t = (xf - float(np.mean(xf))) / float(np.std(xf))
        else:
            t = np.arange(len(fin), dtype=float) - 0.5 * (len(fin) - 1)
        denom_t = float(np.dot(t, t))
        if denom_t > 0.0:
            slope = float(np.dot(t, fin_c) / denom_t)
            r = fin_c - slope * t
        else:
            r = fin_c
    else:
        r = fin_c
    if (
        float(np.std(r)) <= r_tol
        or float(np.std(r[:-1])) <= r_tol
        or float(np.std(r[1:])) <= r_tol
    ):
        return 0.0
    val = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    return val if math.isfinite(val) else 0.0


def within_regime_ar1(
    y: np.ndarray,
    idx: int,
    control: Optional[np.ndarray] = None,
    residual_model: str = "two_lines_x",
) -> float:
    """Maximum-clamped median lag-1 residual autocorrelation inside pre and post regimes.

    Since v7.9.2, when physical ``control`` coordinates are supplied, ``residual_model="two_lines_x"``
    (default) detrends each side separately against physical ``control`` (mathematically identical to
    row-index detrending on regular grids while avoiding spurious cadence-jump autocorrelation on
    irregular grids). ``"continuous_hinge_x"`` and ``"row_index"`` remain available for ablations.
    """
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)
    x_arr = (
        np.asarray(control, dtype=float)
        if (control is not None and len(control) == n and residual_model != "row_index")
        else None
    )
    if residual_model == "continuous_hinge_x" and x_arr is not None and 2 <= idx <= n - 2:
        mask = np.isfinite(y_arr) & np.isfinite(x_arr)
        if int(np.sum(mask)) >= 12 and float(np.std(x_arr[mask])) > 1e-18:
            y_mean = float(np.mean(y_arr[mask]))
            y_c = y_arr - y_mean
            y_ref_scale = max(float(np.std(y_c[mask])), float(np.max(np.abs(y_arr[mask]))))
            u_phys, _ = _normalized_control_axis(n, x_arr)
            u0 = float(u_phys[idx])
            design = np.column_stack([np.ones(n, dtype=float), u_phys, np.maximum(u_phys - u0, 0.0)])
            coef, *_ = np.linalg.lstsq(design[mask], y_c[mask], rcond=None)
            res = y_c - (design @ coef)
            phis = []
            for seg in (res[:idx], res[idx:]):
                if len(seg) >= 12:
                    phis.append(_ar1_lag1(seg, detrend=False, ref_scale=y_ref_scale))
            if not phis:
                return 0.0
            return float(max(0.0, min(0.98, float(np.median(phis)))))
    phis = []
    if x_arr is not None:
        for xs, ys in ((x_arr[:idx], y_arr[:idx]), (x_arr[idx:], y_arr[idx:])):
            if len(ys) >= 12:
                phis.append(_ar1_lag1(ys, detrend=True, x_seg=xs))
    else:
        for seg in (y_arr[:idx], y_arr[idx:]):
            if len(seg) >= 12:
                phis.append(_ar1_lag1(seg, detrend=True))
    if not phis:
        return 0.0
    return float(max(0.0, min(0.98, float(np.median(phis)))))


def _volatility_deviation_series(y: np.ndarray) -> np.ndarray:
    """Scale-normalized absolute first-difference deviations (domain-free, invariant to level scaling)."""
    dy = np.diff(y)
    sd_y = float(np.std(y)) if float(np.std(y)) > 0.0 else 1.0
    denom = np.maximum(0.5 * (np.abs(y[:-1]) + np.abs(y[1:])), sd_y)
    rel = dy / denom
    return np.abs(rel - float(np.median(rel)))


def _deseasonalize_fft_dominant(
    y: np.ndarray,
    min_dom_frac: float = 0.30,
) -> Optional[Tuple[np.ndarray, float, int, List[int]]]:
    """Domain-free spectral deseasonalization removing dominant narrowband cycle (>= 3 cycles).

    Returns ``(y_deseasonalized, dominant_power_fraction, fundamental_bin, removed_bins)``
    when a dominant periodic component accounts for >= ``min_dom_frac`` of detrended AC power,
    else ``None``.
    """
    n = len(y)
    if n < 24 or np.std(y) == 0.0 or not np.all(np.isfinite(y)):
        return None
    t = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t, y, 1)
    res = y - (intercept + slope * t)
    spec = np.fft.rfft(res)
    power = np.abs(spec) ** 2
    if len(power) <= 5:
        return None
    total_ac = float(np.sum(power[1:]))
    if total_ac <= 0.0:
        return None

    k_dom = 3 + int(np.argmax(power[3:]))
    med_p = float(np.median(power[3:]))
    cluster_bins = [
        k
        for k in (k_dom - 1, k_dom, k_dom + 1)
        if 3 <= k < len(spec) and (k == k_dom or power[k] > 10.0 * med_p)
    ]
    dom_frac = float(sum(power[k] for k in cluster_bins) / total_ac)
    if dom_frac < min_dom_frac:
        return None

    spec_seas = np.zeros_like(spec)
    removed: List[int] = []
    for m in (1, 2, 3, 4):
        center = m * k_dom
        for kb in (center - 1, center, center + 1):
            if 3 <= kb < len(spec) and (kb in cluster_bins or (m > 1 and power[kb] > 10.0 * med_p)):
                spec_seas[kb] = spec[kb]
                removed.append(kb)

    seasonal = np.fft.irfft(spec_seas, n=n)
    return y - seasonal, dom_frac, k_dom, sorted(set(removed))


def _vo2_tension_gap_series(
    y: np.ndarray,
    window: int = 40,
    max_evals: int = 45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window Voie 2 tension_gap (d_div - d_sat) using fast C1/C3 agents on SharedSignalContext."""
    n = len(y)
    w = max(24, min(int(window), max(24, n // 3)))
    if n < w + 6:
        return np.array([], dtype=int), np.array([], dtype=float)
    positions = np.linspace(0, n - w, min(max_evals, n - w + 1), dtype=int)
    positions = np.unique(positions)
    centers = positions + w // 2
    gaps = np.full(len(positions), np.nan, dtype=float)
    fast_c1 = (_fn_higuchi, _fn_petrosian, _fn_sevcik)
    fast_c3 = (_fn_levina_bickel, _fn_pca_participation)
    for k, pos in enumerate(positions):
        ctx = SharedSignalContext(y[pos : pos + w], max_embed_pts=140)
        if ctx.std <= 1e-12:
            continue
        c1_vals = [v for fn in fast_c1 if math.isfinite(v := float(fn(ctx)))]
        c3_vals = [v for fn in fast_c3 if math.isfinite(v := float(fn(ctx)))]
        if c1_vals and c3_vals:
            gaps[k] = float(np.median(c3_vals) - np.median(c1_vals))
    return centers, gaps


def scan_vo2_tension_shift(
    x: np.ndarray,
    y: np.ndarray,
    window: int = 40,
    min_group: int = 3,
    n_perm_screen: int = 39,
    seed: int = 42,
) -> Dict[str, Any]:
    """Geometric Voie 2 detector: finds shifts in d_div - d_sat even at constant mean & variance."""
    n = len(y)
    centers, gaps = _vo2_tension_gap_series(y, window=window, max_evals=36)
    ok = np.isfinite(gaps)
    if int(np.sum(ok)) < max(8, 2 * min_group):
        return {"status": "insufficient_data", "detector": "vo2_tension_shift"}
    c_ok = centers[ok]
    g_ok = gaps[ok]
    w_gap = max(min_group, min(8, len(g_ok) // 3))
    d_obs, idx_g = _scan_max_d(x[c_ok], g_ok, window=w_gap, min_group=min_group)
    if idx_g is None or not math.isfinite(d_obs):
        return {"status": "no_candidate", "detector": "vo2_tension_shift"}
    orig_idx = int(c_ok[idx_g])
    rng = np.random.default_rng(seed + 881)
    exceed = 0
    for _ in range(n_perm_screen):
        perm_y = generate_surrogate(y, mode="iaaft", rng=rng)
        _, pg = _vo2_tension_gap_series(perm_y, window=window, max_evals=36)
        pok = np.isfinite(pg)
        if int(np.sum(pok)) >= max(8, 2 * min_group):
            d_p, _ = _scan_max_d(np.arange(int(np.sum(pok)), dtype=float), pg[pok], window=max(min_group, min(6, int(np.sum(pok)) // 3)), min_group=min_group)
            if math.isfinite(d_p) and abs(d_p) >= abs(d_obs):
                exceed += 1
    p_corr = float((exceed + 1) / (n_perm_screen + 1))
    pre_g = g_ok[:idx_g]
    post_g = g_ok[idx_g:]
    return {
        "status": "ok",
        "detector": "vo2_tension_shift",
        "idx": orig_idx,
        "control_value": float(x[orig_idx]),
        "cohen_d": float(d_obs),
        "pre_stat": float(np.mean(pre_g)) if len(pre_g) else float("nan"),
        "post_stat": float(np.mean(post_g)) if len(post_g) else float("nan"),
        "p_scan_null": p_corr,
        "p_channel_raw": p_corr,
        "p_permutation_scan_corrected": p_corr,
        "window_used": int(window),
        "n_gap_points": int(len(g_ok)),
    }


def scan_structural_channels(
    control: Any,
    target: Any,
    w_small: int,
    w_large: int,
    min_group: int = 4,
    n_perm: int = 200,
    seed: int = 42,
    n_refined_perm: int = 2000,
) -> Dict[str, Any]:
    """Evaluate complementary domain-free break channels: jump, slope, volatility, and FFT deseasonalization."""
    y = np.asarray(target, dtype=float)
    x = np.asarray(control, dtype=float)
    n = len(y)
    out: Dict[str, Any] = {}

    # 1. Detrended jump (local linear discontinuity at physical boundary coordinate x[i])
    u_phys, _ = _normalized_control_axis(n, x)
    if n >= 2 * max(4, w_small) + 2 and np.all(np.isfinite(y)):
        w_j = int(max(6, min(w_small, n // 3)))
        idx_j, dj, _ = _local_linear_stats_vec(y, w_j, control=x)
        if len(dj):
            pos_j = int(np.argmax(np.abs(dj)))
            best_i = int(idx_j[pos_j])
            best_dj = float(dj[pos_j])
            t_jump = float(abs(best_dj) / math.sqrt(8.0 / w_j))
            phi_j = within_regime_ar1(y, best_i, control=x)
            # Scan-corrected residual block-permutation null reconstructing base_j + permuted residual blocks
            deg_j = min(3, max(1, n // 30))
            base_j = np.polyval(np.polyfit(u_phys, y, deg_j), u_phys)
            res_j = y - base_j
            bl_j = int(max(2, min(8, w_j // 4)))

            def _dj_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                total = int(m_perm)
                chunks: List[np.ndarray] = []
                done = 0
                while done < total:
                    cur = min(256, total - done)
                    rb_mat = _block_permute_batch(res_j, bl_j, cur, r_gen)
                    vals = _local_linear_stats_batch(base_j[None, :] + rb_mat, w_j, stat="jump", control=x)
                    chunks.append(vals[np.isfinite(vals)])
                    done += cur
                null_arr = np.concatenate(chunks) if chunks else np.array([], dtype=float)
                return (
                    (1.0 + float(np.sum(null_arr >= abs(best_dj)))) / (len(null_arr) + 1.0)
                    if len(null_arr)
                    else float("nan")
                )

            p_scr_j, p_ref_j, p_j, n_used_j = _refine_scan_p(
                _dj_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=301
            )
            out["detrended_jump"] = {
                "status": "ok",
                "idx": best_i,
                "control_value": float(x[best_i]),
                "effect_d": best_dj,
                "t_stat": t_jump,
                "window_used": w_j,
                "phi_within": phi_j,
                "p_residual_block_perm_scan": float(p_j),
                "p_screen": p_scr_j,
                "p_refined": p_ref_j,
                "n_scan_perm_used": int(n_used_j),
                "p_scan_null": float(p_j),
                "p_channel_raw": float(p_j),
                "null_model": "residual_block_permutation_scan",
                "null_block_len": bl_j,
            }
        else:
            out["detrended_jump"] = {"status": "insufficient_data"}
    else:
        out["detrended_jump"] = {"status": "insufficient_data"}

    # 2. Slope break (local linear slope difference on physical control axis x + quadratic curvature guard)
    if n >= 2 * max(8, w_large) + 2 and np.all(np.isfinite(y)):
        w_s = int(max(8, min(w_large, n // 3)))
        idx_s, _, ts = _local_linear_stats_vec(y, w_s, control=x)
        if len(ts):
            pos_s = int(np.argmax(np.abs(ts)))
            best_is = int(idx_s[pos_s])
            best_ts = float(ts[pos_s])
            phi_s = within_regime_ar1(y, best_is, control=x)
            d_slope_equiv = float(best_ts / math.sqrt(w_s))
            # 2a. Scan-corrected residual block-permutation null under single global-line H0 on physical x
            y_sc = y - float(np.mean(y))
            res_s = y_sc - np.polyval(np.polyfit(u_phys, y_sc, 1), u_phys)
            bl_s = int(max(2, min(8, w_s // 4)))

            def _sb_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                total = int(m_perm)
                chunks: List[np.ndarray] = []
                done = 0
                while done < total:
                    cur = min(256, total - done)
                    rb_mat = _block_permute_batch(res_s, bl_s, cur, r_gen)
                    vals = _local_linear_stats_batch(rb_mat, w_s, stat="slope", control=x)
                    chunks.append(vals[np.isfinite(vals)])
                    done += cur
                null_arr = np.concatenate(chunks) if chunks else np.array([], dtype=float)
                return (
                    (1.0 + float(np.sum(null_arr >= abs(best_ts)))) / (len(null_arr) + 1.0)
                    if len(null_arr)
                    else float("nan")
                )

            p_scr_s, p_ref_s, p_s, n_used_s = _refine_scan_p(
                _sb_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=302
            )

            # 2b. Competing smooth quadratic curvature null H0_quad on physical x (v7.9.0):
            #     Compare 3-param smooth quadratic vs 3-param continuous hinge at best_is (+1 search df BIC penalty)
            #     and evaluate block-permuted smooth-quadratic surrogate scan p_quadratic_null.
            yhat_q = np.polyval(np.polyfit(u_phys, y_sc, 2), u_phys)
            res_q = y_sc - yhat_q
            sse_quad = float(np.sum(res_q * res_q))
            u0 = float(u_phys[best_is])
            design_hinge = np.column_stack([np.ones(n, dtype=float), u_phys, np.maximum(u_phys - u0, 0.0)])
            coef_h, *_ = np.linalg.lstsq(design_hinge, y_sc, rcond=None)
            res_h = y_sc - (design_hinge @ coef_h)
            sse_hinge = float(np.sum(res_h * res_h))
            delta_bic_hq = float(
                n * math.log(max(sse_quad, 1e-18) / max(sse_hinge, 1e-18)) - math.log(max(n, 2))
            )
            rng_q = np.random.default_rng(np.random.SeedSequence([int(seed), 309, n]))
            n_q_perm = int(max(100, min(200, int(n_perm))))
            rb_q = _block_permute_batch(res_q, bl_s, n_q_perm, rng_q)
            q_vals = _local_linear_stats_batch(yhat_q[None, :] + rb_q, w_s, stat="slope", control=x)
            q_vals = q_vals[np.isfinite(q_vals)]
            p_quad_null = (
                float((1.0 + np.sum(q_vals >= abs(best_ts))) / (len(q_vals) + 1.0))
                if len(q_vals)
                else float("nan")
            )
            smooth_curv_pref = bool(
                (delta_bic_hq <= 0.0) or (math.isfinite(p_quad_null) and p_quad_null > 0.05)
            )
            # Composite intersection-union p-value against BOTH linear and smooth-quadratic nulls
            p_sb_comp = (
                float(max(p_s, p_quad_null))
                if (math.isfinite(p_s) and math.isfinite(p_quad_null))
                else float(p_s)
            )

            out["slope_break"] = {
                "status": "ok",
                "idx": best_is,
                "control_value": float(x[best_is]),
                "t_stat": best_ts,
                "cohen_d_equiv": d_slope_equiv,
                "window_used": w_s,
                "phi_within": phi_s,
                "phi_within_model": "two_lines_x",
                "p_residual_block_perm_scan": float(p_s),
                "p_quadratic_null": p_quad_null,
                "delta_bic_hinge_vs_quad": round(delta_bic_hq, 4),
                "smooth_curvature_preferred": smooth_curv_pref,
                "p_screen": p_scr_s,
                "p_refined": p_ref_s,
                "n_scan_perm_used": int(n_used_s),
                "p_scan_null": p_sb_comp,
                "p_channel_raw": p_sb_comp,
                "null_model": "residual_block_permutation_scan_with_quadratic_guard",
                "null_block_len": bl_s,
            }
        else:
            out["slope_break"] = {"status": "insufficient_data"}
    else:
        out["slope_break"] = {"status": "insufficient_data"}

    # 3. Volatility / dispersion shift on scale-normalized first differences
    if n >= 2 * max(8, w_large) + 4 and np.all(np.isfinite(y)):
        vy = _volatility_deviation_series(y)
        w_v = int(max(min_group, min(w_large, len(vy) // 3)))
        d_vol, idx_v = _scan_max_d(x[1:], vy, window=w_v, min_group=min_group)
        if idx_v is not None and math.isfinite(d_vol):
            real_idx = int(min(n - 1, idx_v + 1))

            def _vol_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                pv, _, _ = scan_corrected_p(
                    x[1:], vy, window=w_v, min_group=min_group, n_perm=m_perm, seed=seed + 307, rng=r_gen
                )
                return pv

            p_scr_v, p_ref_v, p_vol, n_used_v = _refine_scan_p(
                _vol_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=307
            )
            out["volatility_shift"] = {
                "status": "ok",
                "idx": real_idx,
                "idx_vy": int(idx_v),
                "control_value": float(x[real_idx]),
                "cohen_d": float(d_vol),
                "window_used": w_v,
                "p_permutation_scan_corrected": float(p_vol),
                "p_screen": p_scr_v,
                "p_refined": p_ref_v,
                "n_scan_perm_used": int(n_used_v),
                "p_scan_null": float(p_vol),
                "p_channel_raw": float(p_vol),
                "null_model": "target_permutation_scan",
            }
        else:
            out["volatility_shift"] = {"status": "no_finite_threshold"}
    else:
        out["volatility_shift"] = {"status": "insufficient_data"}

    # 4. Spectral deseasonalized level shift (when strong periodic oscillation masks shifts)
    deseas = _deseasonalize_fft_dominant(y) if (n >= 24 and np.all(np.isfinite(y))) else None
    if deseas is not None:
        y_des, dom_frac, k_dom, removed_bins = deseas
        w_d = int(max(min_group, min(w_small, n // 3)))
        d_des, idx_des = _scan_max_d(x, y_des, window=w_d, min_group=min_group)
        if idx_des is not None and math.isfinite(d_des):
            def _des_scan_p(m_perm: int, r_gen: np.random.Generator) -> float:
                pd_val, _, _ = scan_corrected_p(
                    x, y_des, window=w_d, min_group=min_group, n_perm=m_perm, seed=seed + 311, rng=r_gen
                )
                return pd_val

            p_scr_d, p_ref_d, p_des, n_used_d = _refine_scan_p(
                _des_scan_p, int(n_perm), int(n_refined_perm), seed, channel_salt=311
            )
            out["deseasonalized_shift"] = {
                "status": "ok",
                "idx": int(idx_des),
                "control_value": float(x[int(idx_des)]),
                "cohen_d": float(d_des),
                "window_used": w_d,
                "p_permutation_scan_corrected": float(p_des),
                "p_screen": p_scr_d,
                "p_refined": p_ref_d,
                "n_scan_perm_used": int(n_used_d),
                "p_scan_null": float(p_des),
                "p_channel_raw": float(p_des),
                "null_model": "target_permutation_scan",
                "dominant_power_fraction": float(dom_frac),
                "fundamental_fft_bin": int(k_dom),
                "removed_fft_bins": removed_bins,
            }
        else:
            out["deseasonalized_shift"] = {"status": "no_finite_threshold"}
    else:
        out["deseasonalized_shift"] = {"status": "not_strongly_periodic"}

    return out


def cascade_5_thresholds(
    control: Any,
    target: Any,
    central_idx: Optional[int],
    seed: int = 42,
    gaussian_sigma: float = 2.0,
) -> Dict[str, Any]:
    """Derive 5-point F1/F2 cascade (T-2, T-1, T0, T+1, T+2) around central threshold T0."""
    y = np.asarray(target, dtype=float)
    x = np.asarray(control, dtype=float)
    n = len(y)
    if n < 20 or len(x) != n or central_idx is None or not (0 <= int(central_idx) < n):
        return {"status": "insufficient_data"}

    derivs = _f1_f2(y, x, gaussian_sigma=gaussian_sigma)
    f1 = np.asarray(derivs["f1"], dtype=float)
    f2 = np.asarray(derivs["f2"], dtype=float)
    ci = int(central_idx)

    def _peak(values: np.ndarray, lo: int, hi: int, order_name: str) -> Dict[str, Any]:
        lo_c = max(0, int(lo))
        hi_c = min(n, int(hi))
        if hi_c - lo_c < 3:
            return {
                "idx": None,
                "control_value": float("nan"),
                "metric_value": float("nan"),
                "derivative_order": order_name,
                "note": "insufficient segment",
            }
        ix = np.arange(lo_c, hi_c)
        ix = ix[np.isfinite(values[ix])]
        if len(ix) == 0:
            return {
                "idx": None,
                "control_value": float("nan"),
                "metric_value": float("nan"),
                "derivative_order": order_name,
                "note": "derivative unavailable",
            }
        j = int(ix[np.argmax(np.abs(values[ix]))])
        return {
            "idx": j,
            "control_value": float(x[j]),
            "metric_value": float(values[j]),
            "absolute_metric": float(abs(values[j])),
            "derivative_order": order_name,
        }

    t0 = {
        "idx": ci,
        "control_value": float(x[ci]),
        "f1_velocity": float(f1[ci]) if math.isfinite(f1[ci]) else float("nan"),
        "f2_acceleration": float(f2[ci]) if math.isfinite(f2[ci]) else float("nan"),
        "derivative_order": "F1+F2",
    }
    return {
        "status": "ok",
        "T_minus2": _peak(f2, 3, ci, "F2"),
        "T_minus1": _peak(f1, 3, ci, "F1"),
        "T0": t0,
        "T_plus1": _peak(f1, ci + 1, n - 3, "F1"),
        "T_plus2": _peak(f2, ci + 1, n - 3, "F2"),
        "derivative_specification": f"{derivs['f1_definition']}; {derivs['f2_definition']}",
        "smoothing": "Gaussian",
        "gaussian_sigma": float(gaussian_sigma),
    }


def detect_control_folding_risk(
    control_raw: Any,
    row_ids_sorted: Optional[np.ndarray] = None,
    detected_t0: Optional[float] = None,
) -> Dict[str, Any]:
    """Theorem 2 Branch-Folding Risk Diagnostic (v8.12.0).

    Detects when an ordered control axis was originally a smooth non-monotonic
    (unimodal / bell-shaped / U-shaped) response curve in input row order.
    Sorting such a response folds its two branches together below the window
    endpoint ``c* = max(c(x_min), c(x_max))`` (or above ``min`` for inverted
    valleys), inducing an artificial discontinuity in monotone covariates at
    ``c*`` even without a physical singularity there.

    Purely diagnostic (domain-agnostic): never alters A/B/C/D grades on valid
    monotonic axes, and emits an explicit warning when branch folding is likely.
    """
    c_raw = np.asarray(control_raw, dtype=float).ravel()
    fin = c_raw[np.isfinite(c_raw)]
    n = len(fin)
    if n < 12 or float(np.std(fin)) <= 1e-12:
        return {
            "folding_risk": False,
            "risk_level": "low",
            "spearman_vs_input_order": float("nan"),
            "raw_lag1_autocorr": float("nan"),
            "median_order_jump_frac": float("nan"),
            "interior_peak_prominence": 0.0,
            "predicted_fold_boundary_c_star": None,
            "t0_near_fold_boundary": None,
            "warning": None,
        }

    idx_raw = np.arange(n, dtype=float)
    r_idx = np.argsort(np.argsort(idx_raw)).astype(float)
    r_c = np.argsort(np.argsort(fin)).astype(float)
    spearman_order = (
        float(np.corrcoef(r_idx, r_c)[0, 1])
        if float(np.std(r_c)) > 0.0
        else 0.0
    )
    r1 = (
        float(np.corrcoef(fin[:-1], fin[1:])[0, 1])
        if float(np.std(fin[:-1])) > 0.0 and float(np.std(fin[1:])) > 0.0
        else 0.0
    )

    order = (
        np.asarray(row_ids_sorted, dtype=int).ravel()
        if row_ids_sorted is not None and len(row_ids_sorted) == n
        else np.argsort(fin, kind="stable")
    )
    median_jump_frac = (
        float(np.median(np.abs(np.diff(order)))) / float(n)
        if len(order) >= 2
        else 0.0
    )

    c_min = float(np.min(fin))
    c_max = float(np.max(fin))
    span = max(c_max - c_min, 1e-12)
    edge_k = max(1, min(3, n // 20))
    left_edge = float(np.median(fin[:edge_k]))
    right_edge = float(np.median(fin[-edge_k:]))

    # Check interior peak (bell-shaped) and interior valley (U-shaped)
    argmax_pos = int(np.argmax(fin)) / float(max(n - 1, 1))
    argmin_pos = int(np.argmin(fin)) / float(max(n - 1, 1))
    peak_prom = 0.0
    c_star: Optional[float] = None
    if 0.12 <= argmax_pos <= 0.88:
        fold_hi = max(left_edge, right_edge)
        prom_hi = max(0.0, (c_max - fold_hi) / span)
        if prom_hi > peak_prom:
            peak_prom = prom_hi
            c_star = float(max(fin[0], fin[-1]))
    if 0.12 <= argmin_pos <= 0.88:
        fold_lo = min(left_edge, right_edge)
        prom_lo = max(0.0, (fold_lo - c_min) / span)
        if prom_lo > peak_prom:
            peak_prom = prom_lo
            c_star = float(min(fin[0], fin[-1]))

    t0_near: Optional[bool] = None
    if detected_t0 is not None and c_star is not None and math.isfinite(float(detected_t0)):
        t0_near = bool(abs(float(detected_t0) - c_star) <= 0.12 * span)

    # High risk: smooth curve in raw order (r1 >= 0.70) that is strongly non-monotonic
    # (|spearman| < 0.75) with either prominent interior extremum (>= 0.25) or heavy branch interleaving
    high_risk = bool(
        r1 >= 0.70
        and abs(spearman_order) < 0.75
        and (peak_prom >= 0.25 or median_jump_frac >= 0.15)
    )
    mod_risk = bool(
        (not high_risk)
        and r1 >= 0.55
        and abs(spearman_order) < 0.85
        and (peak_prom >= 0.20 or median_jump_frac >= 0.10)
    )
    risk_level = "high" if high_risk else ("moderate" if mod_risk else "low")
    folding_risk = bool(high_risk or mod_risk)
    warning = None
    if folding_risk:
        c_star_s = f"{c_star:.6g}" if c_star is not None else "n/a"
        warning = (
            f"Theorem 2 Branch-Folding Risk ({risk_level}): control axis is smooth in input order "
            f"(r1={r1:.3f}) yet non-monotonic (|rho|={abs(spearman_order):.3f}, "
            f"prominence={peak_prom:.2f}, median_jump={median_jump_frac:.2f}). "
            f"Sorting folds branches near endpoint c*={c_star_s}; verify threshold is not a window-boundary fold artifact."
        )

    return {
        "folding_risk": folding_risk,
        "risk_level": risk_level,
        "spearman_vs_input_order": float(spearman_order),
        "raw_lag1_autocorr": float(r1),
        "median_order_jump_frac": float(median_jump_frac),
        "interior_peak_prominence": float(peak_prom),
        "predicted_fold_boundary_c_star": c_star,
        "t0_near_fold_boundary": t0_near,
        "warning": warning,
    }


def scan_multivariate_channels(
    control: Any,
    fluxes: Dict[str, np.ndarray],
    window: int = 40,
    min_group: int = 4,
    n_perm: int = 200,
    n_surrogates: int = 200,
    seed: int = 42,
    variance_floor_ratio: float = 0.10,
) -> Dict[str, Any]:
    """Composite multivariate break scan with Cholesky-coupled surrogate falsification (v8.12.0).

    1. Evaluates P2 stability-weighted composite sliding Cohen's d across all usable fluxes
       with scale-invariant empirical-Bayes variance stabilization (``variance_floor_ratio``)
       applied identically to observed and surrogate trajectories to prevent edge collapse on
       flat pre-critical plateaus.
    2. Computes joint-time i.i.d. permutation scan-corrected p-value (preserving instantaneous
       cross-flux correlations).
    3. Computes a Cholesky-coupled Marriott-Pope (1954) bias-corrected AR(1) / ARIMA(1,1,0)
       multivariate surrogate null preserving BOTH per-channel temporal autocorrelation and
       the instantaneous K x K cross-channel innovation covariance matrix.
    """
    x = np.asarray(control, dtype=float)
    n = len(x)
    usable: List[Tuple[str, np.ndarray]] = []
    for name, arr in fluxes.items():
        a = np.asarray(arr, dtype=float)
        if len(a) == n and np.all(np.isfinite(a)) and np.std(a) > 0.0:
            usable.append((name, a))

    if len(usable) < 2:
        return {
            "status": "univariate_only",
            "verdict": "univariate_only",
            "n_fluxes_usable": len(usable),
            "note": "at least 2 finite non-constant fluxes required for multivariate composite scan",
        }

    if n < 2 * min_group + 4:
        return {"status": "insufficient_data", "verdict": "insufficient_data", "n_fluxes_usable": len(usable)}

    w = int(max(min_group, min(window, max(min_group, n // 3))))
    eta = float(max(0.0, variance_floor_ratio))
    d_curves: List[np.ndarray] = []
    weights: List[float] = []
    idx_ref: Optional[np.ndarray] = None

    for _, arr in usable:
        idx_c, d_c = _sliding_cohen_d_vec(arr, w, variance_floor_ratio=eta)
        if len(d_c) == 0:
            continue
        idx_ref = idx_c
        d_clean = np.where(np.isfinite(d_c), d_c, 0.0)
        d_curves.append(d_clean)
        weights.append(stability_weight(np.abs(d_clean)))

    if idx_ref is None or len(d_curves) < 2:
        return {"status": "insufficient_data", "verdict": "insufficient_data", "n_fluxes_usable": len(usable)}

    w_arr = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w_arr))
    w_norm = w_arr / w_sum if w_sum > 0.0 else np.full(len(w_arr), 1.0 / len(w_arr))

    d_mat = np.vstack(d_curves)  # (K, n_cands)
    comp = np.sqrt(np.sum((w_norm[:, None]) * (d_mat ** 2), axis=0))
    pos = int(np.argmax(comp))
    best_idx = int(idx_ref[pos])
    obs_comp = float(comp[pos])

    per_flux_at_t0 = {
        name: float(d_mat[k, pos]) for k, (name, _) in enumerate(usable)
    }

    rng = np.random.default_rng(seed + 404)
    k_flux = len(usable)
    raw_mat = np.vstack([arr for _, arr in usable])  # (K, n)
    idx_mv = np.arange(w, n - w, dtype=int)

    def _eval_batch_composite(sim_3d: np.ndarray) -> np.ndarray:
        """Compute max stability-weighted composite Cohen's d across (B, K, n) trajectories."""
        b_cur = sim_3d.shape[0]
        dp_all = np.empty((b_cur, k_flux, len(idx_mv)), dtype=float)
        w_dyn = np.empty((b_cur, k_flux), dtype=float)
        for fk in range(k_flux):
            yp = sim_3d[:, fk, :]
            xc = yp - np.mean(yp, axis=1, keepdims=True)
            floor_sq = ((eta * np.std(xc, axis=1, keepdims=True)) ** 2) if eta > 0.0 else 0.0
            cs1 = np.zeros((b_cur, n + 1), dtype=float)
            np.cumsum(xc, axis=1, out=cs1[:, 1:])
            cs2 = np.zeros((b_cur, n + 1), dtype=float)
            np.cumsum(xc * xc, axis=1, out=cs2[:, 1:])
            s_pre = cs1[:, idx_mv] - cs1[:, idx_mv - w]
            s_post = cs1[:, idx_mv + w] - cs1[:, idx_mv]
            s2_pre = cs2[:, idx_mv] - cs2[:, idx_mv - w]
            s2_post = cs2[:, idx_mv + w] - cs2[:, idx_mv]
            m_pre = s_pre / w
            m_post = s_post / w
            v_pre = np.maximum(0.0, (s2_pre - s_pre * m_pre) / (w - 1))
            v_post = np.maximum(0.0, (s2_post - s_post * m_post) / (w - 1))
            pooled = np.sqrt(0.5 * (v_pre + v_post) + floor_sq)
            with np.errstate(divide="ignore", invalid="ignore"):
                dp = np.where((pooled > 0.0) & np.isfinite(pooled), (m_post - m_pre) / pooled, 0.0)
            dp = np.where(np.isfinite(dp), dp, 0.0)
            dp_all[:, fk, :] = dp
            abs_dp = np.abs(dp)
            if abs_dp.shape[1] < 2:
                w_dyn[:, fk] = 1.0
            else:
                md = np.mean(abs_dp, axis=1)
                sd = np.std(abs_dp, axis=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    w_dyn[:, fk] = np.where(md > 0.0, 1.0 / (1.0 + sd / md), 0.5)
        w_tot = np.sum(w_dyn, axis=1, keepdims=True)
        w_n = np.where(w_tot > 0.0, w_dyn / w_tot, 1.0 / k_flux)
        comp_sq = np.sum(w_n[:, :, None] * (dp_all * dp_all), axis=1)
        return np.max(np.sqrt(comp_sq), axis=1)

    # 1. Joint-time i.i.d. permutation scan-corrected p-value
    null_chunks: List[np.ndarray] = []
    done = 0
    total_mv = int(n_perm)
    while done < total_mv:
        cur = min(64, total_mv - done)
        orders = np.argsort(rng.random((cur, n)), axis=1)
        sim_perm = np.empty((cur, k_flux, n), dtype=float)
        for fk in range(k_flux):
            sim_perm[:, fk, :] = raw_mat[fk][orders]
        null_chunks.append(_eval_batch_composite(sim_perm))
        done += cur

    null_arr = np.concatenate(null_chunks) if null_chunks else np.array([], dtype=float)
    p_corr = (
        (1.0 + float(np.sum(null_arr >= obs_comp))) / (len(null_arr) + 1.0)
        if len(null_arr)
        else float("nan")
    )

    # 2. Cholesky-coupled Marriott-Pope AR(1) / ARIMA(1,1,0) multivariate surrogate null (v7.8.0)
    m_half = max(12.0, float(min(max(best_idx, 1), max(n - best_idx, 1))))
    ch_models: List[str] = []
    ch_phi_sim: List[float] = []
    ch_phi_mp: List[float] = []
    innov_list: List[np.ndarray] = []
    rho_abs_list: List[float] = []
    jump_abs_list: List[float] = []

    for fk, (fname, arr) in enumerate(usable):
        phi_w = within_regime_ar1(arr, best_idx, control=x)
        phi_mp = (
            float(min(0.99, max(phi_w, (m_half * phi_w + 2.0) / max(m_half - 4.0, 1.0))))
            if (math.isfinite(phi_w) and phi_w > 0.0)
            else 0.0
        )
        dy = np.diff(arr)
        phi_dy = 0.0
        if len(dy) >= 10 and float(np.std(dy)) > 0.0:
            v_dy = float(np.corrcoef(dy[:-1], dy[1:])[0, 1])
            if math.isfinite(v_dy):
                phi_dy = v_dy
        use_rw = (phi_mp >= 0.90) and (abs(phi_dy) < 0.25)
        use_arima = (not use_rw) and (phi_mp >= 0.75) and (phi_dy >= 0.25)
        model_k = "arima_0_1_0" if use_rw else ("arima_1_1_0" if use_arima else "ar1")
        phi_k = (
            1.0
            if use_rw
            else (
                float(max(-0.90, min(0.90, phi_dy)))
                if use_arima
                else (max(phi_mp, 0.98) if (phi_mp >= 0.78 and abs(phi_dy) < 0.25) else phi_mp)
            )
        )
        ch_models.append(model_k)
        ch_phi_sim.append(phi_k)
        ch_phi_mp.append(phi_mp)

        # Innovation residuals aligned to length n - 2 across all K channels
        if n >= 4:
            if use_rw:
                e_k = dy[1:]
            elif use_arima:
                e_k = dy[1:] - phi_k * dy[:-1]
            else:
                e_k = (arr[1:] - phi_k * arr[:-1])[1:]
            e_k = e_k - float(np.mean(e_k))
            sd_e = float(np.std(e_k))
            innov_list.append(e_k / sd_e if sd_e > 0.0 else np.zeros_like(e_k))

        # Monotone-trend continuity check per channel (rank correlation without pandas overhead)
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(arr)).astype(float)
        if float(np.std(rx)) > 0.0 and float(np.std(ry)) > 0.0:
            r_k = float(np.corrcoef(rx, ry)[0, 1])
            if math.isfinite(r_k):
                rho_abs_list.append(abs(r_k))
        if n >= 2 * max(6, w) + 2:
            w_j = int(max(6, min(w, n // 3)))
            idx_j, dj_arr, _ = _local_linear_stats_vec(arr, w_j)
            if len(dj_arr):
                # Evaluate local jump near best_idx
                j_pos = int(np.argmin(np.abs(idx_j - best_idx)))
                if math.isfinite(float(dj_arr[j_pos])):
                    jump_abs_list.append(abs(float(dj_arr[j_pos])))

    # Regularized K x K cross-channel innovation correlation matrix + Cholesky factor L
    if len(innov_list) == k_flux and len(innov_list[0]) >= 4:
        e_mat = np.vstack(innov_list)  # (K, n-2)
        corr_e = np.corrcoef(e_mat)
        corr_e = np.where(np.isfinite(corr_e), corr_e, np.eye(k_flux))
        corr_e = 0.5 * (corr_e + corr_e.T)
        np.fill_diagonal(corr_e, 1.0)
        # Ensure strict positive definiteness even for collinear fluxes
        eigvals, eigvecs = np.linalg.eigh(corr_e)
        eigvals = np.maximum(eigvals, 1e-4)
        corr_spd = (eigvecs * eigvals) @ eigvecs.T
        d_inv = 1.0 / np.sqrt(np.diag(corr_spd))
        corr_spd = corr_spd * np.outer(d_inv, d_inv)
        np.fill_diagonal(corr_spd, 1.0)
        chol_l = np.linalg.cholesky(0.9999 * corr_spd + 0.0001 * np.eye(k_flux))
        off_diag = corr_spd[~np.eye(k_flux, dtype=bool)]
        mean_abs_cross = float(np.mean(np.abs(off_diag))) if len(off_diag) else 0.0
    else:
        chol_l = np.eye(k_flux, dtype=float)
        mean_abs_cross = 0.0

    # Simulate coupled multivariate surrogate paths
    rng_surr = np.random.default_rng(np.random.SeedSequence([int(seed), 7801, k_flux, n]))
    surr_chunks: List[np.ndarray] = []
    total_surr = int(max(50, n_surrogates))
    burn = 50
    tot_len = n + burn
    done_s = 0
    while done_s < total_surr:
        cur = min(64, total_surr - done_s)
        z = rng_surr.normal(0.0, 1.0, size=(cur, k_flux, tot_len))
        e_corr = np.einsum("ij,bjt->bit", chol_l, z)
        sim_3d = np.empty((cur, k_flux, n), dtype=float)
        for fk in range(k_flux):
            p_k = ch_phi_sim[fk]
            ek = e_corr[:, fk, :].copy()
            if ch_models[fk] == "arima_0_1_0":
                sim_3d[:, fk, :] = np.cumsum(ek[:, burn:], axis=1)
            elif ch_models[fk] == "arima_1_1_0":
                ek[:, 0] = 0.0
                if abs(p_k) >= 1e-12:
                    for t_i in range(1, tot_len):
                        ek[:, t_i] += p_k * ek[:, t_i - 1]
                sim_3d[:, fk, :] = np.cumsum(ek[:, burn:], axis=1)
            else:
                denom_k = math.sqrt(max(1.0 - p_k * p_k, 0.05))
                ek[:, 0] /= denom_k
                if abs(p_k) >= 1e-12:
                    for t_i in range(1, tot_len):
                        ek[:, t_i] += p_k * ek[:, t_i - 1]
                sim_3d[:, fk, :] = ek[:, burn:]
        surr_chunks.append(_eval_batch_composite(sim_3d))
        done_s += cur

    surr_arr = np.concatenate(surr_chunks) if surr_chunks else np.array([], dtype=float)
    surr_arr = surr_arr[np.isfinite(surr_arr)]
    p_surr = (
        (1.0 + float(np.sum(surr_arr >= obs_comp))) / (len(surr_arr) + 1.0)
        if len(surr_arr)
        else float("nan")
    )
    surr_p95 = float(np.percentile(surr_arr, 95)) if len(surr_arr) else float("nan")

    mean_abs_rho = float(np.mean(rho_abs_list)) if rho_abs_list else 0.0
    max_abs_jump = float(np.max(jump_abs_list)) if jump_abs_list else float("nan")
    is_smooth_monotone = (
        mean_abs_rho >= 0.85 and (not math.isfinite(max_abs_jump) or max_abs_jump < 2.0)
    )

    if math.isfinite(p_corr) and p_corr <= 0.05:
        if is_smooth_monotone:
            mv_verdict = "rejected_monotone_trend"
        elif math.isfinite(p_surr) and p_surr <= 0.05 and obs_comp >= 1.0:
            mv_verdict = "multivariate_break_confirmed"
        else:
            mv_verdict = "rejected_autocorrelated_null"
    else:
        mv_verdict = "no_multivariate_evidence"

    return {
        "status": "ok",
        "verdict": mv_verdict,
        "idx": best_idx,
        "control_value": float(x[best_idx]),
        "composite_effect": obs_comp,
        "variance_floor_ratio": float(eta),
        "p_permutation_scan_corrected": float(p_corr),
        "p_multivariate_surrogate": float(p_surr),
        "multivariate_surrogate_null": {
            "model": "cholesky_coupled_marriott_pope_ar1_arima110",
            "n_surrogates": int(len(surr_arr)),
            "p_surrogate": float(p_surr),
            "surrogate_p95": surr_p95,
            "mean_abs_cross_corr": mean_abs_cross,
            "mean_abs_spearman_rho": mean_abs_rho,
            "max_local_detrended_jump": max_abs_jump if math.isfinite(max_abs_jump) else None,
            "per_channel_models": {usable[k][0]: ch_models[k] for k in range(k_flux)},
            "per_channel_phi_mp": {usable[k][0]: round(ch_phi_mp[k], 4) for k in range(k_flux)},
            "per_channel_phi_simulated": {usable[k][0]: round(ch_phi_sim[k], 4) for k in range(k_flux)},
        },
        "window_used": w,
        "n_fluxes": k_flux,
        "flux_weights": {usable[k][0]: float(w_norm[k]) for k in range(k_flux)},
        "per_flux_cohen_d_at_threshold": per_flux_at_t0,
    }


def detect_multiple_thresholds(
    control: Any,
    target: Any,
    min_group: int = 4,
    min_seg_len: int = 40,
    min_cohen_d: float = 0.5,
    max_p_perm: float = 0.05,
    max_thresholds: int = 5,
    n_perm: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Iterative binary segmentation finding multiple significant mean-shift thresholds."""
    x = np.asarray(control, dtype=float)
    y = np.asarray(target, dtype=float)
    n = len(y)
    if n < min_seg_len:
        return {"status": "insufficient_data", "n_thresholds": 0, "thresholds": []}

    found: List[Dict[str, Any]] = []
    queue: List[Tuple[int, int]] = [(0, n)]
    step_seed = seed + 606

    while queue and len(found) < int(max_thresholds):
        # Process longest candidate segment first
        queue.sort(key=lambda seg: seg[1] - seg[0], reverse=True)
        lo, hi = queue.pop(0)
        seg_len = hi - lo
        if seg_len < min_seg_len:
            continue
        w = int(max(min_group, min(seg_len // 5, seg_len // 3)))
        if seg_len < 2 * w + 2:
            continue

        x_seg, y_seg = x[lo:hi], y[lo:hi]
        d_seg, local_idx = _scan_max_d(x_seg, y_seg, window=w, min_group=min_group)
        if local_idx is None or not math.isfinite(d_seg) or abs(d_seg) < min_cohen_d:
            continue

        p_seg, _, _ = scan_corrected_p(
            x_seg,
            y_seg,
            window=w,
            min_group=min_group,
            n_perm=n_perm,
            seed=step_seed,
        )
        step_seed += 1
        if not math.isfinite(p_seg) or p_seg > max_p_perm:
            continue

        global_idx = int(lo + local_idx)
        found.append(
            {
                "idx": global_idx,
                "control_value": float(x[global_idx]),
                "cohen_d": float(d_seg),
                "p_permutation_scan_corrected": float(p_seg),
                "window_used": w,
                "segment_start_idx": int(lo),
                "segment_end_idx": int(hi),
            }
        )
        if global_idx - lo >= min_seg_len:
            queue.append((lo, global_idx))
        if hi - global_idx >= min_seg_len:
            queue.append((global_idx, hi))

    found.sort(key=lambda item: item["control_value"])
    return {
        "status": "ok",
        "n_thresholds": len(found),
        "thresholds": found,
    }

