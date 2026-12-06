from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union
import copy
import hashlib
import json
import math
import numpy as np
import pandas as pd
import sys
import time

# --- internal package imports ---
from .config import PHI, VERSION
from .agents import AgentResult, HolographicVector, IAAFTDiagnostics, MultiAgentOrchestrator, SharedSignalContext, TLogClass, _rk4_rossler, compute_maxT_global_pvalue, generate_surrogate, generate_surrogate_iaaft_adaptive
from .benchmarks import _generate_benchmark_systems
from .pipeline import _pkg_version, _strict_json
from .convergence import _parquet_engine_available, zscore_by_cohort
# --- end internal package imports ---

import os as _os
from collections import OrderedDict as _OrderedDict
from concurrent.futures import ProcessPoolExecutor as _ProcessPoolExecutor, as_completed as _as_completed

_CODE_SHA256_CACHE: Optional[str] = None


def _code_sha256() -> str:
    """Stable SHA-256 of the running source file (cached; falls back to VERSION if unavailable)."""
    global _CODE_SHA256_CACHE
    if _CODE_SHA256_CACHE is not None:
        return _CODE_SHA256_CACHE
    try:
        p = Path(__file__)
        if p.is_file():
            _CODE_SHA256_CACHE = hashlib.sha256(p.read_bytes()).hexdigest()
            return _CODE_SHA256_CACHE
    except Exception:
        pass
    _CODE_SHA256_CACHE = hashlib.sha256(VERSION.encode("utf-8")).hexdigest()
    return _CODE_SHA256_CACHE


def _env_fingerprint() -> str:
    """Compact runtime dependency fingerprint for provenance & cache keys."""
    return (
        f"py={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        f"|np={np.__version__}|pd={pd.__version__}|sp={_pkg_version('scipy')}"
    )


def _stable_system_id(system_name: str) -> int:
    """Position-independent 64-bit integer ID derived from canonical system name SHA-256."""
    return int.from_bytes(hashlib.sha256(str(system_name).encode("utf-8")).digest()[:8], "little")


def _limit_blas_threads(limit: int = 1) -> Dict[str, Any]:
    """Limit BLAS/OpenMP threads via explicit env override and threadpoolctl when installed."""
    lim_str = str(max(1, int(limit)))
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        _os.environ[env_k] = lim_str
    used_tpc = False
    try:
        from threadpoolctl import threadpool_limits  # type: ignore
        threadpool_limits(limits=int(limit))
        used_tpc = True
    except Exception:
        used_tpc = False
    return {"limit": int(limit), "threadpoolctl_applied": used_tpc}


def canonical_ordered_hash(series: Sequence[float]) -> str:
    """SHA-256 over IEEE-754 float64 values in their exact analyzed order (NOT sorted).

    Explicitly distinguishes finite values (0), NaN (1), +Inf (2), and -Inf (3),
    and normalizes -0.0 to +0.0.
    """
    arr = np.ascontiguousarray(np.asarray(series, dtype=np.float64).ravel())
    tags = np.where(
        np.isnan(arr),
        1,
        np.where(np.isposinf(arr), 2, np.where(np.isneginf(arr), 3, 0)),
    ).astype(np.uint8)
    clean = np.where(tags == 0, arr + 0.0, 0.0).astype("<f8", copy=False)
    h = hashlib.sha256()
    h.update(len(arr).to_bytes(8, "little"))
    h.update(tags.tobytes())
    h.update(clean.tobytes())
    return h.hexdigest()


def _safe_cache_encode(obj: Any) -> Any:
    """Safe JSON-compatible encoder (no pickle) preserving HolographicVector, AgentResult, NaN/Inf."""
    if isinstance(obj, HolographicVector):
        return {
            "__type__": "HolographicVector",
            "data": {k: _safe_cache_encode(v) for k, v in obj.__dict__.items()},
        }
    if isinstance(obj, AgentResult):
        return {
            "__type__": "AgentResult",
            "data": {k: _safe_cache_encode(v) for k, v in obj.__dict__.items()},
        }
    if isinstance(obj, TLogClass):
        return {"__type__": "TLogClass", "value": obj.value}
    if isinstance(obj, np.ndarray):
        return {"__type__": "ndarray", "dtype": str(obj.dtype), "data": _safe_cache_encode(obj.tolist())}
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if math.isnan(fv):
            return {"__float__": "nan"}
        if math.isinf(fv):
            return {"__float__": "+inf" if fv > 0 else "-inf"}
        return fv
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_cache_encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_cache_encode(v) for v in obj]
    return obj


def _safe_cache_decode(obj: Any) -> Any:
    """Inverse of _safe_cache_encode (strictly safe JSON decoding, zero code execution)."""
    if isinstance(obj, dict):
        if "__float__" in obj and len(obj) == 1:
            tag = obj["__float__"]
            return float("nan") if tag == "nan" else (float("inf") if tag == "+inf" else float("-inf"))
        t = obj.get("__type__")
        if t == "TLogClass":
            return TLogClass(obj["value"])
        if t == "ndarray":
            return np.asarray(_safe_cache_decode(obj["data"]), dtype=obj.get("dtype", "float64"))
        if t == "AgentResult":
            d = _safe_cache_decode(obj["data"])
            return AgentResult(**d)
        if t == "HolographicVector":
            d = _safe_cache_decode(obj["data"])
            return HolographicVector(**d)
        return {k: _safe_cache_decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_cache_decode(v) for v in obj]
    return obj


class DeterministicAnalysisCache:
    """Targeted deterministic cache (v8.11.0): safe SHA-256-verified JSON disk persistence
    (no pickle), LRU entry cap, and optional byte-size limit."""

    def __init__(
        self,
        enabled: bool = True,
        max_entries: Optional[int] = 1024,
        max_bytes: Optional[int] = None,
        disk_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_entries = int(max_entries) if (max_entries is not None and int(max_entries) > 0) else None
        self.max_bytes = int(max_bytes) if (max_bytes is not None and int(max_bytes) > 0) else None
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        if self.disk_dir is not None and self.enabled:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
        self._store: "_OrderedDict[str, Tuple[Any, int]]" = _OrderedDict()
        self._current_bytes: int = 0
        self.hits: int = 0
        self.disk_hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.integrity_failures: int = 0

    def make_key(
        self,
        series: Sequence[float],
        *,
        tau_strategy: str = "fixed",
        tau: Optional[int] = None,
        order_id: str = "analyzed",
        normalization_id: str = "raw",
        null_model_id: str = "none",
        n_surrogates: int = 0,
        seed: int = 42,
        extra: str = "",
    ) -> str:
        sig_h = canonical_ordered_hash(series)
        payload = (
            f"{VERSION}|{_code_sha256()}|{_env_fingerprint()}|{sig_h}|{tau_strategy}|{tau}|"
            f"{order_id}|{normalization_id}|{null_model_id}|{int(n_surrogates)}|{int(seed)}|{extra}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _put_mem(self, key: str, val: Any, n_bytes: int) -> None:
        if key in self._store:
            _, old_b = self._store.pop(key)
            self._current_bytes -= old_b
        self._store[key] = (copy.deepcopy(val), n_bytes)
        self._current_bytes += n_bytes
        while (self.max_entries is not None and len(self._store) > self.max_entries) or (
            self.max_bytes is not None and self._current_bytes > self.max_bytes and len(self._store) > 1
        ):
            _, (_, ev_b) = self._store.popitem(last=False)
            self._current_bytes -= ev_b
            self.evictions += 1

    def get_or_compute(self, key: str, compute_fn: Callable[[], Any]) -> Any:
        if self.enabled:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return copy.deepcopy(self._store[key][0])
            if self.disk_dir is not None:
                f_json = self.disk_dir / f"{key}.json"
                if f_json.is_file():
                    try:
                        raw_env = json.loads(f_json.read_text(encoding="utf-8"))
                        payload_str = raw_env.get("payload_json", "")
                        expected_h = raw_env.get("sha256", "")
                        actual_h = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()
                        if expected_h and actual_h == expected_h:
                            val = _safe_cache_decode(json.loads(payload_str))
                            self._put_mem(key, val, len(payload_str.encode("utf-8")))
                            self.hits += 1
                            self.disk_hits += 1
                            return copy.deepcopy(val)
                        self.integrity_failures += 1
                    except Exception:
                        self.integrity_failures += 1
        self.misses += 1
        val = compute_fn()
        if self.enabled:
            payload_str = json.dumps(_safe_cache_encode(val), separators=(",", ":"), allow_nan=False)
            n_b = len(payload_str.encode("utf-8"))
            self._put_mem(key, val, n_b)
            if self.disk_dir is not None:
                f_json = self.disk_dir / f"{key}.json"
                f_tmp = self.disk_dir / f".{key}.{_os.getpid()}.tmp"
                try:
                    env = {
                        "sha256": hashlib.sha256(payload_str.encode("utf-8")).hexdigest(),
                        "payload_json": payload_str,
                    }
                    f_tmp.write_text(json.dumps(env, separators=(",", ":"), allow_nan=False), encoding="utf-8")
                    _os.replace(f_tmp, f_json)
                except Exception:
                    pass
        return val

    def stats(self) -> Dict[str, int]:
        return {
            "enabled": int(self.enabled),
            "entries": len(self._store),
            "bytes": int(self._current_bytes),
            "hits": self.hits,
            "disk_hits": self.disk_hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "integrity_failures": self.integrity_failures,
        }


def generate_iaaft_multistart(
    series: np.ndarray,
    rng: np.random.Generator,
    n_starts: int = 5,
    max_iter: int = 100,
    tol_fft: float = 1e-3,
    return_projections: bool = False,
) -> Tuple[np.ndarray, IAAFTDiagnostics, Dict[str, Any]]:
    """v8.10.6+ Bloc A: IAAFT multi-start garantissant l'alignement exact entre le substitut
    retourné et le critère de sélection (eps_fft_selected == eps_fft_best de l'itéré retourné)."""
    x = np.asarray(series, dtype=np.float64).ravel()
    best_surr = x.copy()
    best_diag: Optional[IAAFTDiagnostics] = None
    best_eps = float("inf")
    selected_start_index = 0
    selected_start_seed = 0
    all_starts: List[Dict[str, Any]] = []
    n_s = max(1, int(n_starts))
    for s in range(n_s):
        start_seed = int(rng.integers(0, 2**62))
        rng_s = np.random.default_rng(start_seed)
        surr, diag = generate_surrogate_iaaft_adaptive(
            x,
            rng_s,
            max_iter=max_iter,
            tol_fft=tol_fft,
            return_projections=return_projections,
            return_best=True,
        )
        all_starts.append({
            "start_index": s,
            "start_seed": start_seed,
            "best_iteration": diag.best_iteration,
            "eps_fft_selected": diag.eps_fft_selected,
            "eps_fft_best": diag.eps_fft_best,
            "eps_fft_final": diag.eps_fft_final,
            "eps_fft_centered_final": diag.eps_fft_centered_final,
            "n_iterations": diag.n_iterations,
            "stop_reason": diag.stop_reason,
        })
        if diag.eps_fft_selected < best_eps:
            best_eps = diag.eps_fft_selected
            best_surr, best_diag = surr, diag
            selected_start_index = s
            selected_start_seed = start_seed
    assert best_diag is not None
    report = {
        "n_starts": n_s,
        "selected_start_index": selected_start_index,
        "selected_start_seed": selected_start_seed,
        "best_iteration": best_diag.best_iteration,
        "eps_fft_selected": best_eps,
        "eps_fft_final": best_diag.eps_fft_final,
        "best_start_eps_fft": best_eps,
        "all_starts": all_starts,
        "null_model_label": f"iaaft_multistart_{n_s}",
    }
    return best_surr, best_diag, report


def _min_circular_shift_l2_dist(x: np.ndarray, s: np.ndarray, norm_x: float) -> float:
    """Minimum normalized L2 distance between x and all circular shifts of s in O(n log n)."""
    xc = x - float(np.mean(x))
    sc = s - float(np.mean(s))
    n = len(xc)
    if n == 0 or norm_x <= 0.0:
        return float("nan")
    cc = np.fft.irfft(np.fft.rfft(xc) * np.conj(np.fft.rfft(sc)), n=n)
    energy = float(np.dot(xc, xc) + np.dot(sc, sc))
    min_sq = max(0.0, energy - 2.0 * float(np.max(cc)))
    return float(math.sqrt(min_sq) / norm_x)


def surrogate_diversity_diagnostics(
    original: np.ndarray,
    surrogates: Sequence[np.ndarray],
    max_pairs: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """v8.10.6+ Bloc B: Comptage exhaustif des doublons exacts via SHA-256, échantillonnage
    sans remplacement de paires uniques pour les quasi-doublons, et distance circulaire."""
    x = np.asarray(original, dtype=np.float64).ravel()
    norm_x = max(float(np.linalg.norm(x - np.mean(x))), 1e-18)
    arrs = [np.asarray(s, dtype=np.float64).ravel() for s in surrogates]
    n_surr = len(arrs)

    dists_to_orig = [float(np.linalg.norm(s - x) / norm_x) for s in arrs]
    circ_dists = [_min_circular_shift_l2_dist(x, s, norm_x) for s in arrs]

    hash_counts: Dict[str, int] = {}
    for s in arrs:
        h = canonical_ordered_hash(s)
        hash_counts[h] = hash_counts.get(h, 0) + 1
    n_exact_dup_pairs = sum(c * (c - 1) // 2 for c in hash_counts.values() if c > 1)
    n_exact_dup_surrogates = sum(c - 1 for c in hash_counts.values() if c > 1)

    inter_dists: List[float] = []
    n_near_dup_sampled = 0
    total_pairs = n_surr * (n_surr - 1) // 2
    n_pairs_sampled = 0
    if n_surr >= 2:
        if total_pairs <= int(max_pairs):
            pairs = [(i, j) for i in range(n_surr) for j in range(i + 1, n_surr)]
        else:
            rng_idx = np.random.default_rng(seed)
            flat_ids = rng_idx.choice(total_pairs, size=int(max_pairs), replace=False)
            pairs = []
            for fid in flat_ids:
                k = int(fid)
                i = n_surr - 2 - int(math.floor(math.sqrt(-8 * k + 4 * n_surr * (n_surr - 1) - 7) / 2.0 - 0.5))
                j = k + i + 1 - n_surr * (n_surr - 1) // 2 + (n_surr - i) * ((n_surr - i) - 1) // 2
                pairs.append((i, j))
        n_pairs_sampled = len(pairs)
        for i, j in pairs:
            d = float(np.linalg.norm(arrs[i] - arrs[j]) / norm_x)
            inter_dists.append(d)
            if 0.0 < d < 1e-6:
                n_near_dup_sampled += 1

    return {
        "n_surrogates": n_surr,
        "n_unique_hashes": len(hash_counts),
        "n_exact_duplicates": int(n_exact_dup_pairs),
        "n_exact_duplicate_surrogates": int(n_exact_dup_surrogates),
        "n_near_duplicates": int(n_near_dup_sampled),
        "total_unique_pairs": int(total_pairs),
        "n_pairs_sampled": int(n_pairs_sampled),
        "pairs_sampled_without_replacement": True,
        "mean_dist_to_original": float(np.mean(dists_to_orig)) if dists_to_orig else float("nan"),
        "min_dist_to_original": float(np.min(dists_to_orig)) if dists_to_orig else float("nan"),
        "mean_min_circshift_dist_to_orig": float(np.mean(circ_dists)) if circ_dists else float("nan"),
        "min_circshift_dist_to_orig": float(np.min(circ_dists)) if circ_dists else float("nan"),
        "mean_inter_surrogate_dist": float(np.mean(inter_dists)) if inter_dists else float("nan"),
    }


CALIBRATION_HYPOTHESIS_ROLES: Dict[str, str] = {
    "white_noise": "H0_null",
    "pink_noise": "H0_null",
    "ar1_085": "H0_null",
    "ar2_osc": "H0_null",
    "arma11": "H0_null",
    "brown_noise": "nonstationary_control",
    "structural_break": "nonstationary_control",
    "garch11": "H1_nonlinear_volatility",
    "sine_pure": "H1_harmonic",
    "quasiperiodic": "H1_harmonic",
    "multiharmonic": "H1_harmonic",
    "lorenz63": "H1_nonlinear_deterministic",
    "rossler_rk4": "H1_nonlinear_deterministic",
    "logistic_chaos": "H1_nonlinear_deterministic",
    "henon": "H1_nonlinear_deterministic",
    "constant": "edge_case",
    "all_zeros": "edge_case",
    "nan_fragmented": "edge_case",
}


def get_calibration_role(system_name: str, surrogate_mode: str = "iaaft") -> str:
    """Return hypothesis role conditioned on BOTH the generating system and the null model."""
    sn = str(system_name)
    sm = str(surrogate_mode).lower()
    if sn in ("constant", "all_zeros", "nan_fragmented"):
        return "edge_case"
    if sn in ("brown_noise", "structural_break"):
        return "nonstationary_control"
    if sn == "white_noise":
        return "H0_null"
    if sn in ("ar1_085", "ar2_osc", "arma11", "pink_noise"):
        return "H1_linear_autocorrelated" if sm == "perm" else "H0_null"
    if sn in ("sine_pure", "quasiperiodic", "multiharmonic"):
        return "H0_spectral_preserving" if sm.startswith("iaaft") else "H1_harmonic"
    if sn == "garch11":
        return "H1_nonlinear_volatility"
    if sn in ("lorenz63", "rossler_rk4", "logistic_chaos", "henon"):
        return "H1_nonlinear_deterministic"
    return CALIBRATION_HYPOTHESIS_ROLES.get(sn, "unknown")


def _generate_gaussian_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Strict stationary Gaussian 1/f linear process via complex Gaussian Fourier coefficients."""
    fr = np.fft.rfftfreq(n, d=1.0)
    scale = np.zeros_like(fr)
    scale[1:] = 1.0 / np.sqrt(fr[1:])
    re = rng.normal(0.0, 1.0, len(fr))
    im = rng.normal(0.0, 1.0, len(fr))
    im[0] = 0.0
    if n % 2 == 0:
        im[-1] = 0.0
    spec = scale * (re + 1j * im)
    pink = np.fft.irfft(spec, n=n)
    sd = float(np.std(pink))
    return (pink - float(np.mean(pink))) / max(sd, 1e-9)


def generate_calibration_library(n: int = 300, seed: int = 42) -> Dict[str, Tuple[np.ndarray, str, str]]:
    """v8.10.7 Bloc C: Bibliothèque multi-familles (pink_noise gaussien complexe linéaire)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    lib: Dict[str, Tuple[np.ndarray, str, str]] = {}
    lib["white_noise"] = (rng.normal(0, 1, n), "noise", "stationary_iid")
    lib["pink_noise"] = (_generate_gaussian_pink_noise(n, rng), "noise", "stationary_gaussian_1f")
    lib["brown_noise"] = (np.cumsum(rng.normal(0, 1, n)) / math.sqrt(n), "noise", "nonstationary")

    bm = _generate_benchmark_systems(n, seed=seed)
    lib["ar1_085"] = (bm["ar1_085"][0], "linear", "stationary_ar1")

    tot = n + 300
    ar2 = np.zeros(tot, dtype=np.float64)
    for i in range(2, tot):
        ar2[i] = 1.2 * ar2[i - 1] - 0.5 * ar2[i - 2] + rng.normal(0.0, 0.3)
    lib["ar2_osc"] = (ar2[300:], "linear", "stationary_ar2")

    eps_arma = rng.normal(0.0, 1.0, tot)
    arma = np.zeros(tot, dtype=np.float64)
    for i in range(1, tot):
        arma[i] = 0.7 * arma[i - 1] + eps_arma[i] + 0.4 * eps_arma[i - 1]
    lib["arma11"] = (arma[300:], "linear", "stationary_arma11")

    lib["garch11"] = (bm["garch11"][0], "nonlinear_stochastic", "volatility_clustering")
    lib["sine_pure"] = (np.sin(2 * np.pi * t / 50.0), "harmonic", "periodic_deterministic")
    lib["quasiperiodic"] = (np.sin(2 * np.pi * t / 31.0) + 0.7 * np.sin(2 * np.pi * t / (31.0 * PHI)), "harmonic", "quasiperiodic_incommensurate")
    lib["multiharmonic"] = (np.sin(2 * np.pi * t / 40.0) + 0.5 * np.sin(4 * np.pi * t / 40.0) + 0.25 * np.cos(6 * np.pi * t / 40.0), "harmonic", "multiharmonic")
    lib["lorenz63"] = (bm["lorenz63"][0], "chaos_continuous", "strange_attractor_3d")
    lib["rossler_rk4"] = (_rk4_rossler(n, seed=seed), "chaos_continuous", "strange_attractor_3d")
    lib["logistic_chaos"] = (bm["logistic_chaos"][0], "chaos_discrete", "fully_chaotic")

    xh, yh = 0.1 + float(rng.normal(0, 0.01)), 0.1
    for _ in range(100):
        xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
    hen = np.zeros(n, dtype=np.float64)
    for i in range(n):
        xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
        hen[i] = xh
    lib["henon"] = ((hen - np.mean(hen)) / max(float(np.std(hen)), 1e-9), "chaos_discrete", "henon_map")

    sb_sig = np.where(t < n // 2, 0.0, 2.5) + rng.normal(0.0, 0.5, n)
    lib["structural_break"] = (sb_sig, "nonstationary", "level_shift_step")
    lib["constant"] = (np.ones(n) * 5.0, "edge_case", "degenerate_constant")
    lib["all_zeros"] = (np.zeros(n), "edge_case", "degenerate_zero")
    nan_sig = rng.normal(0.0, 1.0, n)
    nan_sig[::15] = np.nan
    lib["nan_fragmented"] = (nan_sig, "edge_case", "missing_values_fragmented")
    return lib


def _generate_calibration_signal(system_name: str, n_points: int, trial_seed: int) -> np.ndarray:
    """Deterministic single-system generator for calibration trials (fast, no unrelated RNG draws)."""
    rg = np.random.default_rng(trial_seed)
    if system_name == "white_noise":
        return rg.normal(0.0, 1.0, n_points)
    if system_name == "ar1_085":
        tot = n_points + 200
        a_arr = np.zeros(tot, dtype=np.float64)
        for i in range(1, tot):
            a_arr[i] = 0.85 * a_arr[i - 1] + rg.normal(0.0, 0.4)
        return a_arr[200:]
    if system_name == "ar2_osc":
        tot = n_points + 300
        a_arr = np.zeros(tot, dtype=np.float64)
        for i in range(2, tot):
            a_arr[i] = 1.2 * a_arr[i - 1] - 0.5 * a_arr[i - 2] + rg.normal(0.0, 0.3)
        return a_arr[300:]
    if system_name == "arma11":
        tot = n_points + 300
        eps = rg.normal(0.0, 1.0, tot)
        a_arr = np.zeros(tot, dtype=np.float64)
        for i in range(1, tot):
            a_arr[i] = 0.7 * a_arr[i - 1] + eps[i] + 0.4 * eps[i - 1]
        return a_arr[300:]
    if system_name == "pink_noise":
        return _generate_gaussian_pink_noise(n_points, rg)
    lib = generate_calibration_library(n=n_points, seed=trial_seed)
    if system_name in lib:
        return lib[system_name][0]
    raise ValueError(f"Unknown calibration system: {system_name}")


def _calibration_trial_provenance(
    system_name: str,
    trial_id: int,
    n_points: int,
    n_surrogates: int,
    tau_strategy: str,
    surrogate_mode: str,
    master_seed: int,
    store_null_distributions: bool = False,
) -> str:
    sys_id = _stable_system_id(system_name)
    payload = (
        f"{VERSION}|{_code_sha256()}|{_env_fingerprint()}|{system_name}|{sys_id}|"
        f"{trial_id}|{n_points}|{n_surrogates}|{tau_strategy}|{surrogate_mode}|"
        f"{master_seed}|{int(store_null_distributions)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


CHECKPOINT_REUSE_STATUSES = frozenset({"ok", "not_applicable", "insufficient_data", "invalid_maxt"})
CHECKPOINT_RETRY_STATUSES = frozenset({"error", "numerical_error", "execution_error", "interrupted"})


def _run_maxt_calibration_trial(task: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable worker executing a single independent MaxT calibration trial."""
    _limit_blas_threads(1)
    t0 = time.perf_counter()
    sn = str(task["system"])
    sys_id = _stable_system_id(sn)
    trial_id = int(task["trial_id"])
    master_seed = int(task["master_seed"])
    n_points = int(task["n_points"])
    n_surrogates = int(task["n_surrogates"])
    tau_strategy = str(task["tau_strategy"])
    surrogate_mode = str(task["surrogate_mode"])
    prov_hash = str(task["provenance_hash"])
    store_nulls = bool(task.get("store_null_distributions", False))
    alpha_levels = [float(a) for a in task.get("alpha_levels", (0.01, 0.03, 0.05))]
    prev_attempts = list(task.get("attempt_history", []))

    ss_trial = np.random.SeedSequence([master_seed, sys_id, trial_id, 0])
    ss_iaaft = np.random.SeedSequence([master_seed, sys_id, trial_id, 1])
    trial_seed = int(ss_trial.generate_state(1)[0])
    iaaft_seed = int(ss_iaaft.generate_state(1)[0])

    rec: Dict[str, Any] = {
        "system": sn,
        "system_id": sys_id,
        "hypothesis_role": get_calibration_role(sn, surrogate_mode),
        "trial_id": trial_id,
        "trial_seed": trial_seed,
        "iaaft_seed": iaaft_seed,
        "n_points": n_points,
        "n_surrogates_requested": n_surrogates,
        "tau_strategy": tau_strategy,
        "tau_used": 1,
        "surrogate_mode": surrogate_mode,
        "provenance_hash": prov_hash,
        "status": "execution_error",
        "error": None,
        "p_maxT_global": None,
        "p_min_effective": None,
        "alpha_admissibility": {},
        "p_maxT_by_agent": {},
        "p_vs_null_raw": {},
        "p_vs_null_sym": {},
        "M_observed": None,
        "M_null_95": None,
        "driver_agent": None,
        "agents_tested": 0,
        "n_surrogates_common": 0,
        "common_surrogate_indices": [],
        "surrogate_retention_ratio": 0.0,
        "agent_values": {},
        "agent_statuses": {},
        "attempt_number": len(prev_attempts) + 1,
        "attempt_history": prev_attempts,
        "elapsed_seconds": 0.0,
    }
    try:
        sig = _generate_calibration_signal(sn, n_points, trial_seed)
        orch = MultiAgentOrchestrator(max_workers=1)
        hv = orch.analyze(
            sig,
            n_surrogates=n_surrogates,
            surrogate_mode=surrogate_mode,
            seed=iaaft_seed,
            tau_strategy=tau_strategy,
        )
        maxt_detail = compute_maxT_global_pvalue(
            hv.results,
            orch.agents,
            n_surrogates_requested=n_surrogates,
            n_surrogates_generated=n_surrogates,
            alpha=min(alpha_levels) if alpha_levels else 0.03,
        )
        p_m = hv.p_maxT_global
        n_common = int(maxt_detail.get("n_surrogates_common", maxt_detail.get("n_surrogates_used", 0)))
        p_min_eff = (1.0 / float(n_common + 1)) if n_common > 0 else None
        rec["tau_used"] = int(hv.tau_used)
        rec["p_maxT_global"] = float(p_m) if (p_m is not None and math.isfinite(p_m)) else None
        rec["p_min_effective"] = p_min_eff
        rec["alpha_admissibility"] = {
            str(af): bool(p_min_eff is not None and p_min_eff <= af + 1e-12)
            for af in alpha_levels
        }
        rec["p_maxT_by_agent"] = hv.p_maxT_by_agent or {}
        rec["p_vs_null_raw"] = {
            nm: (float(r.p_vs_null) if (r.p_vs_null is not None and math.isfinite(r.p_vs_null)) else None)
            for nm, r in hv.results.items()
        }
        rec["p_vs_null_sym"] = {
            nm: (float(r.p_vs_null_sym) if (r.p_vs_null_sym is not None and math.isfinite(r.p_vs_null_sym)) else None)
            for nm, r in hv.results.items()
        }
        rec["M_observed"] = hv.M_maxT_obs
        rec["M_null_95"] = hv.M_maxT_null95
        rec["driver_agent"] = hv.maxT_driver_agent
        rec["agents_tested"] = int(maxt_detail.get("agents_tested", 0))
        rec["n_surrogates_common"] = n_common
        rec["common_surrogate_indices"] = list(maxt_detail.get("common_surrogate_indices", []))
        rec["surrogate_retention_ratio"] = float(maxt_detail.get("surrogate_retention_ratio", 0.0))
        rec["agent_values"] = {
            nm: (float(r.value) if math.isfinite(r.value) else None)
            for nm, r in hv.results.items()
        }
        rec["agent_statuses"] = {nm: r.status for nm, r in hv.results.items()}
        if store_nulls:
            rec["null_distributions"] = {
                nm: list(r.surrogate_values) if r.surrogate_values is not None else []
                for nm, r in hv.results.items()
            }
        rec["status"] = "ok" if rec["p_maxT_global"] is not None else "invalid_maxt"
    except Exception as exc:
        rec["status"] = "execution_error"
        rec["error"] = str(exc)
    rec["elapsed_seconds"] = float(time.perf_counter() - t0)
    return rec


def validate_maxT_calibration(
    n_seeds: int = 200,
    n_surrogates: int = 199,
    alpha_levels: Sequence[float] = (0.01, 0.03, 0.05),
    n_points: int = 300,
    seed: int = 42,
    systems: Sequence[str] = ("white_noise", "ar1_085"),
    n_workers: int = 1,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    tau_strategy: str = "fixed",
    surrogate_mode: str = "iaaft",
    store_null_distributions: bool = False,
    profile: str = "fast_exploration",
    retry_failed_checkpoints: bool = True,
) -> Dict[str, Any]:
    """v8.11.0: Calibration confirmatoire déterministe de MaxT avec profils explicites
    (fast_exploration vs full_scientific), métriques simultanées R_conditional/R_global/R_failure,
    admissibilité par alpha découplée, et reprise par statut préservant attempt_history."""
    if profile not in ("fast_exploration", "full_scientific"):
        raise ValueError(f"Unknown conservation profile: {profile}")
    store_nulls_eff = bool(store_null_distributions or (profile == "full_scientific"))
    sys_tuple = tuple(systems)
    alpha_tuple = tuple(float(a) for a in alpha_levels)
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_path is not None:
        ckpt_path.mkdir(parents=True, exist_ok=True)

    tasks_to_run: List[Dict[str, Any]] = []
    loaded_trials: Dict[Tuple[str, int], Dict[str, Any]] = {}
    n_resumed = 0
    n_retried = 0

    for sn in sys_tuple:
        for tr in range(int(n_seeds)):
            prov = _calibration_trial_provenance(
                sn,
                tr,
                int(n_points),
                int(n_surrogates),
                tau_strategy,
                surrogate_mode,
                int(seed),
                store_null_distributions=store_nulls_eff,
            )
            prev_attempts: List[Dict[str, Any]] = []
            if ckpt_path is not None:
                f_ckpt = ckpt_path / f"{sn}__trial_{tr:05d}.json"
                if f_ckpt.exists():
                    try:
                        saved = json.loads(f_ckpt.read_text(encoding="utf-8"))
                        if saved.get("provenance_hash") == prov:
                            st_saved = str(saved.get("status", "execution_error"))
                            if st_saved in CHECKPOINT_REUSE_STATUSES or not retry_failed_checkpoints:
                                loaded_trials[(sn, tr)] = saved
                                n_resumed += 1
                                continue
                            if st_saved in CHECKPOINT_RETRY_STATUSES:
                                prev_attempts = list(saved.get("attempt_history", []))
                                prev_attempts.append({
                                    "attempt_number": int(saved.get("attempt_number", len(prev_attempts) + 1)),
                                    "status": st_saved,
                                    "error": saved.get("error"),
                                    "elapsed_seconds": saved.get("elapsed_seconds"),
                                })
                                n_retried += 1
                    except Exception:
                        pass
            tasks_to_run.append({
                "system": sn,
                "trial_id": tr,
                "master_seed": int(seed),
                "n_points": int(n_points),
                "n_surrogates": int(n_surrogates),
                "tau_strategy": tau_strategy,
                "surrogate_mode": surrogate_mode,
                "provenance_hash": prov,
                "store_null_distributions": store_nulls_eff,
                "alpha_levels": alpha_tuple,
                "attempt_history": prev_attempts,
            })

    def _save_trial(rec: Dict[str, Any]) -> None:
        if ckpt_path is None:
            return
        target_f = ckpt_path / f"{rec['system']}__trial_{int(rec['trial_id']):05d}.json"
        tmp_f = ckpt_path / f".{rec['system']}__trial_{int(rec['trial_id']):05d}.{_os.getpid()}.tmp"
        tmp_f.write_text(json.dumps(_strict_json(rec), ensure_ascii=False, allow_nan=False), encoding="utf-8")
        _os.replace(tmp_f, target_f)

    workers_eff = max(1, int(n_workers))
    if workers_eff > 1 and len(tasks_to_run) > 1:
        _limit_blas_threads(1)
        with _ProcessPoolExecutor(max_workers=workers_eff) as pool:
            futures = [pool.submit(_run_maxt_calibration_trial, t) for t in tasks_to_run]
            for fut in _as_completed(futures):
                rec = fut.result()
                _save_trial(rec)
                loaded_trials[(rec["system"], int(rec["trial_id"]))] = rec
    else:
        for task in tasks_to_run:
            rec = _run_maxt_calibration_trial(task)
            _save_trial(rec)
            loaded_trials[(rec["system"], int(rec["trial_id"]))] = rec

    all_trials: List[Dict[str, Any]] = [
        loaded_trials[(sn, tr)] for sn in sys_tuple for tr in range(int(n_seeds))
    ]

    summary: Dict[str, Any] = {}
    for sn in sys_tuple:
        sys_trials = [t for t in all_trials if t["system"] == sn]
        valid_trials = [
            t for t in sys_trials
            if t.get("status") == "ok" and t.get("p_maxT_global") is not None and math.isfinite(float(t["p_maxT_global"]))
        ]
        valid_p = [float(t["p_maxT_global"]) for t in valid_trials]
        n_req = len(sys_trials)
        nv = len(valid_p)
        n_fail = n_req - nv
        fail_rate = float(n_fail / max(n_req, 1))
        summary[sn] = {}
        for af in alpha_tuple:
            adm_trials = [
                t for t in valid_trials
                if (t.get("p_min_effective") is not None and float(t["p_min_effective"]) <= af + 1e-12)
            ]
            n_adm = len(adm_trials)
            def _wci(k_cnt: int, n_cnt: int) -> Tuple[float, float]:
                if n_cnt <= 0:
                    return float("nan"), float("nan")
                p_hat = float(k_cnt / n_cnt)
                z = 1.96
                den = 1.0 + z * z / n_cnt
                ctr = (p_hat + z * z / (2.0 * n_cnt)) / den
                hlf = z * math.sqrt((p_hat * (1.0 - p_hat) + z * z / (4.0 * n_cnt)) / n_cnt) / den
                return max(0.0, ctr - hlf), min(1.0, ctr + hlf)

            w_fail = _wci(n_fail, n_req)
            if nv > 0:
                n_rej = int(sum(1 for p in valid_p if p <= af))
                n_rej_adm = int(sum(1 for t in adm_trials if float(t["p_maxT_global"]) <= af))
                r_cond = float(n_rej / nv)
                r_adm = float(n_rej_adm / n_adm) if n_adm > 0 else float("nan")
                r_glob = float(n_rej / max(n_req, 1))
                w_cond = _wci(n_rej, nv)
                w_adm = _wci(n_rej_adm, n_adm)
                w_glob = _wci(n_rej, n_req)
                summary[sn][af] = {
                    "n_seeds_requested": n_req,
                    "n_seeds_valid": nv,
                    "n_seeds_failed": n_fail,
                    "n_alpha_admissible": n_adm,
                    "alpha_admissible_fraction": float(n_adm / nv),
                    "n_rejected": n_rej,
                    "n_rejected_admissible": n_rej_adm,
                    "empirical_rejection_rate": r_cond,
                    "R_conditional": r_cond,
                    "R_admissible": r_adm,
                    "R_global": r_glob,
                    "R_failure": fail_rate,
                    "protocol_failure_rate": fail_rate,
                    "nominal_alpha": af,
                    "wilson_95_lower": w_cond[0],
                    "wilson_95_upper": w_cond[1],
                    "wilson_95_R_conditional": [w_cond[0], w_cond[1]],
                    "wilson_95_R_admissible": [w_adm[0], w_adm[1]],
                    "wilson_95_R_global": [w_glob[0], w_glob[1]],
                    "wilson_95_R_failure": [w_fail[0], w_fail[1]],
                }
            else:
                summary[sn][af] = {
                    "n_seeds_requested": n_req,
                    "n_seeds_valid": 0,
                    "n_seeds_failed": n_fail,
                    "n_alpha_admissible": 0,
                    "alpha_admissible_fraction": 0.0,
                    "n_rejected": 0,
                    "n_rejected_admissible": 0,
                    "empirical_rejection_rate": float("nan"),
                    "R_conditional": float("nan"),
                    "R_admissible": float("nan"),
                    "R_global": 0.0,
                    "R_failure": fail_rate,
                    "protocol_failure_rate": fail_rate,
                    "nominal_alpha": af,
                    "wilson_95_lower": float("nan"),
                    "wilson_95_upper": float("nan"),
                    "wilson_95_R_conditional": [float("nan"), float("nan")],
                    "wilson_95_R_admissible": [float("nan"), float("nan")],
                    "wilson_95_R_global": [0.0, _wci(0, n_req)[1]],
                    "wilson_95_R_failure": [w_fail[0], w_fail[1]],
                }

    return {
        "version": VERSION,
        "profile": profile,
        "store_null_distributions": store_nulls_eff,
        "code_sha256": _code_sha256(),
        "env_fingerprint": _env_fingerprint(),
        "n_seeds_requested": int(n_seeds),
        "n_surrogates": int(n_surrogates),
        "n_points": int(n_points),
        "n_workers": workers_eff,
        "n_resumed_from_checkpoint": int(n_resumed),
        "n_retried_from_checkpoint": int(n_retried),
        "tau_strategy": tau_strategy,
        "surrogate_mode": surrogate_mode,
        "systems": list(sys_tuple),
        "summary": summary,
        "trials": all_trials,
    }


def export_calibration_parquet(cal_result: Dict[str, Any], output_dir: Union[str, Path]) -> Dict[str, Any]:
    """v8.11.0: Exporte la calibration MaxT en schéma Parquet P2 (incluant calibration_agent_observations
    et surrogate_results en profil full_scientific), avec repli CSV propre si pyarrow est absent."""
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    engine = _parquet_engine_available()
    ext = "parquet" if engine is not None else "csv"
    paths: Dict[str, Any] = {
        "status": "ok" if engine is not None else "parquet_engine_unavailable",
        "parquet_engine": engine,
        "format": ext,
    }

    manifest = {
        "version": cal_result.get("version", VERSION),
        "profile": cal_result.get("profile", "fast_exploration"),
        "code_sha256": cal_result.get("code_sha256", _code_sha256()),
        "env_fingerprint": cal_result.get("env_fingerprint", _env_fingerprint()),
        "n_seeds_requested": cal_result.get("n_seeds_requested"),
        "n_surrogates": cal_result.get("n_surrogates"),
        "n_points": cal_result.get("n_points"),
        "n_workers": cal_result.get("n_workers"),
        "tau_strategy": cal_result.get("tau_strategy"),
        "surrogate_mode": cal_result.get("surrogate_mode"),
        "systems": cal_result.get("systems"),
        "parquet_engine": engine,
    }
    p_man = outdir / "manifest.json"
    p_man.write_text(json.dumps(_strict_json(manifest), indent=2, allow_nan=False), encoding="utf-8")
    paths["manifest"] = p_man

    def _write_df(df_out: pd.DataFrame, stem: str) -> Path:
        p = outdir / f"{stem}.{ext}"
        if engine is not None:
            df_out.to_parquet(p, index=False, engine=engine)
        else:
            df_out.to_csv(p, index=False)
        return p

    trials = cal_result.get("trials", [])
    if trials:
        flat_rows = []
        long_rows = []
        surr_rows = []
        for t in trials:
            flat_rows.append({
                "system": t.get("system"),
                "system_id": t.get("system_id"),
                "hypothesis_role": t.get("hypothesis_role"),
                "trial_id": t.get("trial_id"),
                "trial_seed": t.get("trial_seed"),
                "iaaft_seed": t.get("iaaft_seed"),
                "n_points": t.get("n_points"),
                "tau_used": t.get("tau_used"),
                "status": t.get("status"),
                "attempt_number": t.get("attempt_number", 1),
                "p_maxT_global": t.get("p_maxT_global"),
                "p_min_effective": t.get("p_min_effective"),
                "M_observed": t.get("M_observed"),
                "M_null_95": t.get("M_null_95"),
                "driver_agent": t.get("driver_agent"),
                "agents_tested": t.get("agents_tested"),
                "n_surrogates_requested": t.get("n_surrogates_requested"),
                "n_surrogates_common": t.get("n_surrogates_common"),
                "surrogate_retention_ratio": t.get("surrogate_retention_ratio"),
                "elapsed_seconds": t.get("elapsed_seconds"),
                "provenance_hash": t.get("provenance_hash"),
            })
            vals_d = t.get("agent_values", {}) or {}
            st_d = t.get("agent_statuses", {}) or {}
            p_raw_d = t.get("p_vs_null_raw", {}) or {}
            p_sym_d = t.get("p_vs_null_sym", {}) or {}
            p_maxt_d = t.get("p_maxT_by_agent", {}) or {}
            for an in sorted(vals_d.keys()):
                long_rows.append({
                    "system": t.get("system"),
                    "hypothesis_role": t.get("hypothesis_role"),
                    "trial_id": t.get("trial_id"),
                    "trial_seed": t.get("trial_seed"),
                    "tau_used": t.get("tau_used"),
                    "agent": an,
                    "value": vals_d.get(an),
                    "status": st_d.get(an),
                    "p_vs_null_raw": p_raw_d.get(an),
                    "p_vs_null_sym": p_sym_d.get(an),
                    "p_maxT_by_agent": p_maxt_d.get(an),
                })
            nulls_d = t.get("null_distributions")
            if isinstance(nulls_d, dict):
                for an, s_vals in nulls_d.items():
                    for s_idx, sv in enumerate(s_vals):
                        surr_rows.append({
                            "system": t.get("system"),
                            "trial_id": t.get("trial_id"),
                            "agent": an,
                            "surrogate_idx": s_idx,
                            "value": sv,
                        })
        paths["calibration_trials"] = _write_df(pd.DataFrame(flat_rows), "calibration_trials")
        if long_rows:
            paths["calibration_agent_observations"] = _write_df(pd.DataFrame(long_rows), "calibration_agent_observations")
        if surr_rows:
            paths["surrogate_results"] = _write_df(pd.DataFrame(surr_rows), "surrogate_results")

    summ_rows = []
    for sn, lvls in cal_result.get("summary", {}).items():
        for af, info in lvls.items():
            summ_rows.append({"system": sn, "alpha": float(af), **info})
    if summ_rows:
        paths["calibration_summary"] = _write_df(pd.DataFrame(summ_rows), "calibration_summary")

    return paths


def falsify_multidimensional_interactions(
    series: np.ndarray,
    split_idx: Optional[int] = None,
    n_surrogates: int = 39,
    seed: int = 42,
    tau_strategy: str = "fixed",
    series_original: Optional[np.ndarray] = None,
    tau_mode: str = "fixed_from_raw",
    cache: Optional[DeterministicAnalysisCache] = None,
) -> Dict[str, Any]:
    """v8.10.7 Bloc F: Deltas par estimateur (delta_z, delta_m, delta_c, et contrastes d'ordre
    strictement séparés : delta_o_control_sorted_minus_original vs delta_o_value_sorted_minus_analyzed)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)

    def _run_cached(arr: np.ndarray, *, order_id: str, norm_id: str, tau_override: Optional[int]) -> HolographicVector:
        if cache is None:
            return orch.analyze(arr, n_surrogates=0, tau_strategy=tau_strategy, tau=tau_override)
        key = cache.make_key(
            arr,
            tau_strategy=tau_strategy,
            tau=tau_override,
            order_id=order_id,
            normalization_id=norm_id,
            null_model_id="none",
            n_surrogates=0,
            seed=seed,
        )
        return cache.get_or_compute(
            key,
            lambda: orch.analyze(arr, n_surrogates=0, tau_strategy=tau_strategy, tau=tau_override),
        )

    hv_raw = _run_cached(x, order_id="analyzed", norm_id="raw", tau_override=None)
    tau_fixed: Optional[int] = hv_raw.tau_used if tau_mode == "fixed_from_raw" else None

    zc = zscore_by_cohort(x, split_idx=split_idx)
    hv_z = _run_cached(zc["z"], order_id="analyzed", norm_id="zscore", tau_override=tau_fixed)

    # Order contrasts kept strictly distinct (never conflate amplitude sorting with control sorting)
    hv_orig: Optional[HolographicVector] = None
    if series_original is not None:
        x_orig = np.asarray(series_original, dtype=np.float64).ravel()
        hv_orig = _run_cached(x_orig, order_id="original_order", norm_id="raw", tau_override=tau_fixed)
    x_val_sorted = np.sort(x)
    hv_val_sorted = _run_cached(x_val_sorted, order_id="target_value_sorted_order", norm_id="raw", tau_override=tau_fixed)

    hv_pre: Optional[HolographicVector] = None
    hv_post: Optional[HolographicVector] = None
    if split_idx is not None and 20 <= int(split_idx) <= n - 20:
        si = int(split_idx)
        hv_pre = _run_cached(x[:si], order_id="pre_cohort", norm_id="raw", tau_override=tau_fixed)
        hv_post = _run_cached(x[si:], order_id="post_cohort", norm_id="raw", tau_override=tau_fixed)

    rng = np.random.default_rng(seed)
    surr_ctxs = [
        SharedSignalContext(generate_surrogate(x, mode="iaaft", rng=rng), default_tau=hv_raw.tau_used)
        for _ in range(n_surrogates)
    ]
    surr_vals: Dict[str, List[float]] = {nm: [] for nm in orch.agents}
    for sctx in surr_ctxs:
        for nm, ag in orch.agents.items():
            r = ag.run(sctx)
            if r.status in ("ok", "out_of_expected_range") and math.isfinite(r.value):
                surr_vals[nm].append(r.value)

    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    for nm in orch.agents:
        d_entry: Dict[str, Optional[float]] = {}
        v_raw = hv_raw.results[nm].value
        v_z = hv_z.results[nm].value
        v_vsrt = hv_val_sorted.results[nm].value
        d_entry["delta_z_raw_vs_zscore"] = float(v_z - v_raw) if (math.isfinite(v_raw) and math.isfinite(v_z)) else None
        d_entry["delta_o_value_sorted_minus_analyzed"] = float(v_vsrt - v_raw) if (math.isfinite(v_vsrt) and math.isfinite(v_raw)) else None
        if hv_orig is not None:
            v_orig = hv_orig.results[nm].value
            d_ctrl_o = float(v_raw - v_orig) if (math.isfinite(v_raw) and math.isfinite(v_orig)) else None
        else:
            d_ctrl_o = None
        d_entry["delta_o_control_sorted_minus_original"] = d_ctrl_o
        d_entry["delta_o_sorted_minus_original"] = d_ctrl_o
        sv = surr_vals.get(nm, [])
        d_entry["delta_m_obs_vs_null_median"] = float(v_raw - float(np.median(sv))) if (sv and math.isfinite(v_raw)) else None
        if hv_pre is not None and hv_post is not None:
            vp = hv_pre.results[nm].value
            vq = hv_post.results[nm].value
            d_entry["delta_c_post_minus_pre"] = float(vq - vp) if (math.isfinite(vp) and math.isfinite(vq)) else None
        else:
            d_entry["delta_c_post_minus_pre"] = None
        deltas[nm] = d_entry

    return {
        "status": "ok",
        "n_points": n,
        "tau_mode": tau_mode,
        "order_contrast_mode": "control_sorted_vs_original_and_value_sorted" if series_original is not None else "value_sorted_only",
        "tau_used_by_view": {
            "analyzed": hv_raw.tau_used,
            "zscore": hv_z.tau_used,
            "original_order": hv_orig.tau_used if hv_orig is not None else None,
            "target_value_sorted_order": hv_val_sorted.tau_used,
            "pre": hv_pre.tau_used if hv_pre is not None else None,
            "post": hv_post.tau_used if hv_post is not None else None,
        },
        "cache_stats": cache.stats() if cache is not None else None,
        "per_agent_deltas": deltas,
    }


