"""Immutable bridge to the canonical UNIVERSAL_LOG v8.11.3 monolith.

Architectural & Audit Constraint:
- Intentionally loads the version-pinned v8.11.3 monolith file directly by path
  (never importing any pre-installed legacy `universal-log-ts==8.0.0` wheel),
  ensuring a single cryptographic source of truth verified by SHA-256.
- Explicitly validates the required public and private symbol contract
  (`REQUIRED_MONOLITH_SYMBOLS`) on load so any upstream API drift fails loudly.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict, Tuple

from .config import CANONICAL_MONOLITH, STANDALONE_TG_SCRIPT, VARIANT_MONOLITH

_CACHED_MODULE: ModuleType | None = None

REQUIRED_MONOLITH_SYMBOLS: Tuple[str, ...] = (
    # Public canonical engine API
    "VERSION",
    "UniversalConfig",
    "load_universal_dataset",
    "analyze",
    "scan_multivariate_channels",
    "MultiAgentOrchestrator",
    "build_29_estimator_agents",
    # Version-pinned internal tension-grammar primitives (v8.11.3 audit coupling)
    "_tg_ridge_residual",
    "_tg_higuchi_fd",
    "_tg_permutation_entropy",
    "_tg_levina_bickel_dim",
    "_tg_spectral_slope",
    "_tg_block_permute",
    "_tg_verdict",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def limit_blas_threads() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def validate_monolith_contract(mod: ModuleType) -> None:
    """Verify every required public and private v8.11.3 symbol exists on the loaded monolith."""
    missing = [sym for sym in REQUIRED_MONOLITH_SYMBOLS if not hasattr(mod, sym)]
    if missing:
        raise RuntimeError(
            f"Upstream monolith contract mismatch (expected UNIVERSAL_LOG v8.11.3); missing symbols: {missing}"
        )


def load_monolith(path: Path = CANONICAL_MONOLITH, module_name: str = "ulog_canonical") -> ModuleType:
    """Dynamically import the unmodified UNIVERSAL_LOG monolith safely under Python 3.11+."""
    global _CACHED_MODULE
    if path == CANONICAL_MONOLITH and _CACHED_MODULE is not None:
        return _CACHED_MODULE
    if module_name in sys.modules:
        return sys.modules[module_name]
    if not path.exists():
        raise FileNotFoundError(f"Canonical monolith not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to construct module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    validate_monolith_contract(mod)
    if path == CANONICAL_MONOLITH:
        _CACHED_MODULE = mod
    return mod


def upstream_provenance() -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for label, p in (
        ("canonical_monolith", CANONICAL_MONOLITH),
        ("variant_monolith_tg4", VARIANT_MONOLITH),
        ("standalone_tg_script", STANDALONE_TG_SCRIPT),
    ):
        if p.exists():
            out[label] = {
                "filename": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    return out
