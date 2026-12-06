from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union
import hashlib
import json
import math
import numpy as np
import pandas as pd

# --- internal package imports ---
from .config import VERSION
from .agents import HolographicVector, MultiAgentOrchestrator
from .pipeline import _strict_json
from .convergence import _parquet_engine_available, apply_four_noise_tests_per_estimator, monte_carlo_29_agents_integral, zscore_by_cohort
from .calibration import _code_sha256, _env_fingerprint, canonical_ordered_hash
# --- end internal package imports ---


HOLOGRAPHIC_DIMENSIONS: Tuple[str, ...] = (
    "j_agent",
    "tau",
    "c_cohort",
    "a_control",
    "f_target",
    "r_realization",
    "m_null_model",
    "o_order",
    "z_norm",
    "w_window",
)


@dataclass
class HolographicCell:
    """Single sparse cell of H_{j,tau,c,a,f,r,m,o,z,w}. Uncomputed cells are absent, never zero."""

    j_agent: str
    tau: str
    c_cohort: str
    a_control: str
    f_target: str
    r_realization: str
    m_null_model: str
    o_order: str
    z_norm: str
    w_window: str
    value: Optional[float]
    status: str
    provenance_hash: str
    effective_params: Dict[str, Any] = field(default_factory=dict)

    def key(self) -> Tuple[str, ...]:
        return (
            self.j_agent,
            self.tau,
            self.c_cohort,
            self.a_control,
            self.f_target,
            self.r_realization,
            self.m_null_model,
            self.o_order,
            self.z_norm,
            self.w_window,
        )

    def to_flat_dict(self) -> Dict[str, Any]:
        return {
            "j_agent": self.j_agent,
            "tau": self.tau,
            "c_cohort": self.c_cohort,
            "a_control": self.a_control,
            "f_target": self.f_target,
            "r_realization": self.r_realization,
            "m_null_model": self.m_null_model,
            "o_order": self.o_order,
            "z_norm": self.z_norm,
            "w_window": self.w_window,
            "value": self.value,
            "status": self.status,
            "provenance_hash": self.provenance_hash,
            "series_hash": self.effective_params.get("series_hash"),
            "seed": self.effective_params.get("seed"),
            "tau_used": self.effective_params.get("tau_used"),
            "n_points": self.effective_params.get("n_points"),
            "p_vs_null": self.effective_params.get("p_vs_null"),
            "p_vs_null_sym": self.effective_params.get("p_vs_null_sym"),
            "p_maxT_by_agent": self.effective_params.get("p_maxT_by_agent"),
        }


class SparseHolographicTensor:
    """Sparse 10-dimensional holographic tensor H_{j,tau,c,a,f,r,m,o,z,w} (v8.11.1).

    - Uncomputed combinations are absent (never materialized as 0.0).
    - Silent cell overwrite is forbidden by default (`allow_overwrite=False` raises ValueError);
      when `allow_overwrite=True`, prior cells are archived in `_cell_history`.
    - Projections via `slice_matrix()` enforce strict uniqueness (never silently collapse via aggfunc='first').
    """

    def __init__(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._cells: Dict[Tuple[str, ...], HolographicCell] = {}
        self._cell_history: Dict[Tuple[str, ...], List[HolographicCell]] = {}
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.metadata.setdefault("version", VERSION)
        self.metadata.setdefault("code_sha256", _code_sha256())
        self.metadata.setdefault("env_fingerprint", _env_fingerprint())

    def set_cell(self, cell: HolographicCell, *, allow_overwrite: bool = False) -> None:
        k = cell.key()
        if k in self._cells:
            if not allow_overwrite:
                raise ValueError(
                    f"Silent overwrite forbidden for holographic cell {k}; "
                    "pass allow_overwrite=True to record a new attempt in cell_history."
                )
            self._cell_history.setdefault(k, []).append(self._cells[k])
        self._cells[k] = cell

    def get_cell(self, key: Tuple[str, ...]) -> Optional[HolographicCell]:
        return self._cells.get(key)

    def has_cell(self, key: Tuple[str, ...]) -> bool:
        return key in self._cells

    def cell_history(self, key: Tuple[str, ...]) -> List[HolographicCell]:
        return list(self._cell_history.get(key, []))

    @property
    def n_overwrites(self) -> int:
        return sum(len(v) for v in self._cell_history.values())

    @property
    def n_cells(self) -> int:
        return len(self._cells)

    def dimension_cardinalities(self) -> Dict[str, int]:
        sets = [set() for _ in HOLOGRAPHIC_DIMENSIONS]
        for k in self._cells.keys():
            for idx, v in enumerate(k):
                sets[idx].add(v)
        return {dim: len(sets[i]) for i, dim in enumerate(HOLOGRAPHIC_DIMENSIONS)}

    def theoretical_cartesian_cardinality(self) -> int:
        cards = self.dimension_cardinalities()
        if not self._cells:
            return 0
        prod = 1
        for c in cards.values():
            prod *= max(1, c)
        return int(prod)

    def sparsity_ratio(self) -> float:
        tot = self.theoretical_cartesian_cardinality()
        if tot == 0:
            return 1.0
        return float(1.0 - len(self._cells) / float(tot))

    def ingest_holographic_vector(
        self,
        hv: HolographicVector,
        *,
        c_cohort: str = "full",
        a_control: str = "__index__",
        f_target: str = "target",
        r_realization: str = "observed",
        m_null_model: str = "none",
        o_order: str = "analyzed",
        z_norm: str = "raw",
        w_window: str = "full",
        series_hash: str = "",
        seed: Optional[int] = None,
        provenance_hash: str = "",
        include_surrogates: bool = False,
        allow_overwrite: bool = False,
    ) -> int:
        """Populate 29 agent cells (and optionally ALL surrogate attempts, including invalid ones)
        with series-bound provenance_hash."""
        added = 0
        p_maxt_map = hv.p_maxT_by_agent or {}
        s_hash = series_hash or str(self.metadata.get("ordered_hash", ""))
        eff_seed = seed if seed is not None else self.metadata.get("seed")
        prov = provenance_hash or hashlib.sha256(
            f"{VERSION}|{_code_sha256()}|{s_hash}|{eff_seed}|{hv.tau_strategy}|{hv.tau_used}|"
            f"{c_cohort}|{a_control}|{f_target}|{r_realization}|{m_null_model}|{o_order}|{z_norm}|{w_window}".encode("utf-8")
        ).hexdigest()
        for nm, r in hv.results.items():
            val = float(r.value) if math.isfinite(r.value) else None
            cell = HolographicCell(
                j_agent=nm,
                tau=str(hv.tau_strategy),
                c_cohort=str(c_cohort),
                a_control=str(a_control),
                f_target=str(f_target),
                r_realization=str(r_realization),
                m_null_model=str(m_null_model),
                o_order=str(o_order),
                z_norm=str(z_norm),
                w_window=str(w_window),
                value=val,
                status=r.status,
                provenance_hash=prov,
                effective_params={
                    "series_hash": s_hash,
                    "seed": eff_seed,
                    "tau_used": int(hv.tau_used),
                    "n_points": int(hv.n_points),
                    "p_vs_null": r.p_vs_null,
                    "p_vs_null_sym": r.p_vs_null_sym,
                    "p_maxT_by_agent": p_maxt_map.get(nm),
                },
            )
            self.set_cell(cell, allow_overwrite=allow_overwrite)
            added += 1
            if include_surrogates:
                if r.surrogate_statuses is not None and r.surrogate_all_values is not None:
                    for s_idx, (s_st, s_val) in enumerate(zip(r.surrogate_statuses, r.surrogate_all_values)):
                        s_prov = hashlib.sha256(f"{prov}|surr_{s_idx}".encode("utf-8")).hexdigest()
                        scell = HolographicCell(
                            j_agent=nm,
                            tau=str(hv.tau_strategy),
                            c_cohort=str(c_cohort),
                            a_control=str(a_control),
                            f_target=str(f_target),
                            r_realization=f"surr_{int(s_idx):04d}",
                            m_null_model=str(m_null_model),
                            o_order=str(o_order),
                            z_norm=str(z_norm),
                            w_window=str(w_window),
                            value=float(s_val) if (s_val is not None and math.isfinite(s_val)) else None,
                            status=str(s_st),
                            provenance_hash=s_prov,
                            effective_params={"series_hash": s_hash, "seed": eff_seed, "tau_used": int(hv.tau_used), "n_points": int(hv.n_points)},
                        )
                        self.set_cell(scell, allow_overwrite=allow_overwrite)
                        added += 1
                elif r.surrogate_values and r.surrogate_valid_indices:
                    for s_idx, s_val in zip(r.surrogate_valid_indices, r.surrogate_values):
                        s_prov = hashlib.sha256(f"{prov}|surr_{s_idx}".encode("utf-8")).hexdigest()
                        scell = HolographicCell(
                            j_agent=nm,
                            tau=str(hv.tau_strategy),
                            c_cohort=str(c_cohort),
                            a_control=str(a_control),
                            f_target=str(f_target),
                            r_realization=f"surr_{int(s_idx):04d}",
                            m_null_model=str(m_null_model),
                            o_order=str(o_order),
                            z_norm=str(z_norm),
                            w_window=str(w_window),
                            value=float(s_val) if math.isfinite(s_val) else None,
                            status="ok" if math.isfinite(s_val) else "error",
                            provenance_hash=s_prov,
                            effective_params={"series_hash": s_hash, "seed": eff_seed, "tau_used": int(hv.tau_used), "n_points": int(hv.n_points)},
                        )
                        self.set_cell(scell, allow_overwrite=allow_overwrite)
                        added += 1
        return added

    def to_agent_results_dataframe(self) -> pd.DataFrame:
        if not self._cells:
            return pd.DataFrame(columns=list(HOLOGRAPHIC_DIMENSIONS) + ["value", "status", "provenance_hash"])
        return pd.DataFrame([c.to_flat_dict() for c in self._cells.values()])

    def to_index_dataframe(self) -> pd.DataFrame:
        if not self._cells:
            return pd.DataFrame(columns=list(HOLOGRAPHIC_DIMENSIONS) + ["status", "provenance_hash"])
        rows = [
            {
                **{dim: c.key()[i] for i, dim in enumerate(HOLOGRAPHIC_DIMENSIONS)},
                "status": c.status,
                "provenance_hash": c.provenance_hash,
            }
            for c in self._cells.values()
        ]
        return pd.DataFrame(rows)

    def slice_matrix(
        self,
        row_dim: str = "r_realization",
        col_dim: str = "j_agent",
        exclude_realizations: Optional[Sequence[str]] = None,
        **filters: str,
    ) -> pd.DataFrame:
        """Strict non-ambiguous 2D projection of the sparse tensor.

        Raises ValueError if multiple cells share the same (row_dim, col_dim) coordinates
        after filtering (never silently collapses via aggfunc='first'). Missing cells stay NaN.
        """
        df = self.to_agent_results_dataframe()
        if df.empty:
            return pd.DataFrame()
        for k, v in filters.items():
            if k in df.columns:
                df = df[df[k] == str(v)]
        if exclude_realizations and "r_realization" in df.columns:
            excl = {str(x) for x in exclude_realizations}
            df = df[~df["r_realization"].isin(excl)]
        if df.empty:
            return pd.DataFrame()
        if df.duplicated([row_dim, col_dim]).any():
            raise ValueError(
                f"Ambiguous holographic projection on ({row_dim}, {col_dim}): "
                "multiple cells share identical projection coordinates; add explicit dimension filters."
            )
        return df.pivot(index=row_dim, columns=col_dim, values="value")

    def export_p2_tables(
        self,
        output_dir: Union[str, Path],
        extra_tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, Any]:
        """Export sparse holographic tensor and optional P2 tables to Parquet (or CSV fallback)."""
        outdir = Path(output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        engine = _parquet_engine_available()
        ext = "parquet" if engine is not None else "csv"
        out: Dict[str, Any] = {
            "status": "ok" if engine is not None else "parquet_engine_unavailable",
            "parquet_engine": engine,
            "format": ext,
        }

        def _write(df_t: pd.DataFrame, stem: str) -> Path:
            p = outdir / f"{stem}.{ext}"
            if engine is not None:
                df_t.to_parquet(p, index=False, engine=engine)
            else:
                df_t.to_csv(p, index=False)
            return p

        tables_written = ["holographic_index", "agent_results", "agent_contracts"]
        hist_df = self.to_cell_history_dataframe()
        if not hist_df.empty:
            tables_written.append("cell_history")
        if extra_tables:
            for tname, tdf in extra_tables.items():
                if isinstance(tdf, pd.DataFrame) and not tdf.empty:
                    tables_written.append(tname)

        manifest = {
            **self.metadata,
            "n_cells": self.n_cells,
            "n_overwrites": self.n_overwrites,
            "dimension_cardinalities": self.dimension_cardinalities(),
            "theoretical_cartesian_cardinality": self.theoretical_cartesian_cardinality(),
            "sparsity_ratio": self.sparsity_ratio(),
            "parquet_engine": engine,
            "tables": sorted(set(tables_written)),
        }
        p_man = outdir / "manifest.json"
        p_man.write_text(json.dumps(_strict_json(manifest), indent=2, allow_nan=False), encoding="utf-8")
        out["manifest"] = p_man
        out["holographic_index"] = _write(self.to_index_dataframe(), "holographic_index")
        out["agent_results"] = _write(self.to_agent_results_dataframe(), "agent_results")
        if __package__:
            from .sensitivity import export_agent_contracts_dataframe as _export_contracts
        else:
            _export_contracts = export_agent_contracts_dataframe  # noqa: F821
        out["agent_contracts"] = _write(_export_contracts(), "agent_contracts")
        if not hist_df.empty:
            out["cell_history"] = _write(hist_df, "cell_history")

        if extra_tables:
            for tname, tdf in extra_tables.items():
                if isinstance(tdf, pd.DataFrame) and not tdf.empty:
                    out[tname] = _write(tdf, tname)
        return out

    def to_cell_history_dataframe(self) -> pd.DataFrame:
        """Export all archived prior cell attempts (never lost on disk export)."""
        rows: List[Dict[str, Any]] = []
        for k, hist in self._cell_history.items():
            for attempt_idx, cell in enumerate(hist, start=1):
                d = cell.to_flat_dict()
                d["attempt_index"] = attempt_idx
                rows.append(d)
        if not rows:
            return pd.DataFrame(columns=["attempt_index"] + list(HOLOGRAPHIC_DIMENSIONS) + ["value", "status", "provenance_hash"])
        return pd.DataFrame(rows)


def _bh_by_adjust(p_values: Sequence[Optional[float]]) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Benjamini-Hochberg (BH) and Benjamini-Yekutieli (BY) step-up adjusted p-values."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    m = len(valid_idx)
    bh_out: List[Optional[float]] = [None] * len(p_values)
    by_out: List[Optional[float]] = [None] * len(p_values)
    if m == 0:
        return bh_out, by_out
    c_m = sum(1.0 / k for k in range(1, m + 1))
    order = sorted(valid_idx, key=lambda i: float(p_values[i]))  # type: ignore[arg-type]
    bh_run = 1.0
    by_run = 1.0
    for rank_rev in range(m, 0, -1):
        idx = order[rank_rev - 1]
        p = float(p_values[idx])  # type: ignore[arg-type]
        bh_val = min(1.0, p * m / float(rank_rev))
        by_val = min(1.0, p * m * c_m / float(rank_rev))
        bh_run = min(bh_run, bh_val)
        by_run = min(by_run, by_val)
        bh_out[idx] = float(bh_run)
        by_out[idx] = float(by_run)
    return bh_out, by_out


def compute_agent_interaction_matrix(
    tensor_or_df: Union[SparseHolographicTensor, pd.DataFrame],
    *,
    min_obs: int = 5,
    row_dim: str = "r_realization",
    filters: Optional[Dict[str, str]] = None,
    exclude_observed: bool = True,
) -> Dict[str, Any]:
    """v8.11.1: Calcule les 406 paires non orientées entre les 29 estimateurs avec étiquetage
    honnête (weak_monotonic_association), exclusion par défaut de 'observed' sur les tranches
    substituts, corrections multiples BH/BY, et identification des agents invariants IAAFT."""
    from scipy.stats import spearmanr, kendalltau

    orch = MultiAgentOrchestrator(max_workers=1)
    canonical_agents = sorted(orch.agents.keys())
    iaaft_inv_agents = {nm for nm, ag in orch.agents.items() if ag.contract.iaaft_invariant_marginal}
    flt = dict(filters or {})
    is_iaaft_slice = str(flt.get("m_null_model", "")).lower().startswith("iaaft")

    if isinstance(tensor_or_df, SparseHolographicTensor):
        excl = ["observed"] if (exclude_observed and row_dim == "r_realization") else None
        mat = tensor_or_df.slice_matrix(row_dim=row_dim, col_dim="j_agent", exclude_realizations=excl, **flt)
    else:
        mat = tensor_or_df.copy()
        if exclude_observed and "observed" in mat.index and len(mat.index) > 1:
            mat = mat.drop(index=["observed"], errors="ignore")

    pairs: List[Dict[str, Any]] = []
    counts = {
        "redundant_positive": 0,
        "redundant_negative": 0,
        "moderate_coupled": 0,
        "weak_monotonic_association": 0,
        "unclassified": 0,
    }
    n_comp = 0
    for i in range(len(canonical_agents)):
        a_i = canonical_agents[i]
        for j in range(i + 1, len(canonical_agents)):
            a_j = canonical_agents[j]
            involves_iaaft_inv = (a_i in iaaft_inv_agents) or (a_j in iaaft_inv_agents)
            if a_i not in mat.columns or a_j not in mat.columns:
                pairs.append({
                    "agent_a": a_i,
                    "agent_b": a_j,
                    "n_common_finite": 0,
                    "spearman_rho": None,
                    "spearman_p": None,
                    "kendall_tau": None,
                    "kendall_p": None,
                    "status": "not_present",
                    "relationship_class": "unclassified",
                })
                counts["unclassified"] += 1
                continue
            va = pd.to_numeric(mat[a_i], errors="coerce").to_numpy(dtype=float)
            vb = pd.to_numeric(mat[a_j], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(va) & np.isfinite(vb)
            n_ok = int(ok.sum())
            if n_ok < int(min_obs):
                pairs.append({
                    "agent_a": a_i,
                    "agent_b": a_j,
                    "n_common_finite": n_ok,
                    "spearman_rho": None,
                    "spearman_p": None,
                    "kendall_tau": None,
                    "kendall_p": None,
                    "status": "insufficient_data",
                    "relationship_class": "unclassified",
                })
                counts["unclassified"] += 1
                continue
            xa, xb = va[ok], vb[ok]
            if float(np.std(xa)) <= 1e-12 or float(np.std(xb)) <= 1e-12:
                st_c = "iaaft_invariant_marginal" if (is_iaaft_slice and involves_iaaft_inv) else "constant"
                pairs.append({
                    "agent_a": a_i,
                    "agent_b": a_j,
                    "n_common_finite": n_ok,
                    "spearman_rho": None,
                    "spearman_p": None,
                    "kendall_tau": None,
                    "kendall_p": None,
                    "status": st_c,
                    "relationship_class": "unclassified",
                })
                counts["unclassified"] += 1
                continue
            rho, p_sp = spearmanr(xa, xb)
            ktau, p_kt = kendalltau(xa, xb)
            rho_f = float(rho) if math.isfinite(rho) else None
            ktau_f = float(ktau) if math.isfinite(ktau) else None
            if rho_f is None:
                rel = "unclassified"
                st = "error"
            else:
                st = "ok"
                n_comp += 1
                if abs(rho_f) >= 0.85:
                    rel = "redundant_positive" if rho_f > 0 else "redundant_negative"
                elif abs(rho_f) >= 0.40:
                    rel = "moderate_coupled"
                else:
                    rel = "weak_monotonic_association"
            counts[rel] += 1
            pairs.append({
                "agent_a": a_i,
                "agent_b": a_j,
                "n_common_finite": n_ok,
                "spearman_rho": rho_f,
                "spearman_p": float(p_sp) if math.isfinite(p_sp) else None,
                "kendall_tau": ktau_f,
                "kendall_p": float(p_kt) if math.isfinite(p_kt) else None,
                "status": st,
                "relationship_class": rel,
            })

    bh_p, by_p = _bh_by_adjust([p["spearman_p"] for p in pairs])
    for idx_p, p_row in enumerate(pairs):
        p_row["spearman_p_bh"] = bh_p[idx_p]
        p_row["spearman_p_by"] = by_p[idx_p]

    return {
        "n_agents": len(canonical_agents),
        "n_pairs_total": len(pairs),
        "n_pairs_computable": n_comp,
        "agents_iaaft_invariant_marginal": sorted(iaaft_inv_agents),
        "summary_counts": counts,
        "pairs": pairs,
        "dataframe": pd.DataFrame(pairs),
    }


def compute_inter_agent_reorganization(
    pre_inter: Dict[str, Any],
    post_inter: Dict[str, Any],
) -> Dict[str, Any]:
    """v8.11.1 Bloc D: Calcule la réorganisation inter-agents Delta_rho_ij = rho_post - rho_pre
    sur les 406 paires sans supprimer les paires non calculables."""
    pre_map = {(p["agent_a"], p["agent_b"]): p for p in pre_inter.get("pairs", [])}
    post_map = {(p["agent_a"], p["agent_b"]): p for p in post_inter.get("pairs", [])}
    all_keys = sorted(set(pre_map.keys()) | set(post_map.keys()))
    rows: List[Dict[str, Any]] = []
    n_comp = 0
    for k in all_keys:
        pr = pre_map.get(k, {})
        po = post_map.get(k, {})
        r_pre = pr.get("spearman_rho")
        r_post = po.get("spearman_rho")
        if r_pre is not None and r_post is not None and math.isfinite(r_pre) and math.isfinite(r_post):
            delta = float(r_post - r_pre)
            st = "ok"
            n_comp += 1
        else:
            delta = None
            st = "insufficient_or_constant"
        rows.append({
            "agent_a": k[0],
            "agent_b": k[1],
            "rho_pre": r_pre,
            "rho_post": r_post,
            "delta_rho_post_minus_pre": delta,
            "abs_delta_rho": abs(delta) if delta is not None else None,
            "status": st,
        })
    return {
        "n_pairs_total": len(rows),
        "n_pairs_computable": n_comp,
        "pairs": rows,
        "dataframe": pd.DataFrame(rows),
    }


def build_holographic_tensor_for_series(
    series: Sequence[float],
    *,
    control_name: str = "__index__",
    target_name: str = "target",
    series_original: Optional[Sequence[float]] = None,
    split_idx: Optional[int] = None,
    tau_strategies: Sequence[str] = ("fixed",),
    normalizations: Sequence[str] = ("raw", "zscore"),
    n_surrogates: int = 0,
    surrogate_mode: str = "iaaft",
    seed: int = 42,
    include_surrogates_in_tensor: bool = False,
    n_mc_paths: int = 0,
    sliding_windows: Optional[Sequence[int]] = None,
    include_noise_diagnostics: bool = False,
) -> Tuple[SparseHolographicTensor, Dict[str, pd.DataFrame]]:
    """v8.11.1: Alimentation intégrale du SparseHolographicTensor (cohortes, ordres, normalisations,
    retards, substituts incluant échecs, réalisations Monte-Carlo, fenêtres glissantes et 4 tests de bruit)."""
    orch = MultiAgentOrchestrator(max_workers=1)
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    x_hash = canonical_ordered_hash(x)
    tensor = SparseHolographicTensor(
        metadata={
            "control_name": control_name,
            "target_name": target_name,
            "n_points": n,
            "ordered_hash": x_hash,
            "seed": int(seed),
        }
    )

    cohorts: List[Tuple[str, np.ndarray]] = [("full", x)]
    if split_idx is not None and 20 <= int(split_idx) <= n - 20:
        si = int(split_idx)
        cohorts.append(("pre", x[:si]))
        cohorts.append(("post", x[si:]))

    o_label = "control_sorted_order" if series_original is not None else "analyzed"
    for ts in tau_strategies:
        for cname, c_arr in cohorts:
            zc = zscore_by_cohort(c_arr)["z"]
            norm_views: Dict[str, np.ndarray] = {"raw": c_arr, "zscore": zc}
            for zname in normalizations:
                if zname not in norm_views:
                    continue
                arr_v = norm_views[zname]
                n_s_eff = int(n_surrogates) if (cname == "full" and zname == "raw") else 0
                hv = orch.analyze(
                    arr_v,
                    n_surrogates=n_s_eff,
                    surrogate_mode=surrogate_mode,
                    seed=seed,
                    tau_strategy=ts,
                )
                tensor.ingest_holographic_vector(
                    hv,
                    c_cohort=cname,
                    a_control=control_name,
                    f_target=target_name,
                    r_realization="observed",
                    m_null_model=surrogate_mode if n_s_eff > 0 else "none",
                    o_order=o_label,
                    z_norm=zname,
                    w_window="full",
                    series_hash=canonical_ordered_hash(arr_v),
                    seed=seed,
                    include_surrogates=bool(include_surrogates_in_tensor and n_s_eff > 0),
                )
        if series_original is not None:
            orig_arr = np.asarray(series_original, dtype=np.float64).ravel()
            hv_o = orch.analyze(orig_arr, n_surrogates=0, tau_strategy=ts)
            tensor.ingest_holographic_vector(
                hv_o,
                c_cohort="full",
                a_control=control_name,
                f_target=target_name,
                r_realization="observed",
                m_null_model="none",
                o_order="original_order",
                z_norm="raw",
                w_window="full",
                series_hash=canonical_ordered_hash(orig_arr),
                seed=seed,
            )

    extra_tables: Dict[str, pd.DataFrame] = {}

    # Optional Monte-Carlo realizations ingested symmetrically across all tau_strategies
    if int(n_mc_paths) > 0:
        mc_rows = []
        for ts in tau_strategies:
            mc_res = monte_carlo_29_agents_integral(x, n_paths=int(n_mc_paths), seed=seed, tau_strategy=str(ts))
            if mc_res.get("status") == "ok":
                a_names = mc_res["agent_names"]
                v_mat = mc_res["values_matrix"]
                s_mat = mc_res["status_matrix"]
                for k_path, rec_k in enumerate(mc_res["records"]):
                    p_seed = rec_k["seed"]
                    p_tau = rec_k["tau_used"]
                    for j_idx, an in enumerate(a_names):
                        val_kj = v_mat[k_path][j_idx]
                        val_clean = float(val_kj) if (val_kj is not None and math.isfinite(float(val_kj))) else None
                        st_kj = s_mat[k_path][j_idx]
                        c_prov = hashlib.sha256(f"{VERSION}|{_code_sha256()}|{x_hash}|{ts}|mc_{k_path}|{p_seed}|{an}".encode("utf-8")).hexdigest()
                        tensor.set_cell(
                            HolographicCell(
                                j_agent=an,
                                tau=str(ts),
                                c_cohort="full",
                                a_control=control_name,
                                f_target=target_name,
                                r_realization=f"mc_{k_path:04d}",
                                m_null_model="monte_carlo_perturbation",
                                o_order=o_label,
                                z_norm="raw",
                                w_window="full",
                                value=val_clean,
                                status=st_kj,
                                provenance_hash=c_prov,
                                effective_params={"series_hash": x_hash, "seed": p_seed, "tau_used": p_tau, "n_points": n},
                            )
                        )
                        mc_rows.append({"tau": str(ts), "path_index": k_path, "seed": p_seed, "agent": an, "value": val_clean, "status": st_kj})
        if mc_rows:
            extra_tables["monte_carlo_paths"] = pd.DataFrame(mc_rows)

    # Optional sliding windows ingested symmetrically across all tau_strategies
    if sliding_windows:
        for ts in tau_strategies:
            for w_len in sliding_windows:
                wl = int(w_len)
                if wl < 25 or wl >= n:
                    continue
                step_w = max(1, wl // 2)
                for pos in range(0, n - wl + 1, step_w):
                    seg_w = x[pos : pos + wl]
                    hv_w = orch.analyze(seg_w, n_surrogates=0, tau_strategy=str(ts))
                    tensor.ingest_holographic_vector(
                        hv_w,
                        c_cohort="full",
                        a_control=control_name,
                        f_target=target_name,
                        r_realization="observed",
                        m_null_model="none",
                        o_order=o_label,
                        z_norm="raw",
                        w_window=f"win_{wl}_pos_{pos:04d}",
                        series_hash=canonical_ordered_hash(seg_w),
                        seed=seed,
                    )

    # Optional 4 original noise tests across all 29 estimator trajectories
    if include_noise_diagnostics:
        nt_res = apply_four_noise_tests_per_estimator(x, window=max(30, min(80, n // 3)), step=max(2, n // 30), seed=seed)
        if nt_res.get("status") == "ok":
            nd_rows = []
            for an, info in nt_res["per_estimator"].items():
                tests_d = info.get("tests") or {}
                nd_rows.append({
                    "agent": an,
                    "status": info.get("status"),
                    "n_points": info.get("diagnostics", {}).get("n_points"),
                    "n_finite": info.get("diagnostics", {}).get("n_finite"),
                    "step1_q5_p": (tests_d.get("step1_white_noise_q5") or {}).get("p_value"),
                    "step2_vol_ratio": (tests_d.get("step2_local_volatility") or {}).get("ratio"),
                    "step3_hurst": (tests_d.get("step3_hurst_drift") or {}).get("hurst_rs"),
                    "step4_fft_entropy": (tests_d.get("step4_fft_spectral") or {}).get("spectral_entropy"),
                })
            extra_tables["noise_diagnostics"] = pd.DataFrame(nd_rows)

    if include_surrogates_in_tensor and n_surrogates >= 5:
        inter = compute_agent_interaction_matrix(
            tensor,
            min_obs=5,
            row_dim="r_realization",
            filters={
                "c_cohort": "full",
                "z_norm": "raw",
                "tau": str(tau_strategies[0]),
                "o_order": o_label,
                "m_null_model": surrogate_mode,
                "w_window": "full",
            },
            exclude_observed=True,
        )
        extra_tables["agent_interactions"] = inter["dataframe"]

    return tensor, extra_tables


