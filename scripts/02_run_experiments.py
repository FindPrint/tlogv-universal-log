"""Step 2 & 3 Script: Execute Exhaustive Control x Target Rotations & Remove/Add Ablations.

Supports phase selection (--phase ab | c | all), system filtering (--systems),
worker count (--workers, default 4 for memory safety), and automatic checkpointing.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlogv_study.config import (
    SYSTEM_ORDER,
    SYSTEM_SPECS,
    TABLES_DIR,
    ensure_directories,
)
from tlogv_study.rotation_ablation import (
    run_layer_a_and_b_for_system,
    run_layer_c_for_system,
)


def consolidate_tables(system_ids: list[str]) -> None:
    """Merge per-system checkpoints into master consolidated CSV & Parquet tables."""
    suffixes = {
        "master_layerA_rotation": "_layerA_rotation.csv",
        "master_layerB_mv_ablation": "_layerB_mv_ablation.csv",
        "master_layerC_contextual_grammar": "_layerC_contextual_grammar.csv",
        "master_ablation_remove_transitions": "_ablation_remove_transitions.csv",
        "master_ablation_add_context_transitions": "_ablation_add_context_transitions.csv",
        "master_ablation_add_role_unlocks": "_ablation_add_role_unlocks.csv",
    }
    for out_stem, suf in suffixes.items():
        frames = []
        for sid in system_ids:
            p = TABLES_DIR / f"{sid}{suf}"
            if p.exists():
                frames.append(pd.read_csv(p))
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            merged.to_csv(TABLES_DIR / f"{out_stem}.csv", index=False)
            try:
                merged.to_parquet(TABLES_DIR / f"{out_stem}.parquet", index=False)
            except Exception:
                pass
            print(f"[MERGE] {out_stem}: {len(merged)} rows across {len(frames)} systems", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run TLogV exhaustive rotation & ablation experiments.")
    ap.add_argument("--phase", choices=["ab", "c", "all"], default="all")
    ap.add_argument("--systems", type=str, default="all", help="Comma-separated system_ids or 'all'.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default 4).")
    ap.add_argument("--force", action="store_true", help="Recompute even if checkpoint exists.")
    args = ap.parse_args()

    ensure_directories()
    if args.systems == "all":
        sids = list(SYSTEM_ORDER)
    else:
        sids = [s.strip() for s in args.systems.split(",") if s.strip()]
        for s in sids:
            if s not in SYSTEM_SPECS:
                raise ValueError(f"Unknown system_id: {s}. Available: {SYSTEM_ORDER}")

    t_start = time.time()
    if args.phase in ("ab", "all"):
        print(f"=== RUNNING LAYERS A & B (workers={args.workers}) ===", flush=True)
        for sid in sids:
            run_layer_a_and_b_for_system(SYSTEM_SPECS[sid], max_workers=args.workers, force=args.force)

    if args.phase in ("c", "all"):
        print(f"=== RUNNING LAYER C (workers={args.workers}) ===", flush=True)
        for sid in sids:
            run_layer_c_for_system(SYSTEM_SPECS[sid], max_workers=args.workers, force=args.force)

    consolidate_tables(SYSTEM_ORDER)
    print(f"\n[DONE] Phase '{args.phase}' finished in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
