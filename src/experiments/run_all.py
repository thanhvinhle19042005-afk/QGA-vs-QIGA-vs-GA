"""Resumable master runner for all full-scale benchmarks (Tier 2 -> Ablation -> Tier 1).

Usage:
    python -m src.experiments.run_all

If interrupted at any point (Ctrl+C, sleep, reboot), re-running the exact same
command automatically skips completed stages and resumes the interrupted stage
from its last fsync'd per-run checkpoint with zero lost progress.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.analysis import (
    export_statistics,
    plot_ablation,
    plot_convergence_curves,
    plot_double_advantage,
    plot_scaling_curve,
)
from src.experiments.run_ablation import build_default_ablation_config
from src.experiments.runner import ExperimentRunner, load_config


def _is_stage_done(out_dir: Path, expected_runs: int) -> bool:
    marker = out_dir / ".stage_complete"
    if not marker.exists():
        return False
    ckpt_dir = out_dir / "checkpoints"
    if not ckpt_dir.exists():
        return False
    return len(list(ckpt_dir.glob("*.json"))) >= expected_runs


def _mark_stage_done(out_dir: Path, total_runs: int, elapsed_sec: float) -> None:
    marker = out_dir / ".stage_complete"
    marker.write_text(
        f"completed_runs={total_runs}\nelapsed_sec={elapsed_sec:.2f}\n",
        encoding="utf-8",
    )


def _run_tier2(output_root: Path, n_jobs: int | None, resume: bool) -> None:
    cfg = load_config("configs/tier2_scaling.yaml")
    out_dir = output_root / "tier2_scaling"
    runner = ExperimentRunner(config=cfg, output_dir=out_dir, n_jobs=n_jobs, resume=resume)
    expected = len(runner._build_tasks())

    if resume and _is_stage_done(out_dir, expected):
        print(f"[SKIP] Tier 2 already complete ({expected}/{expected} runs) in {out_dir}")
        return

    print(f"\n=== [Stage 1/3] Tier 2 Scaling ({expected} runs -> {out_dir}) ===", flush=True)
    t0 = time.perf_counter()
    df, histories = runner.run(show_progress=True)
    tsp_rows = df[df["problem_type"] == "tsp"][["problem", "problem_source"]].drop_duplicates()
    for _, row in tsp_rows.iterrows():
        print(f"[Tier 2][TSPLIB] {row['problem']}: source={row['problem_source']}", flush=True)

    export_statistics(df, output_dir=out_dir, reference_algorithm="APIQIGA")
    plot_convergence_curves(histories, output_dir=out_dir)
    plot_double_advantage(df, output_dir=out_dir, baseline="CGA")
    plot_scaling_curve(df, output_dir=out_dir)
    elapsed = time.perf_counter() - t0
    _mark_stage_done(out_dir, len(df), elapsed)
    print(f"[DONE] Tier 2 finished ({len(df)} runs) in {elapsed / 60.0:.1f} min -> {out_dir}", flush=True)


def _run_ablation(output_root: Path, n_jobs: int | None, resume: bool) -> None:
    cfg = build_default_ablation_config(smoke=False)
    out_dir = output_root / "ablation"
    runner = ExperimentRunner(config=cfg, output_dir=out_dir, n_jobs=n_jobs, resume=resume)
    expected = len(runner._build_tasks())

    if resume and _is_stage_done(out_dir, expected):
        print(f"[SKIP] Ablation already complete ({expected}/{expected} runs) in {out_dir}")
        return

    print(f"\n=== [Stage 2/3] API-QIGA Ablation ({expected} runs -> {out_dir}) ===", flush=True)
    t0 = time.perf_counter()
    df, _ = runner.run(show_progress=True)
    export_statistics(
        df=df,
        output_dir=out_dir,
        reference_algorithm="API-QIGA (Full)",
        prefix="ablation",
    )
    plot_ablation(df, output_dir=out_dir)
    elapsed = time.perf_counter() - t0
    _mark_stage_done(out_dir, len(df), elapsed)
    print(f"[DONE] Ablation finished ({len(df)} runs) in {elapsed / 60.0:.1f} min -> {out_dir}", flush=True)


def _run_tier1(output_root: Path, n_jobs: int | None, resume: bool) -> None:
    cfg = load_config("configs/tier1_nisq.yaml")
    out_dir = output_root / "tier1_nisq"
    runner = ExperimentRunner(config=cfg, output_dir=out_dir, n_jobs=n_jobs, resume=resume)
    expected = len(runner._build_tasks())

    if resume and _is_stage_done(out_dir, expected):
        print(f"[SKIP] Tier 1 already complete ({expected}/{expected} runs) in {out_dir}")
        return

    print(f"\n=== [Stage 3/3] Tier 1 NISQ ({expected} runs -> {out_dir}) ===", flush=True)
    t0 = time.perf_counter()
    df, histories = runner.run(show_progress=True)
    export_statistics(df, output_dir=out_dir, reference_algorithm="APIQIGA")
    plot_convergence_curves(histories, output_dir=out_dir)
    plot_double_advantage(df, output_dir=out_dir, baseline="CGA")
    plot_scaling_curve(df, output_dir=out_dir)
    elapsed = time.perf_counter() - t0
    _mark_stage_done(out_dir, len(df), elapsed)
    print(f"[DONE] Tier 1 finished ({len(df)} runs) in {elapsed / 60.0:.1f} min -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all full-scale benchmarks (Tier 2 -> Ablation -> Tier 1) with automatic resume."
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="results_full",
        help="Root directory for full-scale results, completely separate from results/smoke_test.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Override worker process count (defaults to n_jobs in each YAML config, i.e., 4).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing checkpoints and start from scratch.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["tier2", "ablation", "tier1"],
        default=["tier2", "ablation", "tier1"],
        help="Subset/order of stages to execute.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    resume = not args.no_resume

    print(
        f"[run_all] output_root={output_root.resolve()} | resume={resume} | stages={args.stages}",
        flush=True,
    )

    stage_map = {
        "tier2": _run_tier2,
        "ablation": _run_ablation,
        "tier1": _run_tier1,
    }
    for stage in args.stages:
        stage_map[stage](output_root=output_root, n_jobs=args.n_jobs, resume=resume)

    print(f"\n[run_all] ALL REQUESTED STAGES COMPLETED SUCCESSFULLY in {output_root}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\n[run_all] Interrupted by user. All completed runs are safely checkpointed.\n"
            "Re-run the same command to resume from where you left off.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(130)

