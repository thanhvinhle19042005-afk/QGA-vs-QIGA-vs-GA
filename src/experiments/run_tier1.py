"""CLI script for Tier 1 (NISQ-Scale Direct Comparison of all 5 algorithms)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis import (
    export_statistics,
    plot_convergence_curves,
    plot_double_advantage,
    plot_scaling_curve,
)
from src.experiments.run_ablation import build_default_ablation_config, run_ablation_study
from src.experiments.runner import ExperimentRunner, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Tier 1 NISQ-Scale Benchmark (CGA, IslandCGA, QIGA, HQGA, API-QIGA)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tier1_nisq.yaml",
        help="Path to YAML experiment configuration.",
    )
    parser.add_argument("--n-jobs", type=int, default=None, help="Number of parallel worker processes.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory override.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    parser.add_argument("--no-analysis", action="store_true", help="Skip table & plot generation.")
    parser.add_argument(
        "--with-ablation",
        action="store_true",
        help="Also run companion mini-ablation and generate ablation plot in output_dir.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    runner = ExperimentRunner(
        config=cfg,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        resume=not args.no_resume,
    )
    df, histories = runner.run(show_progress=True)
    out_dir = runner.output_dir

    if not args.no_analysis:
        export_statistics(df, output_dir=out_dir, reference_algorithm="APIQIGA")
        plot_convergence_curves(histories, output_dir=out_dir)
        plot_double_advantage(df, output_dir=out_dir, baseline="CGA")
        plot_scaling_curve(df, output_dir=out_dir)

    if args.with_ablation or bool(cfg["experiment"].get("run_ablation_smoke", False)):
        ab_cfg = build_default_ablation_config(smoke=True)
        ab_cfg["experiment"]["seeds"] = list(cfg["experiment"]["seeds"])
        ab_cfg["budget"]["pop_size"] = int(cfg["budget"]["pop_size"])
        ab_cfg["budget"]["max_generations"] = int(cfg["budget"]["max_generations"])
        run_ablation_study(
            config=ab_cfg,
            output_dir=out_dir / "ablation",
            plot_dir=out_dir,
            n_jobs=args.n_jobs,
            resume=not args.no_resume,
        )

    print(f"[Tier 1] Completed {len(df)} runs. Results saved to: {Path(out_dir)}")


if __name__ == "__main__":
    main()
