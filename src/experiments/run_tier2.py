"""CLI script for Tier 2 (Large-Scale Scalability Verification: CGA, IslandCGA, QIGA, API-QIGA)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis import (
    export_statistics,
    plot_convergence_curves,
    plot_double_advantage,
    plot_scaling_curve,
)
from src.experiments.runner import ExperimentRunner, load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Tier 2 Large-Scale Benchmark (CGA, IslandCGA, StandardQIGA, API-QIGA)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tier2_scaling.yaml",
        help="Path to YAML experiment configuration.",
    )
    parser.add_argument("--n-jobs", type=int, default=None, help="Number of parallel worker processes.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory override.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints.")
    parser.add_argument("--no-analysis", action="store_true", help="Skip table & plot generation.")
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

    # Report TSPLIB data sources clearly for paper reproducibility
    tsp_rows = df[df["problem_type"] == "tsp"][["problem", "problem_source"]].drop_duplicates()
    for _, row in tsp_rows.iterrows():
        print(f"[Tier 2][TSPLIB Info] {row['problem']}: source={row['problem_source']}")

    if not args.no_analysis:
        export_statistics(df, output_dir=out_dir, reference_algorithm="APIQIGA")
        plot_convergence_curves(histories, output_dir=out_dir)
        plot_double_advantage(df, output_dir=out_dir, baseline="CGA")
        plot_scaling_curve(df, output_dir=out_dir)

    print(f"[Tier 2] Completed {len(df)} runs. Results saved to: {Path(out_dir)}")


if __name__ == "__main__":
    main()
