"""CLI script for the 5-variant API-QIGA component ablation study."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis import export_statistics, plot_ablation
from src.experiments.runner import ExperimentRunner, load_config


def build_ablation_variants(num_universes: int = 4) -> list[dict[str, Any]]:
    """Build the 5 standardized API-QIGA ablation configurations."""
    base_params: dict[str, Any] = {
        "num_universes": num_universes,
        "eps_theta": 0.02,
        "obs_sigma_start": 0.08,
        "obs_sigma_end": 0.002,
        "delta_theta_max": 0.05 * 3.141592653589793,
        "delta_theta_min": 0.005 * 3.141592653589793,
        "gamma": 1.5,
        "p_min": 0.1,
        "p_max": 0.8,
        "eta_min": 0.15,
        "eta_max": 0.45,
        "tau_max": 15,
        "eps_H": 0.25,
        "use_dynamic_rotation": True,
        "use_adaptive_interference": True,
        "use_phase_partner_selection": True,
        "use_anti_stagnation_reset": True,
    }
    return [
        {"name": "API-QIGA (Full)", "type": "api_qiga", "params": dict(base_params)},
        {
            "name": "w/o Adaptive Interference",
            "type": "api_qiga",
            "params": {**base_params, "use_adaptive_interference": False},
        },
        {
            "name": "w/o Phase-Distance Partner",
            "type": "api_qiga",
            "params": {**base_params, "use_phase_partner_selection": False},
        },
        {
            "name": "w/o Dynamic Rotation",
            "type": "api_qiga",
            "params": {**base_params, "use_dynamic_rotation": False},
        },
        {
            "name": "w/o Anti-Stagnation Reset",
            "type": "api_qiga",
            "params": {**base_params, "use_anti_stagnation_reset": False},
        },
    ]


def build_default_ablation_config(smoke: bool = False) -> dict[str, Any]:
    """Construct the full (or fast smoke) ablation experiment configuration."""
    if smoke:
        return {
            "experiment": {
                "name": "ablation_smoke",
                "tier": "ablation",
                "output_dir": "results/smoke_test/ablation",
                "seeds": [0, 1],
                "n_jobs": 1,
            },
            "budget": {
                "pop_size": 20,
                "num_universes": 4,
                "universe_size": 5,
                "max_generations": 15,
            },
            "algorithms": build_ablation_variants(num_universes=4),
            "problems": [
                {"name": "rastrigin_6d", "type": "rastrigin", "dim": 6, "target_error": 35.0},
                {"name": "salomon_6d", "type": "salomon", "dim": 6, "target_error": 1.5},
                {"name": "knapsack_10", "type": "knapsack", "dim": 10, "instance_seed": 1001, "target_gap_ratio": 0.10},
            ],
        }

    return {
        "experiment": {
            "name": "api_qiga_ablation",
            "tier": "ablation",
            "output_dir": "results/ablation",
            "seeds": list(range(30)),
            "n_jobs": 4,
        },
        "budget": {
            "pop_size": 40,
            "num_universes": 4,
            "universe_size": 10,
            "max_generations": 150,
        },
        "algorithms": build_ablation_variants(num_universes=4),
        "problems": [
            {"name": "rastrigin_10d", "type": "rastrigin", "dim": 10, "target_error": 25.0},
            {"name": "rastrigin_30d", "type": "rastrigin", "dim": 30, "target_error": 100.0},
            {"name": "salomon_10d", "type": "salomon", "dim": 10, "target_error": 0.8},
            {"name": "salomon_30d", "type": "salomon", "dim": 30, "target_error": 2.0},
            {"name": "knapsack_14", "type": "knapsack", "dim": 14, "instance_seed": 1002, "target_gap_ratio": 0.05},
            {"name": "knapsack_50", "type": "knapsack", "dim": 50, "instance_seed": 1050, "target_gap_ratio": 0.05},
        ],
    }


def run_ablation_study(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    plot_dir: str | Path | None = None,
    n_jobs: int | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Execute the API-QIGA ablation suite, export statistics, and save ablation plots."""
    runner = ExperimentRunner(config=config, output_dir=output_dir, n_jobs=n_jobs, resume=resume)
    df, _ = runner.run(show_progress=True)
    target_out = Path(plot_dir) if plot_dir is not None else runner.output_dir
    export_statistics(
        df=df,
        output_dir=target_out,
        reference_algorithm="API-QIGA (Full)",
        prefix="ablation",
    )
    plot_ablation(df, output_dir=target_out)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run API-QIGA 5-variant ablation study.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    parser.add_argument("--smoke", action="store_true", help="Run fast 2-seed ablation smoke test.")
    parser.add_argument("--n-jobs", type=int, default=None, help="Number of worker processes.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory override.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if checkpoints exist.")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else build_default_ablation_config(smoke=args.smoke)
    df = run_ablation_study(
        config=cfg,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        resume=not args.no_resume,
    )
    out = Path(args.output_dir or cfg["experiment"]["output_dir"])
    print(f"[Ablation] Completed {len(df)} runs. Outputs saved to: {out}")


if __name__ == "__main__":
    main()
