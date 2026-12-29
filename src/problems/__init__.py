"""Benchmark problem suite with strict NFE accounting and unified encoding."""

from .base import BaseProblem, NFEBudgetExceededError
from .continuous import RastriginProblem, SalomonProblem, SphereProblem
from .knapsack import KnapsackProblem
from .tsp import KNOWN_TSPLIB_OPTIMA, TSPProblem, parse_tsplib_file


def build_problem(cfg: dict, max_nfe: int | None = None) -> BaseProblem:
    """Factory function to construct a BaseProblem instance from a YAML config dict."""
    ptype = cfg["type"].lower()
    name = cfg.get("name", ptype)
    dim = int(cfg["dim"])

    if ptype == "sphere":
        return SphereProblem(
            dim=dim,
            max_nfe=max_nfe,
            target_error=cfg.get("target_error"),
            name=name,
            shift_seed=cfg.get("shift_seed", cfg.get("instance_seed")),
        )
    if ptype == "rastrigin":
        return RastriginProblem(
            dim=dim,
            max_nfe=max_nfe,
            target_error=cfg.get("target_error"),
            name=name,
            shift_seed=cfg.get("shift_seed", cfg.get("instance_seed")),
        )
    if ptype == "salomon":
        return SalomonProblem(
            dim=dim,
            max_nfe=max_nfe,
            target_error=cfg.get("target_error"),
            name=name,
            shift_seed=cfg.get("shift_seed", cfg.get("instance_seed")),
        )
    if ptype == "knapsack":
        return KnapsackProblem(
            dim=dim,
            instance_seed=int(cfg.get("instance_seed", 42)),
            max_nfe=max_nfe,
            target_gap_ratio=cfg.get("target_gap_ratio"),
            name=name,
        )
    if ptype == "tsp":
        tsplib_name = cfg.get("tsplib_name")
        if tsplib_name:
            return TSPProblem.from_tsplib(
                tsplib_name=tsplib_name,
                data_dir=cfg.get("data_dir", "data/tsplib"),
                max_nfe=max_nfe,
                use_2opt_budget=int(cfg.get("use_2opt_budget", 0)),
                target_gap_ratio=cfg.get("target_gap_ratio"),
                allow_download=bool(cfg.get("allow_download", False)),
                name=name,
            )
        return TSPProblem.from_random_euclidean(
            dim=dim,
            instance_seed=int(cfg.get("instance_seed", 42)),
            max_nfe=max_nfe,
            use_2opt_budget=int(cfg.get("use_2opt_budget", 0)),
            target_gap_ratio=cfg.get("target_gap_ratio"),
            name=name,
        )
    raise ValueError(f"Unsupported problem type: {ptype!r}")


__all__ = [
    "BaseProblem",
    "NFEBudgetExceededError",
    "SphereProblem",
    "RastriginProblem",
    "SalomonProblem",
    "KnapsackProblem",
    "TSPProblem",
    "KNOWN_TSPLIB_OPTIMA",
    "parse_tsplib_file",
    "build_problem",
]
